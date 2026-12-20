"""Muse on the local Basalt API dialects. The TP engine has no access to API keys."""

import asyncio
import hmac
import json
import queue
import re
import time
from pathlib import Path

from jinja2.exceptions import TemplateError
from fastapi import FastAPI, Request
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, StreamingResponse
from tokenizers.decoders import DecodeStream

from serve import frontend
from serve.api import anthropic, openai, responses
from serve.models.museglimmer import MuseGlimmer, GlimmerParser
from serve.util.text import StopMatcher, stop_strings
from scheduler import Job


def key_bytes(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("a private key file is required")
    lines = path.read_bytes().splitlines()
    if len(lines) != 1 or not lines[0] or lines[0].strip() != lines[0]:
        raise ValueError("expected one API key")
    return lines[0]


def sampling(req):
    t, p, k = (req.get(name, d) for name, d in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 64)))
    if not (
        type(t) in (int, float)
        and 0 <= t <= 2
        and type(p) in (int, float)
        and 0 < p <= 1
        and type(k) is int
        and 1 <= k <= 64
    ):
        raise ValueError("expected temperature 0..2, top_p (0,1], top_k 1..64")
    for key, default in (
        ("presence_penalty", 0),
        ("frequency_penalty", 0),
        ("min_p", 0),
        ("repetition_penalty", 1),
        ("logprobs", False),
    ):
        if req.get(key) not in (None, default):
            raise ValueError("unsupported option: " + key)
    return float(t), float(p), k


def template(req, api):
    dialect = MuseGlimmer()
    names = {}
    if api == "responses":
        responses.check_request(req)
        msgs = responses.input_messages(req)
        tools, names, skipped = responses.request_tools(req)
        if skipped:
            raise ValueError("unsupported server-side tool")
        kw = responses.template_kwargs(req)
    elif api == "messages":
        msgs, tools, kw = frontend.anthropic_to_messages(req)
    else:
        msgs, tools, kw = frontend.openai_to_messages(req)
    if not msgs:
        raise ValueError("missing messages")
    kwargs = dialect.template_kwargs(kw)
    effort = dialect.effort_level(kwargs.get("reasoning_effort", "xhigh"))
    if effort not in ("low", "medium", "high", "xhigh"):
        raise ValueError("unsupported reasoning effort")
    choice = req.get("tool_choice", "auto")
    name = None
    if isinstance(choice, dict):
        name = choice.get("function", choice).get("name")
        choice = choice.get("type")
    extra = ""
    if choice == "none":
        tools = None
    elif choice in ("function", "tool", "required", "any"):
        if not tools:
            raise ValueError("tool_choice requires tools")
        if choice in ("function", "tool"):
            if name not in {t["name"] for t in tools} or not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
                raise ValueError("unknown tool")
        elif len(tools) == 1:
            name = tools[0]["name"]
        extra = dialect.forced_opening(name)
    elif choice not in ("auto", None):
        raise ValueError("unsupported tool choice")
    return msgs, tools, names, effort, extra


def prepare(media, req, api, context, count=False):
    openai.checked_n(req)
    openai.checked_stream_options(req)
    openai.checked_return_progress(req)
    stop_strings(req)
    if type(req.get("stream", False)) is not bool:
        raise ValueError("invalid stream flag")
    if api == "completions":
        prompt = req.get("prompt")
        if isinstance(prompt, str):
            ids = media.tokenizer.encode(prompt, add_special_tokens=True)
        elif isinstance(prompt, list) and all(type(t) is int and 0 <= t < 202048 for t in prompt):
            ids = prompt
        else:
            raise ValueError("expect one string or a list of token IDs")
        inputs, tools, names, extra = None, None, {}, ""
    else:
        msgs, tools, names, effort, extra = template(req, api)
        options = dict(
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=effort,
            response_format=req.get("response_format"),
        )
        if any(m.get("role") == "tool" for m in msgs):
            # Basalt's frontend already ordered the results and removed wire IDs.
            # Its Glimmer renderer names each result after the corresponding call.
            text = MuseGlimmer().template(media.tokenizer.chat_template).render(msgs, **options)
        else:
            text = media.tokenizer.apply_chat_template(msgs, tokenize=False, **options)
        ids, inputs = media.prepare(text + extra, msgs)
    if not ids or len(ids) > context or min(ids) < 0 or max(ids) >= 202048:
        raise ValueError("invalid or oversized input")
    if count:
        return ids
    limit = next(
        (
            req[k]
            for k in ("max_completion_tokens", "max_output_tokens", "max_tokens")
            if req.get(k) is not None
        ),
        min(8192, context - len(ids)),
    )
    if type(limit) is not int or limit < 1 or len(ids) + limit > context:
        raise ValueError("prompt plus output exceeds context or invalid token limit")
    opts = sampling(req)
    salt = req.get("cache_salt", "")
    if not isinstance(salt, str):
        raise ValueError("invalid cache_salt")
    seed = req.get("seed")
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < 1 << 63):
        raise ValueError("invalid seed")
    return Job(ids, limit, opts, media.encode(ids, inputs), salt, seed), tools, names, extra


class Turn:
    def __init__(self, engine, tokenizer, req, api, job, tools, names, extra):
        self.engine, self.tok, self.req, self.api = engine, tokenizer, req, api
        self.model = req["model"]
        self.job, self.tools, self.names, self.extra = job, tools, names, extra

    def prompt_progress(self, total):
        return dict(processed=self.job.offset, total=total)

    def run(self, *args, **kwargs):
        job = self.job
        decoder = DecodeStream(skip_special_tokens=False)
        parser = GlimmerParser(tools=self.tools, stream_tools=bool(self.req.get("stream")))
        stop = StopMatcher(stop_strings(self.req))
        if self.extra:
            parser.feed(self.extra)
        reasoning = emitted = 0
        raw = self.api == "completions"

        def feed(text):
            if not text:
                return
            if raw:
                yield "event", frontend.Event("content", text)
            else:
                for event in parser.feed(text):
                    yield "event", event

        try:
            while True:
                if self.engine.closed.is_set() or job.cancelled.is_set():
                    raise RuntimeError("worker inactive or consumer disconnected")
                try:
                    packet = job.output.get(timeout=1)
                except queue.Empty:
                    yield "ping", None
                    continue
                if packet is None:
                    raise RuntimeError("TP worker unavailable")
                if isinstance(packet, dict):
                    done = packet
                    break
                for t in packet:
                    emitted += 1
                    if t in (200001, 200008):
                        continue
                    reasoning += int(not raw and parser.state == "reasoning")
                    delta = decoder.step(self.tok.backend_tokenizer, t) or ""
                    yield from feed(stop.push(delta))
                    if stop.hit:
                        break
                if stop.hit:
                    done = dict(
                        finish="stop", completion_tokens=emitted, stop_sequence=stop.hit, reused=job.reused
                    )
                    break
            yield from feed(stop.flush())
            if not raw:
                for ev in parser.finish():
                    yield "event", ev
            done.update(prompt_tokens=len(job.ids), reasoning_tokens=reasoning)
            yield "done", done
        finally:
            job.cancelled.set()

    def chunks(self):
        args = (self, self.req, self.job.ids, True, self.tools, self.job.limit, self.job.cancelled)
        if self.api == "messages":
            yield from anthropic.anthropic_events(*args)
        elif self.api == "responses":
            assembler = responses.Assembler(self.req, self.model, len(self.job.ids), self.names, False)
            yield from assembler.start()
            for kind, value in self.run():
                if kind == "event":
                    yield from assembler.feed(value)
                elif kind == "done":
                    yield from assembler.finish(value)
                else:
                    yield None
        else:
            for chunk in openai.openai_chunks(*args, include_usage=openai.checked_stream_options(self.req)):
                if chunk and chunk["choices"]:
                    choice = chunk["choices"][0]
                    delta = choice["delta"]
                    if "reasoning_content" in delta:
                        delta["reasoning"] = delta["reasoning_content"]
                if chunk and self.api == "completions":
                    chunk["object"] = "text_completion"
                    for ch in chunk["choices"]:
                        ch["text"] = ch.pop("delta").get("content", "")
                yield chunk

    def collect(self):
        if self.api == "messages":
            return anthropic.anthropic_collect(self.chunks())
        if self.api == "responses":
            return responses.collect(self.chunks())
        if self.api == "completions":
            parts = []
            for chunk in self.chunks():
                if chunk:
                    last = chunk
                    parts.append(chunk["choices"][0]["text"])
            last["choices"][0]["text"] = "".join(parts)
            return last
        result = openai.openai_collect(self.chunks())
        message = result["choices"][0]["message"]
        if message.get("reasoning_content"):
            message["reasoning"] = message["reasoning_content"]
        return result

    def stream(self):
        try:
            for item in self.chunks():
                if item is None:
                    yield ": keep-alive\n\n"
                    continue
                prefix = ""
                if self.api == "messages":
                    name, item = item
                    prefix = "event: " + name + "\n"
                elif self.api == "responses":
                    prefix = "event: " + item["type"] + "\n"
                yield prefix + "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
            if self.api in ("chat", "completions"):
                yield "data: [DONE]\n\n"
        finally:
            self.job.cancelled.set()


def app_for(engine, media, aliases, key):
    if not aliases or len(set(aliases)) != len(aliases) or not key:
        raise ValueError("empty credentials or ambiguous model list")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    cards = {
        alias: dict(
            id=alias, object="model", owned_by="basalt", created=int(time.time()), max_model_len=engine.context
        )
        for alias in aliases
    }

    def error(code, message):
        return JSONResponse({"error": {"message": message, "code": code}}, status_code=code)

    @app.middleware("http")
    async def auth(request, call_next):
        if request.url.path != "/health":
            bearer = request.headers.get("authorization", "").encode()
            other = request.headers.get("x-api-key", "").encode()
            if not (hmac.compare_digest(bearer, b"Bearer " + key) or hmac.compare_digest(other, key)):
                return error(401, "unauthorized")
        return await call_next(request)

    @app.get("/health")
    def health():
        if engine.closed.is_set():
            return error(503, "worker unavailable")
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": list(cards.values())}

    @app.get("/v1/models/{model:path}")
    def model(model: str):
        return cards.get(model) or error(404, "unknown model")

    @app.get("/load")
    def stats():
        return dict(
            running=len(engine.active),
            waiting=engine.pending.qsize() + int(engine.waiting is not None),
            free_kv_pages=len(engine.pool.free),
        )

    @app.post("/tokenize")
    @app.post("/detokenize")
    @app.post("/v1/messages/count_tokens")
    @app.post("/v1/messages")
    @app.post("/v1/responses")
    @app.post("/v1/completions")
    @app.post("/v1/chat/completions")
    async def inference(request: Request):
        try:
            data = bytearray()
            async for block in request.stream():
                if len(data) + len(block) > 64 * (1 << 20):
                    return error(413, "body too large")
                data.extend(block)
            req = json.loads(data)
            if not isinstance(req, dict):
                raise ValueError("expected an object")
            path = request.url.path
            if req.setdefault("model", aliases[0]) not in cards:
                return error(404, "unknown model")
            if path == "/detokenize":
                tokens = req["tokens"]
                if not isinstance(tokens, list) or not all(type(i) is int and 0 <= i < 202048 for i in tokens):
                    raise ValueError("invalid tokens")
                return {"prompt": media.tokenizer.decode(tokens, skip_special_tokens=False)}
            api = (
                "messages"
                if path.startswith("/v1/messages")
                else (
                    "responses"
                    if path == "/v1/responses"
                    else "completions"
                    if path == "/v1/completions" or path == "/tokenize" and "prompt" in req
                    else "chat"
                )
            )
            count = path.endswith("count_tokens") or path == "/tokenize"
            result = await run_in_threadpool(prepare, media, req, api, engine.context, count)
            if count:
                if api == "messages":
                    return dict(input_tokens=len(result))
                return dict(count=len(result), tokens=result, max_model_len=engine.context)
            turn = Turn(engine, media.tokenizer, req, api, *result)
            engine.submit(turn.job)
        except queue.Full:
            return error(429, "request queue full")
        except (
            TemplateError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            OverflowError,
            OSError,
        ):
            return error(400, "invalid request, media or token budget")
        except RuntimeError:
            return error(503, "model unavailable")
        if req.get("stream"):
            return StreamingResponse(
                turn.stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                background=BackgroundTask(turn.job.cancelled.set),
            )
        result_task = asyncio.create_task(run_in_threadpool(turn.collect))
        try:
            while not result_task.done():
                if await request.is_disconnected():
                    return error(499, "client disconnected")
                await asyncio.wait({result_task}, timeout=0.5)
            return result_task.result()
        finally:
            turn.job.cancelled.set()
            if not result_task.done():
                result_task.cancel()

    return app
