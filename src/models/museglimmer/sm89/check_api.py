"""CPU-only API/scheduler checks. Token fixtures are not performance or model tests."""

import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient
from PIL import Image

from api import app_for, prepare
from media import Media
from pages import MAX_CONTEXT, PAGE
from scheduler import Job, Scheduler
from serve.engine.image_source import ImageSources


class Fixture:
    """Only the TP dispatch boundary is scripted. All parsing and scheduling is real."""

    def __init__(self, tok):
        self.tok, self.streams = tok, {}
        self.answer = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>hello 蓝色<|eot|>"
        self.peak = 0
        self.media_rows = 0

    def __call__(self, cmd):
        if cmd[0] == "prefill":
            if cmd[-1]:
                self.media_rows += len(cmd[-1][0])
            if cmd[4]:
                ids = self.tok.encode(self.answer, add_special_tokens=False)
                self.streams[cmd[1]] = iter(ids)
                return next(self.streams[cmd[1]])
        if cmd[0] == "decode":
            self.peak = max(self.peak, len(cmd[1]))
            return [[1, next(self.streams[row[0]], 200008)] for row in cmd[1]]


def scheduling():
    def dispatch(cmd):
        if cmd[0] == "decode":
            return [[2, 17, 23] for _ in cmd[1]]
        if cmd[0] == "prefill":
            return 4

    opts = SimpleNamespace(slots=32, budget=2 * (MAX_CONTEXT + PAGE), context=MAX_CONTEXT, chunk=2048)
    engine = Scheduler(opts, dispatch)
    sample = (1.0, 0.95, 64)
    jobs = [Job([i] * 10, 128, sample) for i in range(33)]
    for job in jobs:
        engine.submit(job)
    for _ in range(32):
        engine.tick()
    assert len(engine.active) == 32 and engine.waiting is jobs[32] and jobs[31].generated == 1
    jobs[3].cancelled.set()
    engine.tick()
    assert len(engine.active) == 32 and jobs[32].slot == jobs[3].slot and jobs[32].generated == 1
    assert not engine.waiting
    for j in jobs:
        j.cancelled.set()
    engine.tick()
    assert not engine.active and not engine.pool.used
    # Actual one-million-token scheduler pass, with no inference.
    requests = [Job([i] * (MAX_CONTEXT - 2), 2, sample) for i in (1, 2)]
    for j in requests:
        engine.submit(j)
    engine.tick()
    assert len(engine.active) == 2 and not engine.pool.free
    for _ in range(1024):
        engine.tick()
    assert all(j.generated == 2 and j.offset == MAX_CONTEXT - 2 for j in requests)
    assert not engine.active
    print("scheduler: 32 active + 1 queued, cancel/reuse; two 1M reservations and 1024 chunks", flush=True)


def check(folder, aliases, key):
    scheduling()
    media = Media(folder, ImageSources(remote_only=True))
    fixture = Fixture(media.tokenizer)
    args = SimpleNamespace(context=MAX_CONTEXT, budget=2 * (MAX_CONTEXT + PAGE), slots=32, chunk=2048)
    engine = Scheduler(args, fixture)
    app = app_for(engine, media, aliases, key)
    engine.thread.start()
    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/v1/models").status_code == 401
            assert client.get("/v1/models", headers={"x-api-key": "wrong"}).status_code == 401
            assert client.get("/v1/models", headers={"x-api-key": key.decode()}).status_code == 200
            client.headers.update({"authorization": "Bearer " + key.decode()})
            cards = client.get("/v1/models").json()["data"]
            assert [x["id"] for x in cards] == aliases and all(x["max_model_len"] == MAX_CONTEXT for x in cards)
            print("auth and aliases", len(cards), flush=True)
            msgs = [dict(role="user", content="say hi")]
            req = dict(messages=msgs, model=aliases[0], max_tokens=100)
            chat = "/v1/chat/completions"

            def post(path=chat, body=req):
                response = client.post(path, json=body)
                if response.status_code != 200:
                    raise AssertionError((path, response.status_code, response.text[:140]))
                return response

            for level in ("low", "medium", "high", "xhigh"):
                real = post("/tokenize", dict(req, reasoning_effort=level)).json()["tokens"]
                expected = media.tokenizer.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=True, return_dict=False, reasoning_effort=level
                )
                assert real == expected, (level, len(real), len(expected))
            assert prepare(media, req, "chat", MAX_CONTEXT)[0].sampling == (1.0, 0.95, 64)
            assert prepare(media, dict(req, seed=0), "chat", MAX_CONTEXT)[0].seed == 0
            for bad in (
                dict(seed="bad"),
                dict(max_tokens=MAX_CONTEXT),
                dict(model="missing"),
                dict(top_k=100),
                dict(messages=[]),
                dict(reasoning_effort="invalid"),
                dict(n=2),
            ):
                assert client.post(chat, json=dict(req, **bad)).status_code in (400, 404)
            answer = post().json()
            message = answer["choices"][0]["message"]
            assert message["content"] == "hello 蓝色" and message["reasoning"] == "think", message
            assert post(body=dict(req, stop=[" 蓝"])).json()["choices"][0]["message"]["content"] == "hello"
            assert post().json()["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            assert (
                post(body=dict(req, cache_salt="distinct")).json()["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ]
                == 0
            )
            chunks = post(body=dict(req, stream=True, stream_options={"include_usage": True})).text
            assert "data: [DONE]" in chunks and "reasoning_content" in chunks and "completion_tokens" in chunks
            for name in aliases:
                assert post(body=dict(req, model=name)).json()["model"] == name
            print(
                "four official templates, default sampling, chat, SSE, prefix, invalid requests OK", flush=True
            )
            path = "/v1/messages"
            assert post(path + "/count_tokens", req).json()["input_tokens"] == answer["usage"]["prompt_tokens"]
            assert post(path, req).json()["stop_reason"] == "end_turn"
            assert "message_stop" in post(path, dict(req, stream=True)).text
            assert post("/v1/responses", dict(input="hi")).json()["status"] == "completed"
            assert "response.completed" in post("/v1/responses", dict(input="hi", stream=True)).text
            assert post("/v1/completions", dict(prompt="hi")).json()["choices"][0]["text"]
            print("Messages, Responses, legacy completions OK", flush=True)
            tool = dict(
                type="function",
                function=dict(
                    name="read_sensor",
                    parameters=dict(type="object", properties=dict(sensor_id=dict(type="integer"))),
                ),
            )
            body = dict(req, tools=[tool])
            fixture.answer = (
                ' to=read_sensor<|message|><atem:function_calls><atem:invoke name="read_sensor">'
                '<atem:parameter name="sensor_id">37</atem:parameter></atem:invoke>'
                "</atem:function_calls><|eom|><|eot|>"
            )
            call = post(body=body).json()["choices"][0]
            assert call["finish_reason"] == "tool_calls", call
            fn = call["message"]["tool_calls"][0]["function"]
            assert fn["name"] == "read_sensor" and json.loads(fn["arguments"]) == {"sensor_id": 37}, fn
            assert "tool_calls" in post(body=dict(body, stream=True)).text
            fixture.answer = fixture.answer.split('name="read_sensor">')[1]
            assert (
                post(
                    body=dict(body, tool_choice={"type": "function", "function": {"name": "read_sensor"}})
                ).json()["choices"][0]["finish_reason"]
                == "tool_calls"
            )
            calls = [
                dict(id=cid, type="function", function=dict(name=name, arguments="{}"))
                for cid, name in (("a", "read_sensor"), ("b", "read_other"))
            ]
            results = [
                dict(role="tool", tool_call_id="b", content="second_result"),
                dict(role="tool", tool_call_id="a", content="first_result"),
            ]
            followup = dict(
                body, messages=msgs + [dict(role="assistant", content="", tool_calls=calls)] + results
            )
            tokens = post("/tokenize", followup).json()["tokens"]
            history = media.tokenizer.decode(tokens, skip_special_tokens=False)
            assert (
                history.index("<|start|>tool read_sensor<|message|>")
                < history.index("first_result")
                < history.index("<|start|>tool read_other<|message|>")
                < history.index("second_result")
            )
            print("out-of-order tool results restored with names OK", flush=True)
            print("auto, named and streaming tools with typed arguments OK", flush=True)
            fixture.answer = " to=user<|message|>Blue<|eot|>"
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), "blue").save(buf, format="PNG")
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
                },
                {"type": "text", "text": "color?"},
            ]
            image = dict(req, messages=[dict(role="user", content=content)])
            ids = post("/tokenize", image).json()["tokens"]
            assert ids[0] == 200000 and ids[1] != ids[0]
            assert post(body=image).json()["choices"][0]["message"]["content"] == "Blue"
            assert fixture.media_rows == 9
            content[0]["image_url"]["url"] = "file:///untrusted"
            assert client.post(chat, json=image).status_code == 400
            with ThreadPoolExecutor(8) as threads:
                replies = list(
                    threads.map(lambda i: post(body=dict(req, cache_salt=str(i))).status_code, range(16))
                )
            assert replies == [200] * 16
            print(
                "real vision features dispatched",
                fixture.media_rows,
                "parallel HTTP requests",
                len(replies),
                "fixture peak decode batch",
                fixture.peak,
                "CUDA initialized",
                torch.cuda.is_initialized(),
                flush=True,
            )
    finally:
        engine.closed.set()
        engine.thread.join(3)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    import secrets

    check(sys.argv[1], ["primary", "compat"], secrets.token_hex(32).encode())
