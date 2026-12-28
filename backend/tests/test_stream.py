import asyncio
import enum

import httpx
import pytest

from app.core.config import Settings, get_settings
from app.routers.chat import get_model
from app.services.streaming import HEARTBEAT, stream_chat
from tests.conftest import parse_events
from tests.fakes import FAKE_TEXT, FakeChatModel


def no_tasks_left() -> bool:
    current = asyncio.current_task()
    return not [t for t in asyncio.all_tasks() if t is not current and not t.done()]


async def post_stream(app, message="hi"):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/api/v1/chat/stream", json={"message": message})


async def test_events_arrive_in_order(app):
    response = await post_stream(app)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    names = [name for name, _ in parse_events(response.text)]
    assert names[0] == "stream_start"
    assert names[-3:] == ["token", "metadata", "stream_end"]
    assert names.count("stream_start") == 1 and names.count("token") >= 1
    events = dict(parse_events(response.text))
    assert events["stream_start"] == {"provider": "fake", "model": "fake-chat"}
    assert events["metadata"]["finish_reason"] == "stop"
    assert events["stream_end"] == {"status": "completed"}
    assert no_tasks_left()


async def test_tokens_join_to_full_text(app):
    response = await post_stream(app)
    text = "".join(d["content"] for n, d in parse_events(response.text) if n == "token")
    assert text == FAKE_TEXT
    tokens = [d for n, d in parse_events(response.text) if n == "metadata"]
    assert tokens[0]["output_tokens"] == len(FakeChatModel()._words())
    assert no_tasks_left()


async def test_finish_reason_is_lower_case(app, fake_model):
    fake_model.finish_reason = "STOP"  # as Gemini sends it
    response = await post_stream(app)
    events = dict(parse_events(response.text))
    assert events["metadata"]["finish_reason"] == "stop"


async def test_finish_reason_enum_gives_its_name(app, fake_model):
    class Reason(enum.Enum):
        STOP = "STOP"

    fake_model.finish_reason = Reason.STOP
    response = await post_stream(app)
    events = dict(parse_events(response.text))
    assert events["metadata"]["finish_reason"] == "stop"


async def test_output_tokens_is_null_without_usage(app, fake_model):
    fake_model.report_usage = False
    response = await post_stream(app)
    events = dict(parse_events(response.text))
    assert events["metadata"]["output_tokens"] is None
    assert events["stream_end"] == {"status": "completed"}


async def test_output_tokens_adds_up_usage_spread_over_chunks(app, fake_model):
    fake_model.usage_on_every_chunk = True  # as Gemini sends it: new tokens only, then 0
    response = await post_stream(app)
    events = dict(parse_events(response.text))
    assert events["metadata"]["output_tokens"] == len(fake_model._words())


async def test_line_break_and_quote_survive(app):
    response = await post_stream(app)
    contents = [d["content"] for n, d in parse_events(response.text) if n == "token"]
    assert any("\n" in c for c in contents)
    assert any('"' in c for c in contents)
    # On the wire every data line is one line: a raw newline would have split the frame.
    assert all(
        line.startswith(("event: ", "data: ")) or not line for line in response.text.split("\n")
    )


async def test_failing_provider_gives_error_then_failed_end(app):
    class Broken(FakeChatModel):
        async def _astream(self, *args, **kwargs):
            raise RuntimeError("boom")
            yield  # pragma: no cover

    app.dependency_overrides[get_model] = lambda: Broken()
    response = await post_stream(app)
    events = parse_events(response.text)
    names = [n for n, _ in events]
    assert names == ["stream_start", "error", "stream_end"]
    assert events[1][1]["code"] == "PROVIDER_ERROR"
    assert "boom" not in response.text  # internal detail is logged, not sent
    assert events[2][1] == {"status": "failed"}
    assert no_tasks_left()


async def test_disconnect_cancels_model_call(caplog):
    model = FakeChatModel(token_delay_ms=20)
    calls = 0

    async def is_disconnected() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    caplog.set_level("INFO", logger="app.stream")
    got = [
        frame
        async for frame in stream_chat(
            model,
            "hi",
            provider="fake",
            model_name="fake-chat",
            is_disconnected=is_disconnected,
            poll_seconds=0.05,
        )
    ]
    assert got[0].startswith("event: stream_start")
    assert not any("stream_end" in f for f in got)
    assert model.closed is True
    assert "run cancelled" in caplog.text
    assert no_tasks_left()


async def test_real_client_disconnect_cancels_run(app, fake_model, live_server, caplog):
    """Close a real connection mid-stream. The server must cancel the model call."""
    fake_model.token_delay_ms = 50
    caplog.set_level("INFO", logger="app.stream")
    async with (
        httpx.AsyncClient(base_url=live_server, timeout=5) as client,
        client.stream("POST", "/api/v1/chat/stream", json={"message": "hi"}) as r,
    ):
        seen = 0
        async for line in r.aiter_lines():
            if line.startswith("event: token"):
                seen += 1
            if seen == 2:
                break  # leaving the block closes the connection
    for _ in range(40):
        if fake_model.closed:
            break
        await asyncio.sleep(0.05)
    assert fake_model.closed is True
    assert "run cancelled" in caplog.text


async def test_heartbeat_when_silent():
    model = FakeChatModel(token_delay_ms=400)
    frames = []
    async for frame in stream_chat(
        model,
        "hi",
        provider="fake",
        model_name="fake-chat",
        is_disconnected=lambda: asyncio.sleep(0, result=False),
        poll_seconds=0.02,
        heartbeat_seconds=0.1,
    ):
        frames.append(frame)
        if frame == HEARTBEAT:
            break
    assert HEARTBEAT in frames
    await asyncio.sleep(0.05)
    assert model.closed is True


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "   "}, {"message": "x" * 4001}, {}])
async def test_invalid_message_returns_422_in_error_shape(app, body):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/chat/stream", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR" and "message" in error and "details" in error


async def test_message_of_4000_characters_is_accepted(app):
    response = await post_stream(app, "x" * 4000)
    assert response.status_code == 200


async def test_openai_without_key_returns_400_and_no_stream(app, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app.dependency_overrides.pop(get_model)
    app.dependency_overrides[get_settings] = lambda: Settings(
        model_provider="openai", openai_api_key="", model_api_key=""
    )
    response = await post_stream(app)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "PROVIDER_KEY_MISSING"
    assert "text/event-stream" not in response.headers["content-type"]


async def test_invalid_message_without_key_returns_422_not_400(app):
    app.dependency_overrides.pop(get_model)
    app.dependency_overrides[get_settings] = lambda: Settings(
        model_provider="openai", openai_api_key="", model_api_key=""
    )
    response = await post_stream(app, "   ")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_health(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).json() == {"status": "ok"}


async def test_content_blocks_are_streamed_as_plain_text(app):
    """Some providers return content as a list of blocks. The client must get text only."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Blocks(FakeChatModel):
        async def _astream(self, *args, **kwargs):
            for word in ["Hello ", "world"]:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=[{"type": "text", "text": word}])
                )

    app.dependency_overrides[get_model] = lambda: Blocks()
    response = await post_stream(app)
    text = "".join(d["content"] for n, d in parse_events(response.text) if n == "token")
    assert text == "Hello world"
