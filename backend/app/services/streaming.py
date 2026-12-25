"""The feature: turn a model's token stream into SSE events, and stop when the client leaves.

A producer task reads tokens from the model and puts them on a queue. The
consumer below sends them as events. Every POLL_SECONDS it also asks whether the
client is still connected. If not, it cancels the producer, which cancels the
model call. That is what makes Stop end the work on the server.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

logger = logging.getLogger("app.stream")

POLL_SECONDS = 0.25
HEARTBEAT_SECONDS = 15.0
HEARTBEAT = ": ping\n\n"


def sse_event(event: str, data: dict[str, Any]) -> str:
    """One SSE frame. json.dumps escapes line breaks, so data is always a single line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _pump(model: BaseChatModel, message: str, queue: asyncio.Queue) -> None:
    """Producer: read the model stream and hand each piece to the queue."""
    finish_reason = "stop"
    output_tokens: int | None = None  # stays None when the provider reports no usage
    try:
        async for chunk in model.astream([HumanMessage(content=message)]):
            text = (
                chunk.text
            )  # plain text of the chunk, also when a provider returns content blocks
            if text:
                await queue.put(("token", text))
            reason = (chunk.response_metadata or {}).get("finish_reason")
            if reason:
                # Providers differ in case (Gemini sends "STOP") and some return an enum;
                # the event always carries the plain name in lower case.
                finish_reason = str(getattr(reason, "name", reason)).lower()
            if chunk.usage_metadata:
                # Each chunk reports its own new tokens, so they add up. Gemini spreads them
                # over the chunks; others put the whole count on one chunk.
                output_tokens = (output_tokens or 0) + chunk.usage_metadata["output_tokens"]
        await queue.put(("done", {"finish_reason": finish_reason, "output_tokens": output_tokens}))
    except asyncio.CancelledError:
        raise
    except Exception:  # the provider failed: report it as an event, not as a broken connection
        logger.exception("model call failed")
        await queue.put(("failed", None))


async def stream_chat(
    model: BaseChatModel,
    message: str,
    *,
    provider: str,
    model_name: str,
    is_disconnected: Callable[[], Awaitable[bool]],
    poll_seconds: float = POLL_SECONDS,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
) -> AsyncIterator[str]:
    queue: asyncio.Queue = asyncio.Queue()
    producer = asyncio.create_task(_pump(model, message, queue))
    finished = False
    loop = asyncio.get_running_loop()
    last_sent = loop.time()
    last_checked = loop.time()
    try:
        yield sse_event("stream_start", {"provider": provider, "model": model_name})
        last_sent = loop.time()
        while True:
            # Check the connection on a timer, so a busy stream is checked as well as an idle one.
            if loop.time() - last_checked >= poll_seconds:
                last_checked = loop.time()
                if await is_disconnected():
                    return  # finally block cancels the model call
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=poll_seconds)
            except TimeoutError:
                if loop.time() - last_sent >= heartbeat_seconds:
                    yield HEARTBEAT
                    last_sent = loop.time()
                continue
            if kind == "token":
                yield sse_event("token", {"content": payload})
            elif kind == "done":
                yield sse_event("metadata", payload)
                yield sse_event("stream_end", {"status": "completed"})
                finished = True
                return
            else:
                yield sse_event(
                    "error", {"code": "PROVIDER_ERROR", "message": "The model call failed."}
                )
                yield sse_event("stream_end", {"status": "failed"})
                finished = True
                return
            last_sent = loop.time()
    finally:
        # Runs on normal end, client disconnect (generator closed or cancelled) and errors.
        if not producer.done():
            producer.cancel()
        # The producer already logged its own failure; only its end matters here.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await producer
        if not finished:
            logger.info("run cancelled")
