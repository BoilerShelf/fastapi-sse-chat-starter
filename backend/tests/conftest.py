import asyncio
import json

import pytest
import uvicorn
from fastapi import FastAPI

from app.core.config import Settings, get_settings
from app.routers.chat import get_model
from main import create_app
from tests.fakes import FakeChatModel


def parse_events(raw: str) -> list[tuple[str, dict]]:
    """Decode an SSE body into (event, data) pairs. Comment lines are skipped."""
    events = []
    for frame in raw.split("\n\n"):
        name, data = None, None
        for line in frame.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        if name:
            events.append((name, data))
    return events


@pytest.fixture
def fake_model() -> FakeChatModel:
    return FakeChatModel(token_delay_ms=1)


@pytest.fixture
def app(fake_model: FakeChatModel) -> FastAPI:
    app = create_app()
    app.dependency_overrides[get_model] = lambda: fake_model
    app.dependency_overrides[get_settings] = lambda: Settings(
        model_provider="fake", model_name="fake-chat"
    )
    return app


@pytest.fixture
async def live_server(app: FastAPI):
    """The real app on a real socket, so a client can really disconnect."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    await task
