from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings, get_settings
from app.providers import build_chat_model, describe
from app.schemas.chat import ChatRequest
from app.services.streaming import stream_chat

router = APIRouter(prefix="/chat", tags=["chat"])


def get_model(body: ChatRequest, settings: Settings = Depends(get_settings)) -> BaseChatModel:
    """Dependency so tests can swap the model.

    Configuration errors such as PROVIDER_KEY_MISSING are raised here, before any stream starts.
    `body` is declared so FastAPI validates the request first: an invalid message gets 422
    even when the model is not configured. FastAPI shares it with the route's `body`.
    """
    return build_chat_model(settings)


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    model: BaseChatModel = Depends(get_model),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    provider, model_name = describe(settings, model)
    events = stream_chat(
        model,
        body.message,
        provider=provider,
        model_name=model_name,
        is_disconnected=request.is_disconnected,
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
