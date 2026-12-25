import asyncio

import httpx
import pytest
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.providers import build_chat_model, describe, get_provider, langchain_provider
from app.providers.custom_provider import CustomProvider
from app.providers.langchain_provider import LangChainProvider
from app.providers.llamaindex_provider import LlamaIndexProvider
from app.routers.chat import get_model
from tests import factory_models
from tests.conftest import parse_events
from tests.fakes import FAKE_TEXT


def settings(**values) -> Settings:
    base = {"model_api_key": "", "openai_api_key": "", "model_factory": ""}
    return Settings(_env_file=None, **{**base, **values})


def test_openai_with_a_key_builds_a_chat_model_without_network():
    model = build_chat_model(settings(model_provider="openai", openai_api_key="sk-test"))
    assert isinstance(model, BaseChatModel)
    assert model.stream_usage is True  # lets the metadata event report output tokens


def test_model_api_key_works_for_any_provider():
    model = build_chat_model(settings(model_provider="openai", model_api_key="sk-test"))
    assert isinstance(model, BaseChatModel)


def test_openai_without_a_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="openai"))
    assert error.value.code == "PROVIDER_KEY_MISSING" and error.value.status_code == 400
    assert "OPENAI_API_KEY" in error.value.message


def test_other_provider_without_a_key_names_its_variable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="anthropic"))
    assert error.value.code == "PROVIDER_KEY_MISSING"
    assert "ANTHROPIC_API_KEY" in error.value.message


def test_missing_provider_package_names_the_extra(monkeypatch):
    def not_installed(*args, **kwargs):
        raise ImportError("No module named langchain_anthropic")

    monkeypatch.setattr(langchain_provider, "init_chat_model", not_installed)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="anthropic", model_api_key="k"))
    assert error.value.code == "PROVIDER_PACKAGE_MISSING"
    assert "uv sync --extra anthropic" in error.value.message


def test_unknown_provider_is_a_clear_error():
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="nope", model_api_key="k"))
    assert error.value.code == "PROVIDER_UNKNOWN"


def test_the_key_is_not_in_the_settings_repr():
    assert "sk-secret" not in repr(settings(openai_api_key="sk-secret", model_api_key="sk-secret"))


def test_factory_returns_a_langchain_model():
    model = build_chat_model(
        settings(model_provider="custom", model_factory="tests.factory_models:build_fake")
    )
    assert isinstance(model, BaseChatModel)


@pytest.mark.parametrize(
    "path",
    [
        "nonexistent_module:build",
        "tests.factory_models:missing",
        "tests.factory_models:build_not_a_model",
        "nocolon",
    ],
)
def test_bad_factory_is_a_clear_error(path):
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="custom", model_factory=path))
    assert error.value.code == "MODEL_FACTORY_INVALID"


async def test_factory_model_streams_through_the_route(app):
    app.dependency_overrides.pop(get_model)
    app.dependency_overrides[get_settings] = lambda: settings(
        model_provider="custom", model_factory="tests.factory_models:build_fake"
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/chat/stream", json={"message": "hi"})
    events = parse_events(response.text)
    assert dict(events)["stream_start"]["provider"] == "custom"
    assert "".join(d["content"] for n, d in events if n == "token") == FAKE_TEXT


# LlamaIndex tests need the optional extra: uv sync --extra llamaindex
async def test_llamaindex_llm_streams_through_the_adapter(app):
    pytest.importorskip("llama_index.core")
    app.dependency_overrides.pop(get_model)
    app.dependency_overrides[get_settings] = lambda: settings(
        model_provider="custom", model_factory="tests.factory_models:build_llamaindex_llm"
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/chat/stream", json={"message": "hi"})
    events = parse_events(response.text)
    names = [n for n, _ in events]
    assert names[0] == "stream_start" and names[-1] == "stream_end"
    assert dict(events)["stream_start"] == {"provider": "custom", "model": "fake-llamaindex"}
    text = "".join(d["content"] for n, d in events if n == "token")
    assert text.strip() == FAKE_TEXT.strip()


async def test_cancel_closes_the_llamaindex_stream(app, live_server, caplog):
    pytest.importorskip("llama_index.core")
    app.dependency_overrides.pop(get_model)
    app.dependency_overrides[get_settings] = lambda: settings(
        model_provider="custom", model_factory="tests.factory_models:build_slow_llamaindex_llm"
    )
    caplog.set_level("INFO", logger="app.stream")
    async with (
        httpx.AsyncClient(base_url=live_server, timeout=5) as client,
        client.stream("POST", "/api/v1/chat/stream", json={"message": "hi"}) as r,
    ):
        seen = 0
        async for line in r.aiter_lines():
            seen += line.startswith("event: token")
            if seen == 2:
                break
    for _ in range(40):
        if factory_models.state.closed:
            break
        await asyncio.sleep(0.05)
    assert factory_models.state.closed is True
    assert "run cancelled" in caplog.text


async def test_closing_the_adapter_stream_closes_the_llamaindex_stream():
    """The case the route test cannot reach: the consumer stops while the adapter is at a yield."""
    from app.providers.llamaindex_provider import LlamaIndexChatModel

    pytest.importorskip("llama_index.core")
    llm = factory_models.build_slow_llamaindex_llm()
    stream = LlamaIndexChatModel(llm=llm)._astream([])
    await anext(stream)
    assert factory_models.state.closed is False
    await stream.aclose()
    assert factory_models.state.closed is True


# The registry: MODEL_PROVIDER picks a provider family.
@pytest.mark.parametrize(
    "name, family",
    [
        ("openai", LangChainProvider),
        ("langchain:anthropic", LangChainProvider),
        ("llamaindex:openai", LlamaIndexProvider),
        ("custom", CustomProvider),
    ],
)
def test_model_provider_picks_the_family(name, family):
    assert isinstance(get_provider(name), family)


def test_langchain_prefix_is_the_same_as_a_bare_name():
    model = build_chat_model(settings(model_provider="langchain:openai", model_api_key="sk-test"))
    assert isinstance(model, BaseChatModel)


def test_custom_without_a_factory_is_a_clear_error():
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="custom"))
    assert error.value.code == "MODEL_FACTORY_INVALID" and "MODEL_FACTORY" in error.value.message


def test_describe_names_the_provider_and_model():
    chosen = settings(model_provider="openai", model_name="m1")
    assert describe(chosen, object()) == ("openai", "m1")
    custom = settings(model_provider="custom", model_factory="tests.factory_models:build_fake")
    assert describe(custom, build_chat_model(custom)) == ("custom", "fake-chat")


# LlamaIndex as a provider needs the optional extra: uv sync --extra llamaindex
def test_llamaindex_openai_builds_without_network():
    from app.providers.llamaindex_provider import LlamaIndexChatModel

    pytest.importorskip("llama_index.llms.openai")
    model = build_chat_model(
        settings(model_provider="llamaindex:openai", model_name="gpt-4o", model_api_key="sk-test")
    )
    assert isinstance(model, LlamaIndexChatModel)
    assert describe(settings(model_provider="llamaindex:openai", model_name="gpt-4o"), model) == (
        "llamaindex:openai",
        "gpt-4o",
    )


def test_llamaindex_openai_without_a_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="llamaindex:openai"))
    assert error.value.code == "PROVIDER_KEY_MISSING" and "OPENAI_API_KEY" in error.value.message


def test_unknown_llamaindex_choice_lists_the_supported_ones():
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="llamaindex:nope", model_api_key="k"))
    assert error.value.code == "PROVIDER_UNKNOWN" and "llamaindex:openai" in error.value.message


def test_llamaindex_package_missing_names_the_extra(monkeypatch):
    import importlib

    def missing(name, *args, **kwargs):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(AppError) as error:
        build_chat_model(settings(model_provider="llamaindex:openai", model_api_key="k"))
    assert error.value.code == "PROVIDER_PACKAGE_MISSING"
    assert "uv sync --extra llamaindex" in error.value.message


def test_a_llamaindex_llm_whose_metadata_raises_still_gets_a_model_name():
    """llama-index-llms-openai raises from metadata for a model id it does not know."""
    from app.providers.llamaindex_provider import LlamaIndexChatModel

    class Strict:
        @property
        def metadata(self):
            raise ValueError("Unknown model")

    model = LlamaIndexChatModel(llm=Strict())
    assert model.model_name == "llamaindex"
