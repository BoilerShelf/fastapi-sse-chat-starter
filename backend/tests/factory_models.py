"""Model factories used by the tests. MODEL_FACTORY points here as tests.factory_models:<name>."""

import asyncio
from types import SimpleNamespace

from tests.fakes import FAKE_TEXT, FakeChatModel

WORDS = FAKE_TEXT.split(" ")
state = SimpleNamespace(closed=False)


def build_fake() -> FakeChatModel:
    return FakeChatModel(token_delay_ms=1)


def build_not_a_model() -> object:
    return object()


def build_llamaindex_llm():
    """A real LlamaIndex CustomLLM. Needs llama-index-core (the llamaindex extra)."""
    from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
    from llama_index.core.llms.callbacks import llm_completion_callback

    class FakeLlamaIndexLLM(CustomLLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="fake-llamaindex")

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs):
            return CompletionResponse(text=FAKE_TEXT)

        @llm_completion_callback()
        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
            text = ""
            for word in WORDS:
                text += word + " "
                yield CompletionResponse(text=text, delta=word + " ")

    return FakeLlamaIndexLLM()


class SlowStreamLLM:
    """Duck-typed LlamaIndex LLM whose stream records when it is closed."""

    async def astream_chat(self, messages):
        async def gen():
            try:
                for word in WORDS:
                    await asyncio.sleep(0.05)
                    yield SimpleNamespace(delta=word + " ")
            finally:
                state.closed = True

        stream = gen()
        state.stream = stream  # a held reference stops garbage collection from closing it for us
        return stream


def build_slow_llamaindex_llm() -> SlowStreamLLM:
    state.closed = False
    return SlowStreamLLM()
