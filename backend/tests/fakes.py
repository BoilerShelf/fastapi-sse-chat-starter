"""A LangChain chat model for tests. It needs no key and never touches the network.

It yields the same words every time, with a short delay between them, so the
tests behave the same way on every run. The text includes a line
break and double quotes on purpose: they must survive the SSE round trip.
"""

import asyncio
import re
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

FAKE_TEXT = (
    'Server-Sent Events let a server push "tokens" to the browser over one HTTP response.\n'
    "Each token is sent as one JSON object, so line breaks and quotes stay intact. "
    "Press Stop and the server cancels this run."
)


def _usage(output_tokens: int) -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": output_tokens, "total_tokens": output_tokens}


class FakeChatModel(BaseChatModel):
    token_delay_ms: int = 120
    text: str = FAKE_TEXT
    # Set to True when the stream ends for any reason, including cancellation.
    closed: bool = False
    # What the last chunk reports. Some providers send upper case or no usage at all.
    finish_reason: str = "stop"
    report_usage: bool = True
    # Gemini reports usage on every chunk as that chunk's new tokens, ending with 0.
    usage_on_every_chunk: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    @property
    def model_name(self) -> str:
        return "fake-chat"

    def _words(self) -> list[str]:
        return re.findall(r"\S+\s*", self.text)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = AIMessageChunk(content=self.text)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        words = self._words()
        try:
            for word in words:
                await asyncio.sleep(self.token_delay_ms / 1000)
                usage = _usage(1) if self.usage_on_every_chunk else None
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=word, usage_metadata=usage)
                )
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    response_metadata={"finish_reason": self.finish_reason},
                    usage_metadata=(
                        _usage(0 if self.usage_on_every_chunk else len(words))
                        if self.report_usage
                        else None
                    ),
                )
            )
        finally:
            self.closed = True
