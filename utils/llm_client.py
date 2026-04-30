"""
utils/llm_client.py — Resilient OpenAI async client.

Features:
- Single shared AsyncOpenAI instance
- Model fallback chain: tries each model with exponential-backoff retry
- Streaming and non-streaming paths
- Per-call timeout enforcement
- Token counting helper
"""
from __future__ import annotations

import asyncio
from typing import AsyncGenerator, Dict, List, Optional

import tiktoken
from openai import AsyncOpenAI, OpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)

_RETRY_KWARGS = dict(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)


class LLMClient:
    """
    Wrapper around AsyncOpenAI that provides:
    - Model-chain fallback (primary → secondary → …)
    - Per-attempt retry with exponential backoff
    - Optional per-call timeout
    - Transparent streaming
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._async_client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._sync_client  = OpenAI(api_key=settings.openai_api_key)
        self._settings = settings

    @property
    def sync_client(self) -> OpenAI:
        return self._sync_client

    @property
    def async_client(self) -> AsyncOpenAI:
        return self._async_client

    async def complete(
        self,
        messages: List[Dict],
        model_chain: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """
        Non-streaming completion.
        Tries each model in chain; retries each up to 4× before moving on.
        """
        chain = model_chain or self._settings.classifier_models
        last_exc: Exception = RuntimeError("No models configured.")

        for model in chain:
            try:
                async for attempt in AsyncRetrying(**_RETRY_KWARGS):
                    with attempt:
                        log.debug("llm.complete", model=model, messages_count=len(messages))
                        coro = self._async_client.chat.completions.create(
                            model=model,
                            messages=messages,
                            stream=False,
                            **kwargs,
                        )
                        if timeout:
                            response = await asyncio.wait_for(coro, timeout=timeout)
                        else:
                            response = await coro
                        return response
            except asyncio.TimeoutError as exc:
                log.warning("llm.timeout", model=model, timeout=timeout)
                last_exc = exc
            except Exception as exc:
                log.warning("llm.model_failed", model=model, error=str(exc))
                last_exc = exc

        log.error("llm.all_models_exhausted", chain=chain, error=str(last_exc))
        raise last_exc

    async def stream(
        self,
        messages: List[Dict],
        model_chain: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """
        Streaming completion.
        Yields string chunks. Falls back to next model on failure.
        """
        chain = model_chain or self._settings.generation_models
        last_exc: Exception = RuntimeError("No models configured.")

        for model in chain:
            try:
                async for attempt in AsyncRetrying(
                    retry=retry_if_exception_type(Exception),
                    wait=wait_exponential(multiplier=1, min=2, max=30),
                    stop=stop_after_attempt(3),
                    reraise=True,
                ):
                    with attempt:
                        log.debug("llm.stream", model=model)
                        coro = self._async_client.chat.completions.create(
                            model=model,
                            messages=messages,
                            stream=True,
                            **kwargs,
                        )
                        if timeout:
                            stream_obj = await asyncio.wait_for(coro, timeout=timeout)
                        else:
                            stream_obj = await coro

                        async for chunk in stream_obj:
                            if (
                                chunk.choices
                                and chunk.choices[0].delta
                                and chunk.choices[0].delta.content
                            ):
                                yield chunk.choices[0].delta.content
                        return  # success
            except asyncio.TimeoutError as exc:
                log.warning("llm.stream.timeout", model=model)
                last_exc = exc
            except Exception as exc:
                log.warning("llm.stream.model_failed", model=model, error=str(exc))
                last_exc = exc

        log.error("llm.stream.exhausted", chain=chain)
        yield f"[Error: {last_exc}]"

    def count_tokens(self, text: str, model: str = "gpt-4o-mini") -> int:
        try:
            enc = tiktoken.encoding_for_model(model)
            return len(enc.encode(text))
        except Exception:
            return len(text) // 4


# Singleton
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client