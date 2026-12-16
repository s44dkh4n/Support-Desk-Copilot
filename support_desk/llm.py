"""Groq model access with retry on malformed tool calls and fallback on rate limits."""
from typing import Callable

from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq

from .config import GROQ_FALLBACK_MODEL, GROQ_MODEL


class LLMUnavailable(RuntimeError):
    """Every configured model failed or is rate limited."""


def get_llm(model: str = GROQ_MODEL) -> ChatGroq:
    return ChatGroq(model=model, temperature=0, max_retries=2)


def invoke(build: Callable, messages):
    """Run `build(llm).invoke(messages)`, trying the primary model then the fallback.

    - Groq sometimes returns `tool_use_failed` or unparseable structured output: retry once.
    - A 429 / rate-limit error moves on to the next model.
    """
    last_error = None
    for model in dict.fromkeys([GROQ_MODEL, GROQ_FALLBACK_MODEL]):
        runnable = build(get_llm(model))
        for _ in range(2):
            try:
                return runnable.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - classify by message
                last_error = exc
                text = str(exc).lower()
                if (isinstance(exc, OutputParserException) or "tool_use_failed" in text
                        or "failed to call a function" in text):
                    continue  # malformed tool call or structured output: retry, then try the next model
                if "rate_limit" in text or "rate limit" in text or "429" in text:
                    break
                raise
    raise LLMUnavailable(f"All models failed or are rate limited: {last_error}")
