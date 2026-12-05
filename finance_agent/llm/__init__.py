"""LLM provider abstraction (Anthropic and OpenAI) and the factory that picks one."""

from __future__ import annotations

from finance_agent.config import Settings
from finance_agent.llm.anthropic import AnthropicProvider
from finance_agent.llm.base import LLMError, LLMProvider, LLMResponse, Message, ToolCall, ToolSpec
from finance_agent.llm.openai import OpenAIProvider

__all__ = [
    "AnthropicProvider",
    "LLMError",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "OpenAIProvider",
    "ToolCall",
    "ToolSpec",
    "build_provider",
]


def build_provider(settings: Settings) -> LLMProvider | None:
    """Return the configured provider, or None to run fully offline."""
    if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            base_url=settings.anthropic_base_url,
            api_version=settings.anthropic_version,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_seconds,
        )
    return None
