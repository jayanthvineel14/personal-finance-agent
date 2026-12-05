"""Anthropic Messages API client (tool use) over plain httpx."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from finance_agent.llm.base import LLMError, LLMResponse, Message, ToolCall, ToolSpec


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com",
        api_version: str = "2026-10-21",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._url = base_url.rstrip("/") + "/v1/messages"
        self._headers = {
            "x-api-key": api_key,
            "anthropic-version": api_version,
            "content-type": "application/json",
        }
        self._client = client or httpx.Client(timeout=timeout)

    @staticmethod
    def to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "user":
                wire.append({"role": "user", "content": message.content})
            elif message.role == "assistant" and message.raw_content is not None:
                # Echo the original blocks so thinking signatures stay intact across tool turns.
                wire.append({"role": "assistant", "content": message.raw_content})
            elif message.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks.extend(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments or {}}
                    for call in message.tool_calls
                )
                wire.append({"role": "assistant", "content": blocks or message.content})
            else:
                result = {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": message.content,
                    "is_error": message.is_error,
                }
                # Consecutive tool results belong in one user turn.
                previous = wire[-1] if wire else None
                if previous and previous["role"] == "user" and isinstance(previous["content"], list):
                    previous["content"].append(result)
                else:
                    wire.append({"role": "user", "content": [result]})
        return wire

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": self.to_wire(messages),
        }
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
            ]
        try:
            response = self._client.post(self._url, headers=self._headers, json=body)
        except httpx.HTTPError as exc:
            raise LLMError(f"anthropic request failed: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise LLMError(f"anthropic returned HTTP {response.status_code}")
        try:
            payload = response.json()
            texts: list[str] = []
            calls: list[ToolCall] = []
            for block in payload["content"]:
                if block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
                elif block.get("type") == "tool_use":
                    arguments = block.get("input")
                    calls.append(
                        ToolCall(
                            id=str(block["id"]),
                            name=str(block["name"]),
                            arguments=arguments if isinstance(arguments, dict) else None,
                        )
                    )
            usage = payload.get("usage") or {}
            return LLMResponse(
                text="".join(texts),
                tool_calls=tuple(calls),
                stop_reason=str(payload.get("stop_reason") or ""),
                usage={k: int(v) for k, v in usage.items() if isinstance(v, int)},
                raw_content=[block for block in payload["content"] if isinstance(block, dict)],
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("anthropic response was not in the expected format") from exc
