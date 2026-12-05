"""OpenAI Chat Completions client (function tools) over plain httpx."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import httpx

from finance_agent.llm.base import LLMError, LLMResponse, Message, ToolCall, ToolSpec


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"authorization": f"Bearer {api_key}", "content-type": "application/json"}
        self._client = client or httpx.Client(timeout=timeout)

    @staticmethod
    def to_wire(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            if message.role == "user":
                wire.append({"role": "user", "content": message.content})
            elif message.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": message.content or None}
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": json.dumps(call.arguments or {})},
                        }
                        for call in message.tool_calls
                    ]
                wire.append(entry)
            else:
                wire.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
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
            "max_completion_tokens": max_tokens,
            "messages": self.to_wire(system, messages),
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
                }
                for t in tools
            ]
        try:
            response = self._client.post(self._url, headers=self._headers, json=body)
        except httpx.HTTPError as exc:
            raise LLMError(f"openai request failed: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise LLMError(f"openai returned HTTP {response.status_code}")
        try:
            payload = response.json()
            choice = payload["choices"][0]
            message = choice["message"]
            calls: list[ToolCall] = []
            for raw in message.get("tool_calls") or []:
                function = raw["function"]
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = None
                calls.append(
                    ToolCall(
                        id=str(raw["id"]),
                        name=str(function["name"]),
                        arguments=arguments if isinstance(arguments, dict) else None,
                    )
                )
            usage = payload.get("usage") or {}
            return LLMResponse(
                text=str(message.get("content") or ""),
                tool_calls=tuple(calls),
                stop_reason=str(choice.get("finish_reason") or ""),
                usage={k: int(v) for k, v in usage.items() if isinstance(v, int)},
            )
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise LLMError("openai response was not in the expected format") from exc
