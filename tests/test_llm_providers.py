from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from finance_agent.agent.tools import tool_specs
from finance_agent.llm import AnthropicProvider, OpenAIProvider, build_provider
from finance_agent.llm.base import LLMError, Message, ToolCall

from .conftest import make_settings


def _client(response: dict[str, Any] | None, captured: list[httpx.Request], status: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(status, json=response or {})

    return httpx.Client(transport=httpx.MockTransport(handler))


CONVERSATION = [
    Message.user("How much did I spend?"),
    Message(
        role="assistant",
        content="Let me check.",
        tool_calls=(ToolCall("call_1", "get_spending", {"month": "2026-11"}),),
    ),
    Message.tool_result("call_1", '{"ok": true}'),
]


def test_anthropic_request_and_tool_use_parsing() -> None:
    captured: list[httpx.Request] = []
    reply = {
        "content": [
            {"type": "thinking", "thinking": "...", "signature": "sig"},
            {"type": "text", "text": "Checking budgets."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_budget_status", "input": {"month": "2026-11"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    provider = AnthropicProvider(api_key="sk-test", model="claude-test", client=_client(reply, captured))
    response = provider.complete(system="sys", messages=CONVERSATION, tools=tool_specs(), max_tokens=500)

    request = captured[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "sk-test"
    assert request.headers["anthropic-version"] == "2026-10-21"
    body = json.loads(request.content)
    assert body["model"] == "claude-test"
    assert body["system"] == "sys"
    assert body["max_tokens"] == 500
    assert "temperature" not in body
    assert {t["name"] for t in body["tools"]} >= {"get_spending", "propose_rebalance"}
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert body["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "call_1", "name": "get_spending", "input": {"month": "2026-11"}},
        ],
    }
    assert body["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "call_1",
        "content": '{"ok": true}',
        "is_error": False,
    }

    assert response.text == "Checking budgets."
    assert response.tool_calls == (ToolCall("toolu_1", "get_budget_status", {"month": "2026-11"}),)
    assert response.stop_reason == "tool_use"
    assert response.usage == {"input_tokens": 10, "output_tokens": 5}
    # The raw blocks (including thinking) are echoed back verbatim on the next turn.
    echoed = AnthropicProvider.to_wire([response.as_message()])[0]
    assert echoed["content"][0]["type"] == "thinking"


def test_anthropic_groups_parallel_tool_results_into_one_user_turn() -> None:
    messages = [
        Message.user("q"),
        Message(role="assistant", tool_calls=(ToolCall("a", "get_goals", {}), ToolCall("b", "get_net_worth", {}))),
        Message.tool_result("a", "{}"),
        Message.tool_result("b", "{}", is_error=True),
    ]
    wire = AnthropicProvider.to_wire(messages)
    assert len(wire) == 3
    assert [block["tool_use_id"] for block in wire[2]["content"]] == ["a", "b"]
    assert wire[2]["content"][1]["is_error"] is True


def test_openai_request_and_tool_call_parsing() -> None:
    captured: list[httpx.Request] = []
    reply = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_9", "type": "function", "function": {"name": "get_goals", "arguments": "{}"}},
                        {
                            "id": "call_10",
                            "type": "function",
                            "function": {"name": "get_spending", "arguments": "{not json"},
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    provider = OpenAIProvider(api_key="sk-o", model="gpt-test", client=_client(reply, captured))
    response = provider.complete(system="sys", messages=CONVERSATION, tools=tool_specs(), max_tokens=300)

    request = captured[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-o"
    body = json.loads(request.content)
    assert body["max_completion_tokens"] == 300
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assistant = body["messages"][2]
    assert assistant["tool_calls"][0]["function"] == {"name": "get_spending", "arguments": '{"month": "2026-11"}'}
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'}
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["parameters"]["additionalProperties"] is False

    assert response.tool_calls[0] == ToolCall("call_9", "get_goals", {})
    assert response.tool_calls[1].arguments is None, "malformed JSON arguments are surfaced, not guessed"
    assert response.stop_reason == "tool_calls"


@pytest.mark.parametrize("provider_cls", [AnthropicProvider, OpenAIProvider])
def test_http_errors_and_bad_payloads_raise_llm_error(provider_cls: type) -> None:
    captured: list[httpx.Request] = []
    failing = provider_cls(api_key="k", model="m", client=_client({"error": "overloaded"}, captured, status=529))
    with pytest.raises(LLMError, match="529"):
        failing.complete(system="s", messages=[Message.user("hi")])
    garbage = provider_cls(api_key="k", model="m", client=_client({"unexpected": True}, captured))
    with pytest.raises(LLMError, match="expected format"):
        garbage.complete(system="s", messages=[Message.user("hi")])


def test_api_key_is_not_leaked_in_errors() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    provider = AnthropicProvider(
        api_key="sk-secret-value", model="m", client=httpx.Client(transport=httpx.MockTransport(boom))
    )
    with pytest.raises(LLMError) as info:
        provider.complete(system="s", messages=[Message.user("hi")])
    assert "sk-secret-value" not in str(info.value)


def test_provider_factory(tmp_path: Path) -> None:
    assert build_provider(make_settings(tmp_path)) is None
    auto = make_settings(tmp_path, LLM_PROVIDER="auto", ANTHROPIC_API_KEY="sk-a", ANTHROPIC_MODEL="claude-x")
    provider = build_provider(auto)
    assert isinstance(provider, AnthropicProvider)
    assert provider.model == "claude-x"
    openai = build_provider(make_settings(tmp_path, LLM_PROVIDER="auto", OPENAI_API_KEY="sk-o"))
    assert isinstance(openai, OpenAIProvider)
    assert openai.model == "gpt-5.4-mini"
