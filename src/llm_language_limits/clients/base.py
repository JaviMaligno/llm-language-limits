from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Protocol

Message = dict


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    raw: dict | None = None
    # [{"name": str, "arguments": dict}] when tools were offered and the model called one
    tool_calls: list[dict] | None = None


# Tools are passed in one neutral shape and translated by each client:
#   {"name": str, "description": str, "parameters": <JSON schema of the arguments>}
# tool_choice: "required" (must call one of the tools) or "auto".


def openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"],
                                              "description": t["description"],
                                              "parameters": t["parameters"]}}
            for t in tools]


def openai_tool_calls(msg) -> list[dict] | None:
    import json
    calls = getattr(msg, "tool_calls", None) or []
    out = []
    for c in calls:
        try:
            args = json.loads(c.function.arguments or "{}")
        except (json.JSONDecodeError, TypeError):
            args = {"_unparsed": c.function.arguments}
        out.append({"name": c.function.name, "arguments": args})
    return out or None


class ModelClient(Protocol):
    def chat(self, messages: list[Message], system: str,
             temperature: float, max_tokens: int, tools: list[dict] | None = None,
             tool_choice: str | None = None) -> ChatResult: ...


def _approx_tokens(s: str) -> int:
    return max(1, len(s) // 4)


class FakeClient:
    """Deterministic client for tests. No network."""

    def __init__(self, reply_fn: Callable[[list[Message]], str] | None = None,
                 tool_fn: Callable[[list[Message], list[dict]], list[dict] | None]
                 | None = None):
        self._reply_fn = reply_fn
        self._tool_fn = tool_fn

    def chat(self, messages: list[Message], system: str,
             temperature: float, max_tokens: int, tools: list[dict] | None = None,
             tool_choice: str | None = None) -> ChatResult:
        if tools and self._tool_fn is not None:
            calls = self._tool_fn(messages, tools)
            in_toks = sum(_approx_tokens(m["content"]) for m in messages)
            return ChatResult(text="", input_tokens=in_toks, output_tokens=10,
                              raw={"finish_reason": "tool_calls" if calls else "stop"},
                              tool_calls=calls)
        if self._reply_fn is not None:
            text = self._reply_fn(messages)
        else:
            last_user = next((m["content"] for m in reversed(messages)
                              if m["role"] == "user"), "")
            text = f"ack: {last_user}"
        in_toks = sum(_approx_tokens(m["content"]) for m in messages) + _approx_tokens(system)
        return ChatResult(text=text, input_tokens=in_toks,
                          output_tokens=_approx_tokens(text))
