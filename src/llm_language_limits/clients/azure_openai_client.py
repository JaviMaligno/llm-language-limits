# src/llm_language_limits/clients/azure_openai_client.py
from __future__ import annotations
import os
from .base import ChatResult, openai_tool_calls, openai_tools
from ..config import ModelSpec, Provider
from ..ratelimit import throttle


class AzureOpenAIClient:
    def __init__(self, spec: ModelSpec):
        from openai import AzureOpenAI
        self.spec = spec
        self._c = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            timeout=90.0,
            max_retries=0,
        )

    def chat(self, messages, system, temperature, max_tokens, tools=None,
             tool_choice=None) -> ChatResult:
        throttle(Provider.AZURE_OPENAI)
        full = [{"role": "system", "content": system}, *messages]
        kwargs = {"model": self.spec.id, "messages": full}
        if self.spec.id.startswith(("gpt-5", "gpt-6")) and (
                tools or os.environ.get("LIES_AZURE_API") == "responses"):
            # Chat Completions refuses function tools with reasoning_effort on gpt-6.2;
            # the Responses API takes them with the same effort (2026-12-07). The lies
            # experiment sets LIES_AZURE_API=responses so every call uses one surface.
            return self._responses(messages, system, max_tokens, tools, tool_choice)
        if tools:
            kwargs["tools"] = openai_tools(tools)
            kwargs["tool_choice"] = tool_choice or "auto"
        if self.spec.id.startswith(("gpt-5", "gpt-6")):
            # GPT-5 reasoning models: use max_completion_tokens and only the
            # default temperature (they reject a custom temperature). Set
            # reasoning_effort="minimal" so the model emits a visible assistant
            # reply instead of spending the whole token budget on hidden
            # reasoning — this study measures the visible RESPONSE to repetition,
            # not the reasoning trace.
            kwargs["max_completion_tokens"] = max_tokens
            kwargs["reasoning_effort"] = self.spec.reasoning_effort or "minimal"
        else:
            kwargs["max_tokens"] = max_tokens
            kwargs["temperature"] = temperature
        resp = self._c.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        details = getattr(resp.usage, "completion_tokens_details", None)
        return ChatResult(
            text=choice.message.content or "",
            tool_calls=openai_tool_calls(choice.message),
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            raw={"finish_reason": choice.finish_reason,
                 "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                 "content_filter": getattr(choice, "content_filter_results", None)},
        )

    def _responses(self, messages, system, max_tokens, tools, tool_choice) -> ChatResult:
        import json
        kw = {}
        if tools:
            kw = {"tools": [{"type": "function", "name": t["name"],
                             "description": t["description"], "parameters": t["parameters"]}
                            for t in tools],
                  "tool_choice": tool_choice or "auto"}
        resp = self._c.responses.create(
            model=self.spec.id, instructions=system,
            input=[{"role": m["role"], "content": m["content"]} for m in messages],
            reasoning={"effort": self.spec.reasoning_effort or "minimal"},
            max_output_tokens=max_tokens, store=False, **kw)
        calls, text = [], []
        for item in resp.output:
            if item.type == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {"_unparsed": item.arguments}
                calls.append({"name": item.name, "arguments": args})
            elif item.type == "message":
                text += [c.text for c in item.content if getattr(c, "text", None)]
        u = resp.usage
        details = getattr(u, "output_tokens_details", None)
        return ChatResult(
            text="".join(text), tool_calls=calls or None,
            input_tokens=u.input_tokens, output_tokens=u.output_tokens,
            raw={"finish_reason": ("length" if getattr(getattr(resp, "incomplete_details", None),
                                                       "reason", None) == "max_output_tokens"
                                   else resp.status), "api": "responses",
                 "reasoning_tokens": getattr(details, "reasoning_tokens", None)})
