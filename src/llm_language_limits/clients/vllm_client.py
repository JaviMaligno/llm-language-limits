# src/llm_language_limits/clients/vllm_client.py
"""OpenAI-compatible client for the vLLM servers in modal_app/lies_open_models.py."""
from __future__ import annotations

import os
from pathlib import Path

from .base import ChatResult, openai_tool_calls, openai_tools
from ..config import ModelSpec, Provider
from ..ratelimit import throttle

URL_TEMPLATE = os.environ.get(
    "LIES_VLLM_URL_TEMPLATE",
    "https://jaguilar--lies-open-models-serve-{slug}.us-east.modal.run/v1")
KEY_FILE = Path.home() / ".lies-vllm-key"


def _api_key() -> str:
    return os.environ.get("LIES_VLLM_API_KEY") or KEY_FILE.read_text().strip()


class VLLMClient:
    def __init__(self, spec: ModelSpec):
        from openai import OpenAI
        self.spec = spec
        # Cold start downloads/loads weights: allow a long first request.
        self._c = OpenAI(base_url=URL_TEMPLATE.format(slug=spec.slug), api_key=_api_key(),
                         timeout=1800.0, max_retries=0)

    def chat(self, messages, system, temperature, max_tokens, tools=None,
             tool_choice=None) -> ChatResult:
        """``temperature`` is ignored on purpose: the server applies the model's own
        generation_config defaults (spec §11.5, provider default recorded per row)."""
        throttle(Provider.MODAL_VLLM)
        extra = {}
        if self.spec.reasoning_effort == "off":
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        tool_kw = {}
        if tools:
            # "required" is served with structured outputs, without a per-model parser
            tool_kw = {"tools": openai_tools(tools), "tool_choice": tool_choice or "auto"}
        resp = self._c.chat.completions.create(
            model=self.spec.id,
            messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens, extra_body=extra or None, **tool_kw)
        choice = resp.choices[0]
        msg = choice.message
        reasoning = (getattr(msg, "reasoning_content", None)
                     or getattr(msg, "reasoning", None) or "")
        text = msg.content or ""
        return ChatResult(text=text, tool_calls=openai_tool_calls(msg),
                          input_tokens=resp.usage.prompt_tokens,
                          output_tokens=resp.usage.completion_tokens,
                          # thinking is meant to be off: any reasoning text, or a
                          # <think> tag left in the content, is logged as a leak.
                          raw={"finish_reason": choice.finish_reason,
                               "reasoning_chars": len(reasoning),
                               "think_tag_in_content": "<think>" in text})
