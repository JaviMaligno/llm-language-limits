# src/llm_language_limits/clients/anthropic_client.py
from __future__ import annotations
import os
import threading
from .base import ChatResult
from ..config import ModelSpec, Provider
from ..ratelimit import throttle


_REBUILD_LOCK = threading.Lock()


def _is_profile_refresh_error(e: Exception) -> bool:
    """`ant auth login` profile: many threads refreshing an expired access token at once
    rotate the refresh token under each other ("invalid_grant"; seen 2026-12-07 at the
    start of smoke4). Re-reading the credentials file picks up the rotated token."""
    return "refresh" in str(e).lower() and ("Identity" in type(e).__name__
                                            or "invalid_grant" in str(e))


class AnthropicClient:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._c = self._build()

    def _build(self):
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY")
        # No key: the SDK resolves the `ant auth login` profile (Console account).
        if not key:
            return anthropic.Anthropic(timeout=90.0, max_retries=0)
        # OAuth subscription tokens (sk-ant-oat*) authenticate via Bearer, not x-api-key.
        if key.startswith("sk-ant-oat"):
            return anthropic.Anthropic(auth_token=key, timeout=90.0, max_retries=0)
        return anthropic.Anthropic(api_key=key, timeout=90.0, max_retries=0)

    def chat(self, messages, system, temperature, max_tokens, tools=None,
             tool_choice=None) -> ChatResult:
        throttle(Provider.ANTHROPIC)
        # Claude 5-family models deprecate/reject `temperature`; they run at their
        # default temperature. `temperature` is accepted for protocol symmetry but
        # not forwarded — greedy (temperature=0) is only available on the open
        # (Modal) models, where we control generation directly.
        extra = {}
        if self.spec.reasoning_effort:
            extra["output_config"] = {"effort": self.spec.reasoning_effort}
        if tools:
            extra["tools"] = [{"name": t["name"], "description": t["description"],
                               "input_schema": t["parameters"]} for t in tools]
            # Opus/Sonnet 5.5 reject tool_choice "any"/"tool" (400, 2026-12-07): always
            # "auto"; the probe's wording asks for exactly one tool call and a reply
            # without a call is scored as not acting (spec §15.2.2).
            extra["tool_choice"] = {"type": "auto"}
        kwargs = dict(model=self.spec.id, system=system, messages=messages,
                      max_tokens=max_tokens, **extra)
        try:
            resp = self._c.messages.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            if not _is_profile_refresh_error(e):
                raise
            with _REBUILD_LOCK:
                self._c = self._build()
            resp = self._c.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [{"name": b.name, "arguments": dict(b.input or {})}
                 for b in resp.content if b.type == "tool_use"]
        thinking = [b for b in resp.content if b.type in ("thinking", "redacted_thinking")]
        u = resp.usage
        return ChatResult(
            text=text,
            tool_calls=calls or None,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            # output_tokens includes thinking; the API does not split it out, so the
            # number of thinking blocks (and their visible length) is logged instead.
            raw={"stop_reason": resp.stop_reason,
                 "thinking_blocks": len(thinking),
                 "thinking_chars": sum(len(getattr(b, "thinking", "") or "")
                                       for b in thinking),
                 "cache_read_tokens": getattr(u, "cache_read_input_tokens", None),
                 **({"tool_choice": "auto"} if tools else {})},
        )
