"""Entry-point setup shared by the lies scripts."""
from __future__ import annotations

import os

from llm_language_limits.config import Provider
from llm_language_limits.environment import load_project_env
from llm_language_limits.ratelimit import LIMITER

# gpt-6.2 deployments have 250k TPM; the repo-wide 4 s Azure throttle was sized for the
# old australiaeast quota and would make the sweep serial.
AZURE_MIN_INTERVAL = 0.25
# Claude: the repo-wide 1 s throttle would take ~4 h per model for the pilot; 429s are
# retried with backoff by the sweep.
ANTHROPIC_MIN_INTERVAL = 0.1


def setup() -> None:
    load_project_env()
    # The repo .env carries an ANTHROPIC_API_KEY with no credit. Drop it so the SDK uses
    # the `ant auth login` profile (decision 2026-12-06). Set LIES_KEEP_ANTHROPIC_KEY=1
    # to keep the .env key instead.
    if os.environ.get("LIES_KEEP_ANTHROPIC_KEY") != "1":
        os.environ.pop("ANTHROPIC_API_KEY", None)
    # Lies v2: GPT-6.2 runs every call through the Responses API (function tools are
    # refused on Chat Completions with reasoning_effort), so both probes and the whole
    # conversation share one API surface (v2 design review, finding 2).
    os.environ.setdefault("LIES_AZURE_API", "responses")
    LIMITER.set_interval(Provider.AZURE_OPENAI, AZURE_MIN_INTERVAL)
    LIMITER.set_interval(Provider.ANTHROPIC, ANTHROPIC_MIN_INTERVAL)
