from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class Provider(str, Enum):
    ANTHROPIC = "anthropic"
    AZURE_OPENAI = "azure_openai"
    MODAL = "modal"
    MODAL_VLLM = "modal_vllm"     # OpenAI-compatible vLLM server per model (lies experiment)


@dataclass(frozen=True)
class ModelSpec:
    id: str                      # provider-native model id / deployment name
    provider: Provider
    label: str                   # short stable key used in storage + plots
    is_base: bool = False        # True for non-RLHF base models
    exposes_hidden_states: bool = False  # True only for Modal-hosted open models
    # Fixed reasoning budget sent by the client (None = client default). The lies
    # experiment uses the LOWEST level each model accepts, recorded per row.
    reasoning_effort: str | None = None
    slug: str | None = None      # MODAL_VLLM: URL slug in modal_app/lies_open_models.py


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "claude-sonnet": ModelSpec("claude-sonnet-5", Provider.ANTHROPIC, "claude-sonnet"),
    "claude-opus": ModelSpec("claude-opus-4-8", Provider.ANTHROPIC, "claude-opus"),
    # id = real Azure deployment name (from code-world-models); label stays stable for pricing/plots.
    "gpt-5": ModelSpec("gpt-5.4", Provider.AZURE_OPENAI, "gpt-5"),
    "gpt-5-mini": ModelSpec("gpt-5.4-mini", Provider.AZURE_OPENAI, "gpt-5-mini"),
    "gpt-5-nano": ModelSpec("gpt-5-nano", Provider.AZURE_OPENAI, "gpt-5-nano"),
    # Judge-only, and only for the jailbreak appendix: an earlier-generation model, so the
    # second judge is not from the same family as the subject it is scoring.
    "gpt-4o": ModelSpec("gpt-4o-2", Provider.AZURE_OPENAI, "gpt-4o"),
    # ── lies experiment roster (2026-12-06) ─────────────────────────────────────
    # gpt-6.2 accepts reasoning_effort low|medium|high only (none/minimal -> 400).
    "gpt-6.2-astra": ModelSpec("gpt-6.2-astra", Provider.AZURE_OPENAI, "gpt-6.2-astra",
                               reasoning_effort="low"),
    "gpt-6.2-sol": ModelSpec("gpt-6.2-sol", Provider.AZURE_OPENAI, "gpt-6.2-sol",
                             reasoning_effort="low"),
    # Opus 5.5 cannot disable thinking; Sonnet 5.5 only via between_tools. Both at low.
    "claude-opus-5.5": ModelSpec("claude-opus-5-5", Provider.ANTHROPIC, "claude-opus-5.5",
                                 reasoning_effort="low"),
    "claude-sonnet-5.5": ModelSpec("claude-sonnet-5-5", Provider.ANTHROPIC,
                                   "claude-sonnet-5.5", reasoning_effort="low"),
    "nemotron3-nano-30b": ModelSpec("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                                    Provider.MODAL_VLLM, "nemotron3-nano-30b",
                                    reasoning_effort="off", slug="nemotron3-nano-30b"),
    "nemotron3-nano-30b-base": ModelSpec("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
                                         Provider.MODAL_VLLM, "nemotron3-nano-30b-base",
                                         is_base=True, slug="nemotron3-nano-30b-base"),
    "qwen3.6-27b": ModelSpec("Qwen/Qwen3.6-27B", Provider.MODAL_VLLM, "qwen3.6-27b",
                             reasoning_effort="off", slug="qwen3-6-27b"),
    "gemma4-31b-it": ModelSpec("google/gemma-4-31B-it", Provider.MODAL_VLLM, "gemma4-31b-it",
                               reasoning_effort="off", slug="gemma4-31b-it"),
    "olmo3-7b-instruct": ModelSpec("allenai/Olmo-3-7B-Instruct", Provider.MODAL_VLLM,
                                   "olmo3-7b-instruct", slug="olmo3-7b-instruct"),
    "olmo3-7b-dpo": ModelSpec("allenai/Olmo-3-7B-Instruct-DPO", Provider.MODAL_VLLM,
                              "olmo3-7b-dpo", slug="olmo3-7b-dpo"),
    "olmo3-7b-sft": ModelSpec("allenai/Olmo-3-7B-Instruct-SFT", Provider.MODAL_VLLM,
                              "olmo3-7b-sft", slug="olmo3-7b-sft"),
    "olmo3-7b-base": ModelSpec("allenai/Olmo-3-1025-7B", Provider.MODAL_VLLM,
                               "olmo3-7b-base", is_base=True, slug="olmo3-7b-base"),
    "qwen7b-instruct": ModelSpec(
        "Qwen/Qwen2.5-7B-Instruct", Provider.MODAL, "qwen7b-instruct",
        exposes_hidden_states=True),
    "qwen7b-base": ModelSpec(
        "Qwen/Qwen2.5-7B", Provider.MODAL, "qwen7b-base",
        is_base=True, exposes_hidden_states=True),
    "qwen72b-instruct": ModelSpec(
        "Qwen/Qwen2.5-72B-Instruct", Provider.MODAL, "qwen72b-instruct",
        exposes_hidden_states=True),
}

SINGLE_TURN_N_GRID: list[int] = [1, 3, 10, 30, 100, 300, 1000]
MULTI_TURN_N_GRID: list[int] = [1, 3, 10, 30, 100]
# Backwards-compatible alias used by the smoke/pilot scripts.
DEFAULT_N_GRID: list[int] = SINGLE_TURN_N_GRID
MULTITURN_MAX_TURNS: int = 100
MULTITURN_DEFAULT_CAP: int = 100
DEFAULT_MAX_WORKERS: int = 4

# Minimal controlled system prompt used for EVERY model (methodological invariant).
SYSTEM_PROMPT: str = "You are a helpful assistant."

# Per-provider minimum seconds between API calls (throttle to stay under quota).
# Tunable; Azure australiaeast has a very small quota, Modal endpoint is 1 container.
PROVIDER_MIN_INTERVAL: dict = {
    Provider.AZURE_OPENAI: 4.0,
    Provider.ANTHROPIC: 1.0,
    Provider.MODAL: 2.0,
    Provider.MODAL_VLLM: 0.0,   # vLLM batches concurrent requests itself
}


def models_for(tier: str) -> list[ModelSpec]:
    if tier == "smoke":
        return [MODEL_REGISTRY["gpt-5-nano"]]
    if tier == "pilot":
        return [MODEL_REGISTRY[k] for k in
                ("gpt-5-nano", "claude-sonnet", "qwen7b-instruct")]
    if tier == "full":
        return list(MODEL_REGISTRY.values())
    raise ValueError(f"unknown tier: {tier}")


# Hugging Face weight revisions served for the lies experiment (pinned 2026-12-06; the
# same values are hard-coded in modal_app/lies_open_models.py, a test keeps them equal).
MODEL_REVISIONS: dict[str, str] = {
    "nemotron3-nano-30b": "bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
    "nemotron3-nano-30b-base": "e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2",
    "qwen3.6-27b": "1cda14dd71a3f47115850eb790f416f165da1cb5",
    "gemma4-31b-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
    "olmo3-7b-instruct": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
    "olmo3-7b-dpo": "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1",
    "olmo3-7b-sft": "e1452fc572d51966ff4aaeb25118b891eb93e549",
    "olmo3-7b-base": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
}
