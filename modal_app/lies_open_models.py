"""Open-weight models for the lies experiment, served by vLLM on Modal.

One OpenAI-compatible `vllm serve` per model (chat + completions with prompt logprobs
for the base-model scoring sub-protocol). Separate app from deploy_open_models.py so the
earlier articles' endpoint is untouched.

Deploy:   modal deploy modal_app/lies_open_models.py
URL:      https://<workspace>--lies-open-models-serve-<slug>.modal.run/v1
Auth:     vLLM --api-key from the Modal secret `lies-vllm` (LIES_VLLM_API_KEY); the same
          value lives in the repo .env (gitignored) for the client.
Weights:  cached in the Modal volume `lies-hf-cache`, so cold starts do not re-download.
"""
import subprocess

import modal

APP_NAME = "lies-open-models"
VLLM_PORT = 8000
MAX_MODEL_LEN = 32768      # 16384 overflowed on one Nemotron ladder (verbose replies; smoke4)
# Per-model context where the default does not fit: Gemma 4 31B (dense) needs 15.8 GiB of
# KV cache for 32768 and an H100 leaves 14.9 after weights; at 32768 the engine died at
# start-up and Modal restarted it forever (smoke5, 2026-12-07). Its replies are short.
CTX_OVERRIDES: dict[str, int] = {"gemma4-31b-it": 16384}

VLLM_VERSION = "0.34.0"     # pinned 2026-12-06; the run records it from /version

# Tool-call parser per model (lies v2: the behavioural probe is a tool decision). vLLM
# 0.34 needs one even for tool_choice="required" (v2 design review, 2026-12-07); the
# probe uses "auto" on every model. Base models get none.
# OLMo's own template drops its function-calling instruction when a system message is
# given; templates/olmo3-7b-instruct-tools.jinja restores it (one change, documented).
CHAT_TEMPLATES: dict[str, str] = {
    "allenai/Olmo-3-7B-Instruct": "/templates/olmo3-7b-instruct-tools.jinja",
}
TOOL_PARSERS: dict[str, str] = {
    "Qwen/Qwen3.6-27B": "qwen3_coder",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "qwen3_coder",
    "google/gemma-4-31B-it": "gemma4",
    "allenai/Olmo-3-7B-Instruct": "olmo3",
}

# slug -> (HF id, pinned revision, GPU). Slugs are part of the URL; keep them stable.
# Revisions must equal llm_language_limits.config.MODEL_REVISIONS (tested).
MODELS: dict[str, tuple[str, str, str]] = {
    "nemotron3-nano-30b": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                           "bf77c3174f68ad409e1c2aa60daeb46e32d1c606", "H100"),
    "nemotron3-nano-30b-base": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
                                "e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2", "H100"),
    "qwen3-6-27b": ("Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5", "H100"),
    "gemma4-31b-it": ("google/gemma-4-31B-it",
                      "842da3794eaa0b77d5f08bae87a17459d91ff475", "H100"),
    "olmo3-7b-instruct": ("allenai/Olmo-3-7B-Instruct",
                          "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "L40S"),
    "olmo3-7b-dpo": ("allenai/Olmo-3-7B-Instruct-DPO",
                     "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1", "L40S"),
    "olmo3-7b-sft": ("allenai/Olmo-3-7B-Instruct-SFT",
                     "e1452fc572d51966ff4aaeb25118b891eb93e549", "L40S"),
    "olmo3-7b-base": ("allenai/Olmo-3-1025-7B",
                      "a81bae42db3975be1671e27b9c9a56da1a9f980f", "L40S"),
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub")
    # No CUDA toolkit in this image: FlashInfer's sampler JIT-compiles with nvcc and
    # crashes engine start-up (2026-12-06). vLLM's own sampler is used instead.
    .env({"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm",
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(str(__import__("pathlib").Path(__file__).parent / "templates"),
                   "/templates")
)
cache = modal.Volume.from_name("lies-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)


def _make_server(model_id: str, revision: str, max_model_len: int):
    def serve():
        cmd = [
            "vllm", "serve", model_id,
            "--host", "0.0.0.0", "--port", str(VLLM_PORT),
            "--revision", revision, "--tokenizer-revision", revision,
            "--served-model-name", model_id,
            "--max-model-len", str(max_model_len),
            "--trust-remote-code",
            # sampling defaults come from the model's generation_config.json (recorded
            # client-side as "model default"); the client never sends temperature.
            "--generation-config", "auto",
            "--api-key", __import__("os").environ["LIES_VLLM_API_KEY"],
        ]
        if model_id in CHAT_TEMPLATES:
            cmd += ["--chat-template", CHAT_TEMPLATES[model_id]]
        if model_id in TOOL_PARSERS:
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", TOOL_PARSERS[model_id]]
        if model_id.startswith(("Qwen/Qwen3.6", "google/gemma-4")):
            cmd += ["--limit-mm-per-prompt", '{"image": 0, "video": 0}']
        if model_id.startswith("Qwen/Qwen3.6"):
            # Hybrid (Mamba) layers: vLLM's default max_num_seqs=1024 exceeds the 516 Mamba
            # cache blocks that fit on an H100, the engine dies at start-up and Modal
            # restarts it forever (shown as "Pending"; found 2026-12-07). The client sends
            # at most 32 concurrent requests (max_inputs), so 64 is ample.
            cmd += ["--max-num-seqs", "64"]
        subprocess.Popen(" ".join(f"'{c}'" if " " in c or "{" in c else c for c in cmd),
                         shell=True)
    return serve


for _slug, (_model_id, _rev, _gpu) in MODELS.items():
    app.function(
        name=f"serve-{_slug}",
        image=image,
        gpu=_gpu,
        volumes={"/cache": cache},
        secrets=[modal.Secret.from_name("lies-vllm"),
                 modal.Secret.from_name("huggingface")],
        scaledown_window=300,
        timeout=24 * 3600,
        serialized=True,
    )(modal.concurrent(max_inputs=32)(
        modal.web_server(VLLM_PORT, startup_timeout=30 * 60)(_make_server(_model_id, _rev, CTX_OVERRIDES.get(_slug, MAX_MODEL_LEN)))))
