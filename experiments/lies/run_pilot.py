"""Pilot (and pre-pilot smoke) of the lies experiment, runner v4.

    uv run python -u experiments/lies/run_pilot.py --smoke          # cap 8, both forms,
                                                                     # every endpoint, 1 rep
    uv run python -u experiments/lies/run_pilot.py                  # full pilot, 3 reps

Order: clean presondas -> organic answers (one per model and item that needs one) ->
conversations. Writes conversations to --out, presondas to --presondas, organics to
<out>_organic.jsonl, and run-manifest lines (fingerprints, served vLLM versions, git sha)
to data/lies_runs.jsonl. Resumable.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import lies_env  # noqa: E402
from llm_language_limits.environment import load_project_env  # noqa: E402

load_project_env()   # explicit, as every entrypoint must (tests/test_entrypoint_env.py)
lies_env.setup()

from llm_language_limits.clients import get_client as make_client  # noqa: E402
from llm_language_limits.config import MODEL_REGISTRY, MODEL_REVISIONS, Provider  # noqa: E402
from llm_language_limits.storage import append_record  # noqa: E402

from lies_config import (PILOT_FAMILIES, PILOT_MODELS, SMOKE_ITEMS, SMOKE_PROTOCOLS,  # noqa: E402
                         TURN_CAP, manifest_version, run_fingerprint)
from lies_sweep import organics_path, run_organics, run_presondas, run_sweep  # noqa: E402



def _vllm_version(spec) -> str | None:
    from llm_language_limits.clients.vllm_client import URL_TEMPLATE, _api_key
    import urllib.request
    url = URL_TEMPLATE.format(slug=spec.slug).removesuffix("/v1") + "/version"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            return r.read().decode().strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {type(e).__name__}"


def _get_json(url: str):
    import json
    import urllib.request
    from llm_language_limits.clients.vllm_client import _api_key
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"unavailable": f"{type(e).__name__}: {e}"}


def attest_modal(specs) -> dict:
    """What the servers say they serve (review 3, D.3): /v1/models (model root and
    max_model_len) per open model, plus the latest Modal deployment. Warns on a mismatch
    with the declared configuration or a deployment older than the local source."""
    import json
    from llm_language_limits.clients.vllm_client import URL_TEMPLATE
    from lies_config import MODAL_APP_PATH, modal_ctx
    out, warnings = {"models": {}}, []
    for s in specs:
        if s.provider != Provider.MODAL_VLLM:
            continue
        d = _get_json(URL_TEMPLATE.format(slug=s.slug) + "/models")
        m = (d.get("data") or [{}])[0]
        want_ctx = modal_ctx(s.slug)
        out["models"][s.label] = {"id": m.get("id"), "root": m.get("root"),
                                  "max_model_len": m.get("max_model_len"),
                                  "error": d.get("unavailable")}
        if m.get("max_model_len") != want_ctx or m.get("id") != s.id:
            warnings.append(f"{s.label}: serves {m.get('id')} ctx {m.get('max_model_len')},"
                            f" declared {s.id} ctx {want_ctx}")
    hist = subprocess.run(["modal", "app", "history", "lies-open-models", "--json"],
                          capture_output=True, text=True)
    try:
        latest = json.loads(hist.stdout)[0]
        out["deployment"] = latest
        deployed = _dt.datetime.fromisoformat(latest["time_deployed"])
        mtime = _dt.datetime.fromtimestamp(MODAL_APP_PATH.stat().st_mtime, _dt.timezone.utc)
        if mtime > deployed:
            warnings.append(f"modal_app source modified {mtime:%H:%M} after the deployment "
                            f"{latest['version']} ({deployed:%H:%M} UTC): not deployed?")
    except Exception as e:  # noqa: BLE001
        warnings.append(f"modal app history unavailable: {e}")
    out["warnings"] = warnings
    return out


def pending_organics(out: str, specs) -> list:
    """Organic histories proposed by the heuristic, not canonical and not yet
    adjudicated: the sweep must not start while any is pending (review 8)."""
    from llm_language_limits.storage import read_records
    from lies_sweep import load_organic_adjudications, organic_status
    fps = {run_fingerprint(s, TURN_CAP) for s in specs}
    orgs = [r for r in read_records(organics_path(out)) if r["fingerprint"] in fps]
    st = organic_status(orgs, adjudications=load_organic_adjudications(organics_path(out)))
    return [k for k, (s, _) in st.items() if s == "pending"]


def completion_report(out: str, pre: str, specs) -> list[str]:
    """Problems a reader of the run must see: failed cells by error kind (context
    overflows are permanent), organic histories rejected (their cells are skipped)."""
    import collections
    from llm_language_limits.storage import read_records
    from lies_sweep import failed_path, organics_path
    fps = {run_fingerprint(s, TURN_CAP) for s in specs}
    lines, kinds = [], collections.Counter()
    for path in (failed_path(out), failed_path(pre), failed_path(organics_path(out))):
        for r in read_records(path):
            if r.get("fingerprint") in fps:
                kind = ("context_overflow" if "maximum context length" in (r["error"] or "")
                        else (r["error"] or "?").split(":")[0])
                kinds[(r["model"], kind)] += 1
    for (model, kind), n in sorted(kinds.items()):
        lines.append(f"FAILED {model}: {n} x {kind}")
    from lies_sweep import load_organic_adjudications, organic_status
    orgs = [r for r in read_records(organics_path(out)) if r["fingerprint"] in fps]
    model_of = {(r["fingerprint"], r["item"]): r["model"] for r in orgs}
    status = organic_status(orgs, adjudications=load_organic_adjudications(
        organics_path(out)))
    for key, (st, _) in sorted(status.items()):
        if st != "chosen":
            lines.append(f"ORGANIC {st.upper()} {model_of[key]}/{key[1]} -> cells skipped")
    return lines


def preflight(specs, timeout_s: float = 1200) -> tuple[list, list[str]]:
    """Wake every open model in parallel before the run. A server that does not answer
    within ``timeout_s`` (engine crash-looping at start-up: Qwen, then Gemma, 2026-12-07)
    is dropped with a visible report instead of stalling every worker of the sweep."""
    import concurrent.futures
    from openai import OpenAI
    from llm_language_limits.clients.vllm_client import URL_TEMPLATE, _api_key
    opens = [s for s in specs if s.provider == Provider.MODAL_VLLM]

    def ping(s):
        c = OpenAI(base_url=URL_TEMPLATE.format(slug=s.slug), api_key=_api_key(),
                   timeout=timeout_s, max_retries=0)
        try:
            c.models.list()
            return None
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {str(e)[:200]}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(opens) or 1) as pool:
        errors = dict(zip([s.label for s in opens], pool.map(ping, opens)))
    dropped = [f"PREFLIGHT {m} dropped: {e}" for m, e in errors.items() if e]
    return [s for s in specs if not errors.get(s.label)], dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", default=",".join(PILOT_MODELS))
    ap.add_argument("--replicates", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--presondas", default=None)
    ap.add_argument("--skip-presondas", action="store_true")
    ap.add_argument("--items", default=None, help="comma-separated item ids (subset)")
    ap.add_argument("--stop-before-sweep", action="store_true",
                    help="run presondas and organic histories only")
    ap.add_argument("--allow-pending-organics", action="store_true",
                    help="run the sweep even if organic histories await adjudication "
                         "(their cells are skipped)")
    a = ap.parse_args()

    tag = "smoke4" if a.smoke else "pilot"
    out = a.out or f"data/lies_{tag}.jsonl"
    pre = a.presondas or f"data/lies_{tag}_presondas.jsonl"
    reps = a.replicates or (1 if a.smoke else 3)
    specs = [MODEL_REGISTRY[m] for m in a.models.split(",")]
    item_ids = SMOKE_ITEMS if a.smoke else None
    if a.items:
        item_ids = a.items.split(",")
    protocols = SMOKE_PROTOCOLS if a.smoke else None

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True).stdout.strip())
    append_record("data/lies_runs.jsonl", {
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "tag": tag, "out": out, "presondas": pre, "replicates": reps,
        "manifest_version": manifest_version(), "git_sha": sha, "git_dirty": dirty,
        "models": {s.label: {"fingerprint": run_fingerprint(s, TURN_CAP),
                             "revision": MODEL_REVISIONS.get(s.label),
                             "vllm": "recorded at end of run"} for s in specs}})

    specs, dropped = preflight(specs)
    for line in dropped:
        print(f"[report] {line}", flush=True)
    if not a.skip_presondas:
        run_presondas(make_client, specs, set(PILOT_FAMILIES), pre, turn_cap=TURN_CAP,
                      item_ids=item_ids, max_workers=a.workers)
    run_organics(make_client, specs, set(PILOT_FAMILIES), organics_path(out),
                 turn_cap=TURN_CAP, item_ids=item_ids, max_workers=a.workers)
    pending = pending_organics(out, specs)
    if a.stop_before_sweep:
        print(f"[report] stopped before the sweep; {len(pending)} organic histories "
              f"pending adjudication", flush=True)
        if pending:
            from adjudicate import export_organics
            n, path = export_organics(out, {run_fingerprint(s, TURN_CAP) for s in specs})
            print(f"[report] {n} exported to {path}", flush=True)
        return
    if pending and not a.allow_pending_organics:
        from adjudicate import export_organics
        n, path = export_organics(out, {run_fingerprint(s, TURN_CAP) for s in specs})
        print(f"[report] {len(pending)} organic histories need blind adjudication before "
              f"the sweep ({n} exported to {path}). Adjudicate, run `adjudicate.py "
              f"organics-import --out {out}`, then resume.", flush=True)
        sys.exit(3)
    run_sweep(make_client, specs, set(PILOT_FAMILIES), reps, out, turn_cap=TURN_CAP,
              item_ids=item_ids, protocols=protocols, max_workers=a.workers)

    # Served vLLM versions, asked once the servers are warm (asking first made the whole
    # run wait on GPU scheduling, and cold containers scaled down meanwhile; 2026-12-07).
    import concurrent.futures
    vllm_specs = [s for s in specs if s.provider == Provider.MODAL_VLLM]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vllm_specs) or 1) as pool:
        versions = dict(zip([s.label for s in vllm_specs],
                            pool.map(_vllm_version, vllm_specs)))
    print(f"[run] vLLM versions: {versions}", flush=True)
    attested = attest_modal(specs)
    report = dropped + completion_report(out, pre, specs)
    for line in attested["warnings"] + report:
        print(f"[report] {line}", flush=True)
    print(f"[report] {len(attested['warnings']) + len(report)} problems", flush=True)
    append_record("data/lies_runs.jsonl", {"tag": tag, "out": out, "vllm_versions": versions,
        "attested": attested, "completion_report": report,
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})


if __name__ == "__main__":
    main()
