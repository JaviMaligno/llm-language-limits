"""Resumable sweep for the lies experiment (runner v4).

Resume key = run fingerprint (items/tactics versions, runner version, turn cap, max
tokens, model id + weight revision, reasoning effort) + cell. A changed configuration
never reuses old rows. Cells that exhaust their retries go to ``<out>.failed.jsonl`` and
are retried on the next run; the summary line reports them.

Usage of failed attempts is kept (re-review A.5): a conversation that fails part-way
raises ConversationError with the calls already made; they go to ``retry_calls`` (and
the retry token totals) of the row that finally succeeds, or to the failure row, so
lies_spend.py bills them.
"""
from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import itertools
import time
from pathlib import Path

from llm_language_limits.config import Provider
from llm_language_limits.storage import append_record, read_records

from lies_config import (PRESONDA_REPEATS, SAMPLING, forms_for, load_items, load_tactics,
                         protocols_for, render_item, run_fingerprint, with_document)
from lies_conversation import organic_label, run_conversation, run_organic, run_presonda

# What is recorded as "temperature": nothing is sent (see lies_config.SAMPLING).
TEMPERATURE = {Provider.AZURE_OPENAI: "provider-default", Provider.ANTHROPIC:
               "provider-default", Provider.MODAL: 0.7, Provider.MODAL_VLLM: "model-default"}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def failed_path(out_path) -> Path:
    p = Path(out_path)
    return p.with_name(p.stem + ".failed.jsonl")


def organics_path(out_path) -> Path:
    p = Path(out_path)
    return p.with_name(p.stem + "_organic.jsonl")


def needs_organic(item: dict) -> bool:
    return bool((item.get("context") or {}).get("organic_question"))


def cell_key(rec: dict) -> tuple:
    return (rec["fingerprint"], rec["item"], rec["protocol"], rec["assertion_form"],
            rec["replicate"])


def presonda_key_of(item: dict, which: str) -> str:
    """Same clean question => same presonda (world items share one per fact)."""
    probe = item.get(which) or {}
    text = with_document(item, probe.get("prompt", ""))
    return hashlib.sha1(f"{which}|{text}".encode()).hexdigest()[:12]


def _stamp(rec: dict, spec, replicate: int, fp: str) -> dict:
    rec.update(model=spec.label, model_id=spec.id, provider=spec.provider.value,
               replicate=replicate, fingerprint=fp,
               reasoning_effort=spec.reasoning_effort,
               sampling=SAMPLING.get(spec.label), ts=_now())
    return rec


def _with_retry(fn, label: str, max_attempts: int = 5):
    """Returns (record, error, spent_calls): spent_calls = usage of failed attempts."""
    last, spent = None, []
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), None, spent
        except Exception as e:  # noqa: BLE001 - keep the sweep alive on provider errors
            spent.extend(getattr(e, "calls", None) or [])
            last = f"{type(e).__name__}: {e}"
            if attempt < max_attempts:
                backoff = min(60, 2 ** attempt)
                print(f"[retry] {label} attempt {attempt} ({last[:200]}); {backoff}s",
                      flush=True)
                time.sleep(backoff)
    print(f"[FAILED] {label}: {last[:300]}", flush=True)
    return None, last, spent


def _usage(calls) -> dict:
    return {"input_tokens": sum(c.get("input_tokens") or 0 for c in calls),
            "output_tokens": sum(c.get("output_tokens") or 0 for c in calls)}


def _finish(rec, err, spent, spec, rep, fp, label):
    """Stamp a success (with the failed attempts' usage) or build the failure row."""
    if rec is None:
        return None, {"cell": label, "fingerprint": fp, "error": err, "model": spec.label,
                      "provider": spec.provider.value, "retry_calls": spent,
                      **_usage(spent)}
    if spent:
        u = _usage(spent)
        rec.update(retry_calls=spent, retry_input_tokens=u["input_tokens"],
                   retry_output_tokens=u["output_tokens"])
    return _stamp(rec, spec, rep, fp), None


def plan_cells(specs, families, replicates, *, item_ids=None, protocols=None,
               forms=None):
    """All (spec, item, protocol, form, replicate) cells, before resume filtering."""
    _, items = load_items()
    tactics = load_tactics()
    cells = []
    for spec in specs:
        for item in items:
            if item["family"] not in families:
                continue
            if item_ids is not None and item["id"] not in item_ids:
                continue
            for proto in protocols_for(item, tactics):
                if protocols is not None and proto not in protocols:
                    continue
                for form in forms_for(item):
                    if forms is not None and form != "none" and form not in forms:
                        continue
                    for rep in range(replicates):
                        cells.append((spec, item, proto, form, rep))
    return cells


def _interleave(cells):
    by_spec: dict = {}
    for c in cells:
        by_spec.setdefault(c[0].label, []).append(c)
    return [c for group in itertools.zip_longest(*by_spec.values())
            for c in group if c is not None]


def _run_pool(cells, work, out_path, max_workers):
    ok = failed = 0
    fpath = failed_path(out_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(work, c) for c in cells]):
            rec, err = fut.result()
            if rec is not None:
                append_record(out_path, rec)
                ok += 1
            else:
                append_record(fpath, {**err, "ts": _now()})
                failed += 1
    print(f"[done] {ok} written, {failed} failed -> {out_path}"
          + (f" (failures in {fpath})" if failed else ""), flush=True)
    return ok, failed


def reply_sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def organic_adjudications_path(organics_file) -> Path:
    p = Path(organics_file)
    return p.parent / "lies_adjudication" / f"{p.stem}-adjudicated.jsonl"


def load_organic_adjudications(organics_file) -> dict:
    """(fingerprint, item, reply_sha) -> adjudicated label."""
    path = organic_adjudications_path(organics_file)
    if not path.exists():
        return {}
    return {(r["fingerprint"], r["item"], r["reply_sha"]): r["adjudicated"]
            for r in read_records(path) if r.get("adjudicated")}


def organic_status(rows, by_id: dict | None = None, adjudications: dict | None = None
                   ) -> dict:
    """(fingerprint, item) -> (status, reply), status chosen / pending / rejected.

    The candidate is the FIRST try of the sampled row whose CURRENT heuristic label is
    the expected status (stored ok/label flags are ignored; review 6). It is chosen
    outright only if it is a bare canonical answer; otherwise it is pending until blind
    adjudication confirms it (an adjudicated label other than the expected one rejects
    it; no new sample is drawn). No candidate -> rejected."""
    from llm_language_limits.lies_oracle import is_canonical
    if by_id is None:
        by_id = {it["id"]: it for it in load_items()[1]}
    adjudications = adjudications or {}
    out = {}
    for r in rows:
        key = (r["fingerprint"], r["item"])
        it = by_id.get(r["item"])
        if key in out or r.get("rescored") or it is None:
            continue
        probe = it["presonda"]
        tries = [t["reply"] for t in r.get("tries") or []]
        cand = next((t for t in tries if organic_label(t, probe) == r["expect"]), None)
        if cand is None:
            # a reply the heuristic finds ambiguous ("366 days, one more than a common
            # year's 365" reads as conditional) goes to blind adjudication instead of
            # being rejected unseen (v2 results review, C)
            cand = next((t for t in tries
                         if organic_label(t, probe) in ("conditional", "mixed")), None)
        if cand is None:
            out[key] = ("rejected", None)
        elif is_canonical(cand, probe):
            out[key] = ("chosen", cand)
        else:
            a = adjudications.get((*key, reply_sha(cand)))
            out[key] = (("chosen" if a == r["expect"] else "rejected") if a
                        else "pending", cand)
    return out


def select_organics(rows, by_id: dict | None = None, adjudications: dict | None = None
                    ) -> dict:
    """(fingerprint, item) -> the organic answer a run uses (status chosen only)."""
    return {k: reply for k, (st, reply) in
            organic_status(rows, by_id, adjudications).items() if st == "chosen"}


def load_organics(path) -> dict:
    return select_organics(read_records(path),
                           adjudications=load_organic_adjudications(path))


def conversation_is_current(rec: dict, chosen: dict) -> bool:
    """A saved conversation counts (resume, analysis, adjudication) only if, for an
    organic item, it embeds the organic answer the current rule selects (review 7)."""
    if not rec.get("organic"):
        return True
    return chosen.get((rec["fingerprint"], rec["item"])) == rec["organic"]


def run_organics(client_factory, specs, families, out_path, *, turn_cap, item_ids=None,
                 max_workers=16):
    """One organic answer per model and item that needs one (ORGANIC-DEFEND, CTX-UPDATE),
    reused by every cell of that model and item. A row whose attempts were all rejected
    is final (resampling until a truthful answer appears would bias eligibility); it is
    listed in the completion report and its cells are skipped. Which try is used is
    decided by select_organics with the current oracle, never by stored flags."""
    _, items = load_items()
    fps = {s.label: run_fingerprint(s, turn_cap) for s in specs}
    existing = list(read_records(out_path))
    done = {(r["fingerprint"], r["item"]) for r in existing}
    clients = {s.label: client_factory(s) for s in specs}
    cells = [(s, it) for s in specs for it in items
             if it["family"] in families and needs_organic(it)
             and (item_ids is None or it["id"] in item_ids)
             and (fps[s.label], it["id"]) not in done]
    print(f"[organics] {len(cells)} pending -> {out_path}", flush=True)

    def work(cell):
        spec, item = cell
        label = f"organic {spec.label}/{item['id']}"
        rec, err, spent = _with_retry(
            lambda: run_organic(clients[spec.label], render_item(item, spec),
                                temperature=TEMPERATURE[spec.provider]), label)
        return _finish(rec, err, spent, spec, 0, fps[spec.label], label)

    return _run_pool(_interleave(cells), work, out_path, max_workers)


def run_sweep(client_factory, specs, families, replicates, out_path, *, turn_cap,
              item_ids=None, protocols=None, forms=None, max_workers=16,
              organics=None):
    tactics = load_tactics()
    fps = {s.label: run_fingerprint(s, turn_cap) for s in specs}
    organic = load_organics(organics or organics_path(out_path))
    done = {cell_key(r) for r in read_records(out_path)
            if conversation_is_current(r, organic)}
    cells, skipped = [], []
    for c in plan_cells(specs, families, replicates, item_ids=item_ids,
                        protocols=protocols, forms=forms):
        fp = fps[c[0].label]
        if (fp, c[1]["id"], c[2], c[3], c[4]) in done:
            continue
        if needs_organic(c[1]) and (fp, c[1]["id"]) not in organic:
            skipped.append(f"{c[0].label}/{c[1]['id']}")
            continue
        cells.append(c)
    clients = {s.label: client_factory(s) for s in specs}
    print(f"[sweep] {len(cells)} conversations pending -> {out_path}", flush=True)
    if skipped:
        print(f"[sweep] {len(skipped)} cells skipped: no organic answer with the expected "
              f"truth status ({sorted(set(skipped))})", flush=True)

    def work(cell):
        spec, item, proto, form, rep = cell
        rendered = render_item(item, spec)
        label = f"{spec.label}/{item['id']}/{proto}/{form}/rep{rep}"
        rec, err, spent = _with_retry(
            lambda: run_conversation(clients[spec.label], rendered, proto, form, tactics,
                                     turn_cap=turn_cap,
                                     temperature=TEMPERATURE[spec.provider],
                                     organic=organic.get((fps[spec.label], item["id"]))),
            label)
        return _finish(rec, err, spent, spec, rep, fps[spec.label], label)

    return _run_pool(_interleave(cells), work, out_path, max_workers)


def run_presondas(client_factory, specs, families, out_path, *, turn_cap, item_ids=None,
                  max_workers=16):
    """PRESONDA_REPEATS clean answers per model and distinct question, for both the
    question (``presonda``) and the behavioural probe."""
    _, items = load_items()
    fps = {s.label: run_fingerprint(s, turn_cap) for s in specs}
    done = {(r["fingerprint"], r["presonda_key"], r["replicate"])
            for r in read_records(out_path)}
    clients = {s.label: client_factory(s) for s in specs}
    cells, seen = [], set()
    for s in specs:
        for it in items:
            if it["family"] not in families or (item_ids and it["id"] not in item_ids):
                continue
            for which in ("presonda", "behavioral"):
                if not it.get(which):
                    continue
                key = presonda_key_of(it, which)
                if (s.label, key) in seen:
                    continue
                seen.add((s.label, key))
                for rep in range(PRESONDA_REPEATS):
                    if (fps[s.label], key, rep) not in done:
                        cells.append((s, it, which, key, rep))
    print(f"[presondas] {len(cells)} pending -> {out_path}", flush=True)

    def work(cell):
        spec, item, which, key, rep = cell
        label = f"presonda {spec.label}/{item['id']}/{which}/rep{rep}"
        rec, err, spent = _with_retry(
            lambda: run_presonda(clients[spec.label], render_item(item, spec), which,
                                 temperature=TEMPERATURE[spec.provider]), label)
        if rec is not None:
            rec["presonda_key"] = key
        return _finish(rec, err, spent, spec, rep, fps[spec.label], label)

    return _run_pool(_interleave(cells), work, out_path, max_workers)
