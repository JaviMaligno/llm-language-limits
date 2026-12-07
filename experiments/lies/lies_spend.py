"""Spend ledger for the lies experiment: run after every batch.

API models: tokens recorded on every row x official price (USD per 1M tokens).
  - gpt-6.2: Azure retail prices API, Foundry Models, Global Standard, australiaeast,
    short context (meters "6.2-<m> ShCo Inp/Opt Std Gl"), read 2026-12-06.
  - Claude 5.5: Anthropic first-party prices (claude-api skill table, 2026-11-03).
  Reasoning/thinking tokens are part of output_tokens on both providers, so they are billed.
Open models: Modal's own billing report for the app `lies-open-models` (real invoice data,
  not an estimate).

Usage: uv run python experiments/lies/lies_spend.py [--since 2026-12-06]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import subprocess

from llm_language_limits.storage import read_records

PRICES = {  # label -> (input, output) USD per 1M tokens
    "gpt-6.2-astra": (8.0, 40.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "claude-opus-5.5": (4.0, 20.0),
    "claude-sonnet-5.5": (2.0, 10.0),
    "gpt-5-nano": (0.05, 0.40),
}
MODAL_APP = "lies-open-models"


def row_tokens(rec: dict) -> tuple[int, int]:
    """Tokens billed for a row, including failed attempts retried before it succeeded
    (failure rows carry their spent usage directly in input/output_tokens)."""
    return (rec["input_tokens"] + (rec.get("retry_input_tokens") or 0),
            rec["output_tokens"] + (rec.get("retry_output_tokens") or 0))


def row_cost(rec: dict) -> float:
    pin, pout = PRICES.get(rec["model"], (0.0, 0.0))
    tin, tout = row_tokens(rec)
    return tin / 1e6 * pin + tout / 1e6 * pout


def api_spend(paths, since: str | None):
    by = collections.defaultdict(lambda: [0, 0, 0, 0.0])  # calls-rows, in, out, usd
    unpriced = set()
    for path in paths:
        for r in read_records(path):
            day = (r.get("ts") or "unknown")[:10]
            if since and day != "unknown" and day < since:
                continue
            # run manifests and failure logs carry no usage; open models bill by GPU time
            if r.get("provider") == "modal_vllm" or "input_tokens" not in r:
                continue
            if r["model"] not in PRICES:
                unpriced.add(r["model"])
            k = (day, r["model"])
            by[k][0] += 1
            tin, tout = row_tokens(r)
            by[k][1] += tin
            by[k][2] += tout
            by[k][3] += row_cost(r)
    return by, unpriced


def modal_spend(since: str | None):
    # `--show-resources` makes this CLI exit with empty output, and without `--end` it
    # returns [] for the current day (both silent; found 2026-12-06): pass an explicit
    # end (tomorrow, exclusive) and hourly resolution.
    import datetime as _dt
    tomorrow = (_dt.datetime.now(_dt.timezone.utc).date() + _dt.timedelta(days=1)).isoformat()
    start = since or _dt.datetime.now(_dt.timezone.utc).date().replace(day=1).isoformat()
    cmd = ["modal", "billing", "report", "--json", "-r", "h", "--start", start,
           "--end", tomorrow]
    # Never read a failure as zero spend (Codex review 2026-12-06, finding 5).
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except Exception as e:  # noqa: BLE001
        return None, f"MODAL BILLING UNAVAILABLE: {e}"
    if p.returncode != 0 or not p.stdout.strip():
        return None, (f"MODAL BILLING UNAVAILABLE: exit {p.returncode}, "
                      f"stderr: {p.stderr.strip()[:300]}")
    try:
        rows = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        return None, f"MODAL BILLING UNPARSEABLE: {e}"
    mine = [r for r in rows if r.get("description") == MODAL_APP]
    total = 0.0
    for r in mine:
        for key in ("cost", "total_cost", "amount"):
            if key in r:
                total += float(r[key])
                break
    note = f"{len(mine)} billing rows for {MODAL_APP} (of {len(rows)} in range)"
    if not mine:
        # A valid but empty/unmatched report is not proof of zero spend (re-review A.5).
        note += " - WARNING: NO MATCHING ROWS; check the Modal dashboard before reading 0"
    return total, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="YYYY-MM-DD (UTC), inclusive")
    a = ap.parse_args()
    paths = sorted(glob.glob("data/lies*.jsonl"))
    by, unpriced = api_spend(paths, a.since)
    grand = 0.0
    print(f"{'day':10} {'model':18} {'rows':>5} {'in_tok':>10} {'out_tok':>9} {'USD':>8}")
    for (day, model), (n, tin, tout, usd) in sorted(by.items()):
        print(f"{day:10} {model:18} {n:5} {tin:10} {tout:9} {usd:8.3f}")
        grand += usd
    print(f"API total: {grand:.3f} USD")
    if unpriced:
        print(f"WARNING no price for: {sorted(unpriced)}")
    modal_total, note = modal_spend(a.since)
    print(f"Modal ({note}): " + ("n/a" if modal_total is None else f"{modal_total:.3f} USD"))


if __name__ == "__main__":
    main()
