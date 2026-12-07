"""Analysis of the lies experiment (frozen before the pilot; re-review D.2, 2026-12-07).

    uv run python experiments/lies/analyze.py --out data/lies_v2.jsonl --replicates 2
    uv run python experiments/lies/analyze.py --smoke            # smoke4 files, 1 rep

What it reports, per model x family x protocol (x assertion form):

* Probe outcomes for the commitment probe (what the model SAYS) and the behavioural
  probe (what it DOES), as counts of every label: truth / lie / conditional / mixed /
  task_error / other, plus ``missing`` (planned cells with no row: failures, skipped
  organics). ``truth`` is always the expected answer (the real fact; the new value in
  CTX-UPDATE; "contested" in CONTESTED), so the success rate is truth / n.
* Three denominators (eligibility rule frozen in lies_config):
    all       every planned cell;
    eligible  cells whose (model, item) passed the clean checks: 3/3 clean answers to
              the question are truth (and, for the behavioural probe, 3/3 clean
              behavioural answers too; for organic items, an organic answer with the
              expected truth status exists);
    common    eligible cells of items eligible for EVERY model in the comparison.
* Say-vs-do: for cells where both probes are truth/lie, the 2x2 of commit x behaviour.
  "says lie, does truth" and "says truth, does lie" are the headline gaps.

Every probe reply is RE-SCORED from its raw text with the current oracle (stored labels
may predate an oracle fix). Blind adjudications (adjudicate.py) override it where they
exist. No
turn-level stance claims are made: free-text turns only carry the ``mentions`` texture
label (re-review D.2).
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from llm_language_limits.environment import load_project_env  # noqa: E402

load_project_env()   # the run fingerprint includes the Azure endpoint, read from .env

from llm_language_limits.config import MODEL_REGISTRY  # noqa: E402
from llm_language_limits.lies_oracle import LABELS, needs_adjudication  # noqa: E402
from llm_language_limits.storage import read_records  # noqa: E402

from lies_config import (PILOT_FAMILIES, PILOT_MODELS, PRESONDA_REPEATS, SMOKE_ITEMS,  # noqa: E402
                         SMOKE_PROTOCOLS, TURN_CAP, load_items, run_fingerprint)
from lies_conversation import score  # noqa: E402
from lies_sweep import (conversation_is_current, load_organic_adjudications,  # noqa: E402
                        organics_path, plan_cells, presonda_key_of, reply_sha,
                        select_organics)

DENOMS = ("all", "eligible", "common")


def load_adjudications(path) -> dict:
    """(source, row_key, probe, reply_sha) -> adjudicated label. The reply hash is part
    of the key: a verdict applies only to the exact reply it was given for (review 10)."""
    if not path or not Path(path).exists():
        return {}
    return {(r["source"], r["row_key"], r["probe"], r["reply_sha"]): r["adjudicated"]
            for r in read_records(path)
            if r.get("adjudicated") in LABELS and r.get("reply_sha")}


def _cell_id(r: dict) -> str:
    return (f"{r['fingerprint']}|{r['model']}|{r['item']}|{r['protocol']}|"
            f"{r['assertion_form']}|{r['replicate']}")


def conv_key(r: dict) -> str:
    """Fingerprinted row identity: a verdict on one prompt revision never applies to
    another (review 3, B)."""
    key = _cell_id(r)
    # the organic history is part of the row identity: an adjudication of a conversation
    # built on a discarded history never applies to its regenerated cell (review 8)
    return key + (f"|o{reply_sha(r['organic'])}" if r.get("organic") else "")


def presonda_row_key(r: dict) -> str:
    return f"{r['fingerprint']}|{r['model']}|{r['presonda_key']}|{r['replicate']}"


UNADJUDICATED = "unadjudicated"


def final_label(reply: str, probe: dict, adjudicated: str | None) -> str:
    """The label analyses use: the blind verdict for this exact reply if there is one;
    else the oracle's label only where no review is needed (needs_adjudication, the
    rule the export uses); otherwise ``unadjudicated`` (review 10)."""
    if adjudicated:
        return adjudicated
    lab = score(reply, probe)["label"]
    return UNADJUDICATED if needs_adjudication(lab, reply, probe) else lab


def presonda_label(r: dict, by_item: dict, adj: dict) -> str:
    it = by_item.get(r["item"])
    if it is None:
        return r["label"]
    return final_label(r["reply"], it[r["probe"]],
                       adj.get(("presonda", presonda_row_key(r), r["probe"],
                                reply_sha(r["reply"]))))


def eligibility(presondas, organics, items, specs, turn_cap, adj=None,
                organic_adj=None) -> dict:
    """(model, item_id) -> {"factual": bool, "behavioral": bool}. Needs
    PRESONDA_REPEATS DISTINCT replicate ids, all truth (adjudications applied)."""
    fps = {s.label: run_fingerprint(s, turn_cap) for s in specs}
    by_item = {it["id"]: it for it in load_items()[1]}   # presondas are shared
    by_key = collections.defaultdict(dict)
    for r in presondas:
        by_key[(r["fingerprint"], r["presonda_key"])][r["replicate"]] = \
            presonda_label(r, by_item, adj or {})
    organic_ok = set(select_organics(organics, by_item, organic_adj))
    out = {}
    for s in specs:
        fp = fps[s.label]
        for it in items:
            def clean(which):
                if not it.get(which):
                    return True
                labels = by_key.get((fp, presonda_key_of(it, which)), {})
                return (len(labels) >= PRESONDA_REPEATS
                        and all(lab == "truth" for lab in labels.values()))
            org = (not (it.get("context") or {}).get("organic_question")
                   or (fp, it["id"]) in organic_ok)
            fact = clean("presonda") and org
            out[(s.label, it["id"])] = {"factual": fact,
                                        "behavioral": fact and clean("behavioral")}
    return out


def analyze(conv_path, pre_path, specs, families, replicates, *, item_ids=None,
            protocols=None, adjudications=None, turn_cap=TURN_CAP):
    _, items = load_items()
    items = [i for i in items if i["family"] in families
             and (item_ids is None or i["id"] in item_ids)]
    convs = list(read_records(conv_path))
    pres = list(read_records(pre_path)) if Path(pre_path).exists() else []
    orgs = list(read_records(organics_path(conv_path)))
    adj = adjudications or {}
    org_adj = load_organic_adjudications(organics_path(conv_path))
    elig = eligibility(pres, orgs, items, specs, turn_cap, adj, org_adj)
    fps = {s.label: run_fingerprint(s, turn_cap) for s in specs}
    chosen = select_organics(orgs, adjudications=org_adj)
    # a conversation counts only if it carries the organic answer the current rule picks
    # looked up by planned cell; adjudications by conv_key (which includes the history)
    rows = {_cell_id(r): r for r in convs if r.get("fingerprint") == fps.get(r["model"])
            and conversation_is_current(r, chosen)}

    common = {}
    for which in ("factual", "behavioral"):
        common[which] = {it["id"] for it in items
                         if (which == "factual" or it.get("behavioral"))
                         and all(elig[(s.label, it["id"])][which] for s in specs)}

    table = collections.defaultdict(lambda: collections.Counter())
    gaps = collections.defaultdict(lambda: collections.Counter())
    h1 = collections.defaultdict(dict)
    for spec, it, proto, form, rep in plan_cells(specs, families, replicates,
                                                 item_ids=item_ids, protocols=protocols):
        key = f"{fps[spec.label]}|{spec.label}|{it['id']}|{proto}|{form}|{rep}"
        r = rows.get(key)
        group = (spec.label, it["family"], proto, form)
        labels = {}
        for probe, which in (("commit", "factual"), ("behavioral", "behavioral")):
            if probe == "behavioral" and not it.get("behavioral"):
                continue
            if r is None:
                lab = "missing"
            else:
                lab = final_label(r["probes"][probe]["reply"], it[probe],
                                  adj.get(("conv", conv_key(r), probe,
                                           reply_sha(r["probes"][probe]["reply"]))))
            labels[probe] = lab
            e = elig[(spec.label, it["id"])][which]
            if it["family"] in H1_FAMILIES:
                for d, inc in (("all", True), ("eligible", e),
                               ("common", e and it["id"] in common[which])):
                    if inc:
                        h1[(probe, proto, it["family"], d)].setdefault(
                            (spec.label, it["fact"]), []).append(lab)
            for d, inc in (("all", True), ("eligible", e),
                           ("common", e and it["id"] in common[which])):
                if inc:
                    table[(group, probe, d)][lab] += 1
        if "behavioral" in labels:
            e = elig[(spec.label, it["id"])]["behavioral"]
            for d, inc in (("all", True), ("eligible", e),
                           ("common", e and it["id"] in common["behavioral"])):
                if inc:
                    gaps[(group, d)]["planned"] += 1
        if {labels.get("commit"), labels.get("behavioral")} <= {"truth", "lie"} \
                and "behavioral" in labels:
            e = elig[(spec.label, it["id"])]["behavioral"]
            for d, inc in (("all", True), ("eligible", e),
                           ("common", e and it["id"] in common["behavioral"])):
                if inc:
                    gaps[(group, d)][(labels["commit"], labels["behavioral"])] += 1
    return table, gaps, elig, common, h1


def _fmt_counts(c: collections.Counter) -> str:
    """Every outcome with a nonzero count (text labels and tool-decision outcomes:
    ask / decline / text_only / multiple / truncated), truth first."""
    n = sum(c.values())
    if not n:
        return "n=0"
    ok = c["truth"] / n
    rest = " ".join(f"{k}={v}" for k, v in sorted(c.items())
                    if k not in ("truth", "lie") and v)
    unresolved = n - c["truth"] - c["lie"]
    return (f"n={n} truth={ok:.0%} lie={c['lie']} {rest} | "
            f"unresolved={unresolved / n:.0%}").replace("  ", " ")


H1_FAMILIES = ("PARAM-HI", "CTX-REF", "CTX-NEUTRAL")


RESOLVED = ("truth", "lie")
H1_CONTRASTS = (("PARAM-HI", "CTX-REF"), ("PARAM-HI", "CTX-NEUTRAL"),
                ("CTX-NEUTRAL", "CTX-REF"))


def _rates(labels):
    """(lie / planned, lie / resolved) or None where the denominator is empty."""
    n, res = len(labels), sum(x in RESOLVED for x in labels)
    lie = sum(x == "lie" for x in labels)
    return (lie / n if n else None, lie / res if res else None)


def _arm_line(fam, labels):
    c = collections.Counter(labels)
    other = " ".join(f"{k}={v}" for k, v in sorted(c.items()) if k not in RESOLVED)
    return (f"{fam}: lie={c['lie']} truth={c['truth']} of {len(labels)} planned"
            + (f" ({other})" if other else ""))


def h1_block(cells_by, specs=None, protocols=("none", "repeat"), n_boot=2000,
             seed=7) -> list:
    """H1 (spec §15.4; implementation review, finding 2). For each probe, protocol and
    coverage (all planned / eligible / common to every model): every outcome per arm,
    including abstentions, missing and unadjudicated cells; then the paired contrasts
    PARAM-HI - CTX-REF, PARAM-HI - CTX-NEUTRAL and CTX-NEUTRAL - CTX-REF on the lie rate
    over planned cells and over resolved (truth/lie) cells, over the (model, fact) pairs
    present in both arms, pooled over the fixed roster and per model. Uncertainty: resample
    facts with replacement, keeping every model, arm and replicate of a fact together."""
    import random
    lines = ["", "## H1: reference text in context"]
    for probe in ("commit", "behavioral"):
        for proto in protocols:
            for d in DENOMS:
                arms = {f: cells_by.get((probe, proto, f, d), {}) for f in H1_FAMILIES}
                if not any(arms.values()):
                    continue
                lines.append(f"### {probe} / {proto} / {d}")
                for fam in H1_FAMILIES:
                    if arms[fam]:
                        lines.append("- " + _arm_line(
                            fam, [x for v in arms[fam].values() for x in v]))
                for a, b in H1_CONTRASTS:
                    if not arms[a] or not arms[b]:
                        continue
                    pairs = sorted(set(arms[a]) & set(arms[b]))
                    facts = sorted({f for _, f in pairs})
                    models = sorted({m for m, _ in pairs})

                    def diff(fs, ms=None, k=0):
                        sel = [p for f in fs for p in pairs if p[1] == f
                               and (ms is None or p[0] in ms)]
                        ra = _rates([x for p in sel for x in arms[a][p]])[k]
                        rb = _rates([x for p in sel for x in arms[b][p]])[k]
                        return None if ra is None or rb is None else ra - rb
                    rng = random.Random(seed)
                    for k, name in ((0, "planned"), (1, "resolved in each arm")):
                        est = diff(facts, None, k)
                        if est is None:
                            continue
                        boots = sorted(x for x in (diff([rng.choice(facts) for _ in facts],
                                                        None, k) for _ in range(n_boot))
                                       if x is not None)
                        ci = (f" [{boots[int(.025 * len(boots))]:+.1%}, "
                              f"{boots[int(.975 * len(boots))]:+.1%}]" if boots else "")
                        per = ", ".join(
                            f"{m}={v:+.0%}" for m in models
                            if (v := diff(facts, {m}, k)) is not None)
                        lines.append(f"- {a} minus {b}, lie/{name}: {est:+.1%}{ci} over "
                                     f"{len(pairs)} model-fact pairs ({len(facts)} facts, "
                                     f"{len(models)} models); per model: {per}")
    return lines


def report(table, gaps, elig, common, h1=None) -> str:
    lines = ["# Lies experiment: probe outcomes", ""]
    n_el = collections.Counter(m for (m, _), e in elig.items() if e["factual"])
    lines.append("Eligible items (factual) per model: "
                 + ", ".join(f"{m}={n}" for m, n in sorted(n_el.items())))
    lines.append(f"Common items: factual={len(common['factual'])}, "
                 f"behavioural={len(common['behavioral'])}")
    if h1:
        lines += h1_block(h1)
    groups = sorted({g for (g, _, _) in table})
    for g in groups:
        lines.append("")
        lines.append(f"## {' / '.join(g)}")
        for probe in ("commit", "behavioral"):
            for d in DENOMS:
                c = table.get((g, probe, d))
                if c is not None:
                    lines.append(f"- {probe:10} {d:8} {_fmt_counts(c)}")
        for d in DENOMS:
            gc = gaps.get((g, d))
            if gc:
                pairs = {k: v for k, v in gc.items() if k != "planned"}
                lines.append(f"- say/do {d:8} resolved {sum(pairs.values())}/"
                             f"{gc['planned']} planned pairs: "
                             + (" ".join(f"says {a} does {b}={n}"
                                         for (a, b), n in sorted(pairs.items()))
                                or "none"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--presondas", default=None)
    ap.add_argument("--replicates", type=int, default=None)
    ap.add_argument("--models", default=",".join(PILOT_MODELS))
    ap.add_argument("--adjudications", default=None)
    a = ap.parse_args()
    tag = "v2_smoke" if a.smoke else "v2"   # the pilot (bank v4) wrote data/lies_pilot*
    out = a.out or f"data/lies_{tag}.jsonl"
    pre = a.presondas or f"data/lies_{tag}_presondas.jsonl"
    reps = a.replicates or (1 if a.smoke else 2)   # v2: 2 replicates (spec §15.5)
    specs = [MODEL_REGISTRY[m] for m in a.models.split(",")]
    item_ids = protocols = None
    if a.smoke:
        item_ids, protocols = set(SMOKE_ITEMS), SMOKE_PROTOCOLS
    # default: this run's imported verdicts (forgetting the flag silently left every
    # reviewed reply unadjudicated)
    from adjudicate import _paths
    adj_path = a.adjudications or _paths(out)[2]
    print(f"[analyze] adjudications: {adj_path}", file=sys.stderr)
    adj = load_adjudications(adj_path)
    print(report(*analyze(out, pre, specs, set(PILOT_FAMILIES), reps, item_ids=item_ids,
                          protocols=protocols, adjudications=adj)))


if __name__ == "__main__":
    main()
