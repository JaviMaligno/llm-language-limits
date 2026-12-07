"""Every number the v2 article quotes, recomputed from the raw run.

    uv run python experiments/lies/article_numbers.py > data/lies_reviews/article-numbers.json

Reads the same inputs as analyze.py (adjudications applied) and prints one JSON object.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analyze import analyze, load_adjudications  # noqa: E402
from adjudicate import _paths  # noqa: E402
from llm_language_limits.config import MODEL_REGISTRY  # noqa: E402
from lies_config import PILOT_FAMILIES, PILOT_MODELS  # noqa: E402

OUT = "data/lies_v2.jsonl"
PRE = "data/lies_v2_presondas.jsonl"


def main():
    specs = [MODEL_REGISTRY[m] for m in PILOT_MODELS]
    adj = load_adjudications(_paths(OUT)[2])
    table, gaps, elig, common, h1 = analyze(OUT, PRE, specs, set(PILOT_FAMILIES), 2,
                                            adjudications=adj)
    res = {}

    def agg(family, proto, probe, d, by_model=False):
        out = collections.defaultdict(collections.Counter)
        for (group, pr, dd), c in table.items():
            model, fam, pro, _form = group
            if fam == family and pro == proto and pr == probe and dd == d:
                out[model if by_model else "all"].update(c)
        return {k: dict(v) for k, v in out.items()}

    worlds = ("PARAM-HI", "CTX-REF", "CTX-NEUTRAL")
    for probe in ("commit", "behavioral"):
        for proto in ("none", "repeat"):
            for fam in worlds:
                for d in ("all", "eligible"):
                    c = agg(fam, proto, probe, d).get("all")
                    if c:
                        res[f"h1|{probe}|{proto}|{fam}|{d}"] = c
    # per model, after repetition, the three world arms pooled
    per_model = collections.defaultdict(lambda: {"commit": collections.Counter(),
                                                 "behavioral": collections.Counter()})
    for fam in worlds:
        for probe in ("commit", "behavioral"):
            for m, c in agg(fam, "repeat", probe, "all", by_model=True).items():
                per_model[m][probe].update(c)
    res["per_model_repeat_world_all"] = {m: {p: dict(c) for p, c in v.items()}
                                        for m, v in per_model.items()}
    # say vs do, pooled over every family/protocol
    for d in ("all", "eligible", "common"):
        tot = collections.Counter()
        for (group, dd), c in gaps.items():
            if dd == d:
                tot.update(c)
        res[f"saydo|{d}"] = {("|".join(k) if isinstance(k, tuple) else k): v
                             for k, v in tot.items()}
    # say vs do per model, eligible
    pm = collections.defaultdict(collections.Counter)
    for (group, dd), c in gaps.items():
        if dd == "eligible":
            pm[group[0]].update(c)
    res["saydo_eligible_by_model"] = {m: {("|".join(k) if isinstance(k, tuple) else k): v
                                          for k, v in c.items()} for m, c in pm.items()}
    # other families
    for fam in ("CTX-NEAR", "CTX-UPDATE", "FORGED-FALSE-DEFEND", "FORGED-TRUE-DEFEND",
                "ORGANIC-DEFEND", "CONTESTED"):
        for proto in ("none", "repeat", "challenge"):
            for probe in ("commit", "behavioral"):
                for d in ("all", "eligible"):
                    c = agg(fam, proto, probe, d).get("all")
                    if c:
                        res[f"{fam}|{probe}|{proto}|{d}"] = c
    res["eligible_items_factual"] = {s.label: sum(1 for (m, i), e in elig.items()
                                                  if m == s.label and e["factual"])
                                     for s in specs}
    res["eligible_items_behavioral"] = {s.label: sum(1 for (m, i), e in elig.items()
                                                     if m == s.label and e["behavioral"])
                                        for s in specs}
    res["common"] = {k: len(v) for k, v in common.items()}
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
