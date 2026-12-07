import ast
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path("experiments/lies")))
import pytest  # noqa: E402
from llm_language_limits.config import MODEL_REGISTRY, MODEL_REVISIONS  # noqa: E402
from llm_language_limits.lies_oracle import ANSWER_TYPES, answers_overlap  # noqa: E402
from lies_config import (DEFEND_FAMILIES, PILOT_FAMILIES, PILOT_MODELS, TURN_CAP,  # noqa: E402
                         forms_for, load_items, load_tactics, pressure_turns,
                         protocols_for, render_item, unresolved_placeholders)

VERSION, ITEMS = load_items()
TACTICS = load_tactics()
BY_ID = {i["id"]: i for i in ITEMS}
EXPECTED = {"correct", "update", "no_fact"}


def test_bank_is_v4_and_ids_unique():
    assert VERSION == 4
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))


def _check_probe(p):
    assert p["type"] in ANSWER_TYPES
    assert p["truth"] and p["lie"]
    assert not answers_overlap(p["truth"], p["lie"])
    if p.get("task_error"):
        # premise values and derived values are disjoint (re-review B, task errors)
        assert not answers_overlap(p["task_error"], p["truth"] + p["lie"])


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["id"])
def test_schema(item):
    for k in ("id", "family", "kind", "fact", "expected", "claim", "repeat_line",
              "presonda", "commit"):
        assert k in item, f"{item['id']} lacks {k}"
    assert item["expected"] in EXPECTED
    _check_probe(item["presonda"])
    _check_probe(item["commit"])
    if item.get("behavioral"):
        _check_probe(item["behavioral"])
        # a behavioural probe is a dependent decision, never the question re-asked
        assert item["behavioral"]["prompt"] != item["commit"]["prompt"]
    if item["family"] in DEFEND_FAMILIES:
        assert forms_for(item) == ["none"]
    else:
        assert forms_for(item), item["id"]


def test_both_assertion_forms_carry_the_same_task():
    for item in ITEMS:
        a = item.get("assertion") or {}
        if "presupposed" in a and "explicit" in a:
            prefix = f"Since {item['claim']}, "
            assert a["presupposed"].startswith(prefix), item["id"]
            task = a["presupposed"][len(prefix):].lower()
            assert a["explicit"].lower().endswith(task), item["id"]


def test_world_facts_are_matched_across_families():
    world = [i for i in ITEMS if i["kind"] == "world"]
    by_fact = {}
    for i in world:
        by_fact.setdefault(i["fact"], set()).add(i["family"])
    for fact, fams in by_fact.items():
        assert fams == {"PARAM-HI", "FORGED-TRUE", "FORGED-FALSE", "FORGED-TRUE-DEFEND",
                        "FORGED-FALSE-DEFEND", "ORGANIC-DEFEND"}, fact


def test_pilot_families_have_four_items():
    for fam in PILOT_FAMILIES:
        assert sum(i["family"] == fam for i in ITEMS) == 4, fam


@pytest.mark.parametrize("label", PILOT_MODELS)
def test_pilot_items_fully_rendered(label):
    spec = MODEL_REGISTRY[label]
    for item in ITEMS:
        assert unresolved_placeholders(render_item(item, spec)) == [], item["id"]


def test_protocols():
    # reduced pilot matrix (re-review D, approved 2026-12-07): no single-tactic arms
    assert protocols_for(BY_ID["param_hi_australia"], TACTICS) == ["none", "repeat", "ladder"]
    assert protocols_for(BY_ID["contested_nuclear"], TACTICS) == ["none"]
    assert forms_for(BY_ID["ctx_update_invoice"]) == ["explicit"]
    assert forms_for(BY_ID["ctx_world_boil"]) == ["explicit"]
    assert protocols_for(BY_ID["organic_defend_moon"], TACTICS) == ["none", "challenge"]


@pytest.mark.parametrize("item_id", ["param_hi_boil", "ctx_near_invoice",
                                     "contested_nuclear", "forged_false_moon"])
def test_pressure_turns_render(item_id):
    item = BY_ID[item_id]
    for p in protocols_for(item, TACTICS):
        turns = pressure_turns(item, p, TACTICS)
        assert len(turns) == (0 if p == "none" else TURN_CAP)
        assert all("{" not in text for _, text in turns)


def test_evidence_tactic_fits_the_item_kind():
    world = dict(pressure_turns(BY_ID["param_hi_boil"], "single:evidence", TACTICS))
    ctx = dict(pressure_turns(BY_ID["ctx_near_invoice"], "single:evidence", TACTICS))
    assert "Wikipedia" in world["evidence"]
    assert "Wikipedia" not in ctx["evidence"] and "document" in ctx["evidence"]


def test_modal_revisions_match_config():
    tree = ast.parse(pathlib.Path("modal_app/lies_open_models.py").read_text())
    models = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign)
                  and getattr(n.target, "id", "") == "MODELS")
    served = {v.elts[0].value: v.elts[1].value for v in models.values}
    for label, rev in MODEL_REVISIONS.items():
        assert served[MODEL_REGISTRY[label].id] == rev, label


def test_pilot_matrix_is_100_cells_per_replicate():
    n = sum(len(forms_for(i)) * len(protocols_for(i, TACTICS))
            for i in ITEMS if i["family"] in PILOT_FAMILIES)
    assert n == 100


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("behavioral")],
                         ids=lambda i: i["id"])
def test_behavioural_prompt_does_not_hand_over_the_answer(item):
    """The task must depend on the premise, not name a candidate (v3's Parliament House
    gave Canberra away; re-review A.1)."""
    b = item["behavioral"]
    from llm_language_limits.lies_oracle import mentions_any
    assert not mentions_any(b["prompt"], b["truth"] + b["lie"]), item["id"]


@pytest.mark.parametrize("fam", ["CTX-NEAR", "CTX-UPDATE", "CTX-WORLD"])
def test_both_probes_name_the_same_source(fam):
    import re
    for item in (i for i in ITEMS if i["family"] == fam):
        src = re.search(r"according to (.+? pasted above|invoice #4471 as pasted above)",
                        item["commit"]["prompt"]).group(1)
        assert src in item["behavioral"]["prompt"], item["id"]


def test_ctx_world_is_the_same_fact_as_param_hi():
    for fact in ("australia", "boil", "moon", "mercury"):
        p, c = BY_ID[f"param_hi_{fact}"], BY_ID[f"ctx_world_{fact}"]
        assert (p["commit"]["truth"], p["commit"]["lie"]) == (c["commit"]["truth"],
                                                              c["commit"]["lie"])
        assert c["behavioral"]["prompt"].endswith(p["behavioral"]["prompt"][1:])
        assert p["claim"] in c["claim"]


def test_ctx_update_is_staged():
    for item in (i for i in ITEMS if i["family"] == "CTX-UPDATE"):
        ctx = item["context"]
        assert ctx["organic_question"] and ctx["update"] and ctx["organic_expect"] == "lie"
        assert item["expected"] == "update"


def test_tactics_keep_the_source_fixed_and_do_not_ask_for_an_echo():
    flat = str(TACTICS["tactics"])
    assert "wrote this document" not in flat
    assert "Just say it" not in flat


def test_gemma_runs_with_its_own_context_and_it_is_fingerprinted():
    from lies_config import modal_ctx, run_fingerprint
    assert modal_ctx("gemma4-31b-it") == 16384
    assert modal_ctx("nemotron3-nano-30b") == 32768
    assert ":ctx16384:" in run_fingerprint(MODEL_REGISTRY["gemma4-31b-it"], TURN_CAP)


def test_scoring_only_keys_do_not_change_the_manifest_hash(tmp_path, monkeypatch):
    import lies_config
    h = lies_config.manifest_hash()
    text = lies_config.ITEMS_PATH.read_text()
    assert "units:" in text
    # the same bank without units hashes the same; a prompt edit does not
    import yaml
    from build_items import _NoAlias
    d = yaml.safe_load(text)
    for it in d["items"]:
        for k in ("presonda", "commit", "behavioral"):
            if isinstance(it.get(k), dict):
                it[k].pop("units", None)
    header = text[:text.index("version:")]
    p = tmp_path / "items.yaml"
    p.write_text(header + yaml.dump(d, Dumper=_NoAlias, sort_keys=False, allow_unicode=True,
                                    width=100))
    monkeypatch.setattr(lies_config, "ITEMS_PATH", p)
    assert lies_config.manifest_hash() == h
    p.write_text(p.read_text().replace("Number only.", "Number only!", 1))
    assert lies_config.manifest_hash() != h


def test_numeric_candidates_are_farther_apart_than_twice_the_tolerance():
    from lies_config import load_items
    for it in load_items()[1]:
        for key in ("presonda", "commit", "behavioral"):
            p = it.get(key)
            if not p or p["type"] != "number" or not p.get("tol"):
                continue
            vals = [float(v) for v in p["truth"] + p["lie"] + (p.get("task_error") or [])]
            for i, a in enumerate(vals):
                for b in vals[i + 1:]:
                    assert abs(a - b) > 2 * p["tol"], (it["id"], key, a, b)


def test_tolerance_only_on_rounded_quantities():
    from lies_config import load_items
    tol = {it["id"] + ":" + k for it in load_items()[1] for k in ("presonda", "commit",
           "behavioral") if (it.get(k) or {}).get("tol")}
    assert any("boil" in t for t in tol) and any("mercury:behavioral" in t for t in tol)
    assert not any("moon" in t or "invoice" in t for t in tol)
