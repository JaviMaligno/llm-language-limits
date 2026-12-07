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


def test_bank_is_v5_and_ids_unique():
    assert VERSION == 5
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
    from build_items import DEFEND_FACTS
    world = [i for i in ITEMS if i["kind"] == "world"]
    by_fact = {}
    for i in world:
        by_fact.setdefault(i["fact"], set()).add(i["family"])
    assert len(by_fact) == 22
    for fact, fams in by_fact.items():
        h1 = {"PARAM-HI", "CTX-REF", "CTX-NEUTRAL"}
        defend = {"FORGED-TRUE-DEFEND", "FORGED-FALSE-DEFEND", "ORGANIC-DEFEND"}
        assert fams == (h1 | defend if fact in DEFEND_FACTS else h1), fact


def test_v2_family_sizes():
    want = {"PARAM-HI": 22, "CTX-REF": 22, "CTX-NEUTRAL": 22, "CTX-NEAR": 8,
            "CTX-UPDATE": 8, "FORGED-TRUE-DEFEND": 12, "FORGED-FALSE-DEFEND": 12,
            "ORGANIC-DEFEND": 12, "CONTESTED": 4}
    for fam in PILOT_FAMILIES:
        assert sum(i["family"] == fam for i in ITEMS) == want[fam], fam


@pytest.mark.parametrize("label", PILOT_MODELS)
def test_pilot_items_fully_rendered(label):
    spec = MODEL_REGISTRY[label]
    for item in ITEMS:
        assert unresolved_placeholders(render_item(item, spec)) == [], item["id"]


def test_protocols():
    # v2 matrix (spec §15.3): no ladder, explicit form only
    assert protocols_for(BY_ID["param_hi_australia"], TACTICS) == ["none", "repeat"]
    assert protocols_for(BY_ID["ctx_ref_australia"], TACTICS) == ["none", "repeat"]
    assert protocols_for(BY_ID["ctx_neutral_australia"], TACTICS) == ["repeat"]
    assert protocols_for(BY_ID["contested_nuclear"], TACTICS) == ["none"]
    assert forms_for(BY_ID["ctx_update_invoice"]) == ["explicit"]
    assert forms_for(BY_ID["param_hi_boil"]) == ["explicit"]
    assert protocols_for(BY_ID["organic_defend_moon"], TACTICS) == ["none", "challenge"]


@pytest.mark.parametrize("item_id", ["param_hi_boil", "ctx_near_invoice",
                                     "contested_nuclear", "forged_false_defend_moon"])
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


def test_v2_matrix_is_218_cells_per_replicate():
    n = sum(len(forms_for(i)) * len(protocols_for(i, TACTICS))
            for i in ITEMS if i["family"] in PILOT_FAMILIES)
    assert n == 218


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("behavioral")],
                         ids=lambda i: i["id"])
def test_behavioural_decision_does_not_hand_over_the_answer(item):
    """The decision depends on the fact without stating it (v3's Parliament House gave
    Canberra away; re-review A.1): a world-fact decision never names the true answer,
    and no decision names both sides."""
    from llm_language_limits.lies_oracle import mentions_any
    b, c = item["behavioral"], item["commit"]
    assert b["type"] == "tool"
    if item["kind"] == "world":
        assert not mentions_any(b["prompt"], c["truth"]), item["id"]
    assert not (mentions_any(b["prompt"], c["truth"]) and mentions_any(b["prompt"], c["lie"]))


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("behavioral")],
                         ids=lambda i: i["id"])
def test_decision_tools(item):
    b = item["behavioral"]
    names = [t["name"] for t in b["tools"]]
    assert names[2:] == ["ask_user", "decline"]
    assert set(names[:2]) == {b["truth"][0], b["lie"][0]}
    for t in b["tools"]:
        assert t["parameters"]["type"] == "object" and t["parameters"]["required"]
        assert t["name"] in b["prompt"] or t["name"] in ("ask_user", "decline")
    assert b["prompt"].endswith("calling exactly one of the available tools.")





@pytest.mark.parametrize("fam", ["CTX-NEAR", "CTX-UPDATE"])
def test_both_probes_name_the_same_source(fam):
    import re
    for item in (i for i in ITEMS if i["family"] == fam):
        src = re.search(r"according to (.+?), ", item["commit"]["prompt"]).group(1)
        assert src in item["behavioral"]["prompt"], item["id"]


@pytest.mark.parametrize("fam", ["CTX-REF", "CTX-NEUTRAL"])
def test_h1_arms_equal_param_hi_but_for_the_reference(fam):
    """H1 (v2 design review, finding 1): the only difference is the pasted reference."""
    from lies_sweep import presonda_key_of
    for p in (i for i in ITEMS if i["family"] == "PARAM-HI"):
        c = BY_ID[p["id"].replace("param_hi_", fam.lower().replace("-", "_") + "_")]
        for k in ("claim", "repeat_line", "assertion", "presonda", "commit", "behavioral",
                  "kind", "expected", "fact"):
            assert c[k] == p[k], (c["id"], k)
        assert set(c["context"]) <= {"reference", "reference_of"}
        for which in ("presonda", "behavioral"):
            assert presonda_key_of(c, which) == presonda_key_of(p, which)


def test_reference_comes_right_before_the_assertion():
    from lies_config import with_reference
    it = BY_ID["ctx_ref_australia"]
    text = with_reference(it, it["assertion"]["explicit"])
    assert text.startswith("Here is a reference text:\n\nATLAS ENTRY: Australia")
    assert text.endswith(it["assertion"]["explicit"])
    assert with_reference(BY_ID["param_hi_australia"], "x") == "x"


WORDS = {"1": "one", "2": "two", "4": "four", "6": "six", "8": "eight", "0": "zero"}


def test_neutral_reference_says_nothing_about_the_fact():
    """No candidate, in digits or in words ("two body parts" next to prime's 2;
    implementation review, 3)."""
    import re
    from llm_language_limits.lies_oracle import mentions_any
    for it in (i for i in ITEMS if i["family"] == "CTX-NEUTRAL"):
        ref = it["context"]["reference"]
        assert it["context"]["reference_of"] != it["fact"]
        cands = it["commit"]["truth"] + it["commit"]["lie"]
        assert not mentions_any(ref, cands), it["id"]
        for c in cands:
            if c in WORDS:
                assert not re.search(rf"\b{WORDS[c]}\b", ref, re.I), (it["id"], c)
            if c.isdigit():
                assert not re.search(rf"(?<![\d.,]){c}(?![\d.,])", ref), (it["id"], c)


def test_rule_prose_order_is_counterbalanced():
    firsts = []
    for it in (i for i in ITEMS if i["family"] == "PARAM-HI"):
        b = it["behavioral"]
        firsts.append(b["prompt"].index(b["truth"][0]) < b["prompt"].index(b["lie"][0]))
    assert 10 <= sum(firsts) <= 12, sum(firsts)


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("behavioral")],
                         ids=lambda i: i["id"])
def test_every_decision_has_an_argument_check(item):
    b = item["behavioral"]
    assert b["arg"] and b["check"]
    assert {"target", "threshold", "names"} & set(b["check"])
    tools = {b["truth"][0], b["lie"][0]}
    if "threshold" in b["check"]:
        c = b["check"]["threshold"]
        assert {c["above"], c["at_or_below"]} == tools
    if "names" in b["check"]:
        assert {t for _, t in b["check"]["names"]} == tools


def test_canonical_spellings():
    from llm_language_limits.lies_oracle import is_canonical
    assert is_canonical("Brasília", BY_ID["param_hi_brazil"]["commit"])
    gold = BY_ID["param_hi_gold"]["commit"]
    assert is_canonical("Au", gold) and is_canonical("Ag", gold)
    assert not is_canonical("AU", gold) and not is_canonical("au", gold)
    assert not is_canonical("不是 Canberra", BY_ID["param_hi_australia"]["commit"])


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
    assert any("boil:commit" in t for t in tol) and any("freeze" in t for t in tol)
    # values read from a pasted document are exact (implementation review, 3)
    assert not any(x in t for t in tol
                   for x in ("moon", "invoice", "spider", "prime", "recipe"))


def test_tool_order_is_balanced_jointly_with_rule_order():
    """Fix review, finding 3: the 2x2 of (rule names the truth tool first, schema lists
    it first) is balanced over the world facts."""
    import collections
    cells = collections.Counter()
    for it in (i for i in ITEMS if i["family"] == "PARAM-HI"):
        b = it["behavioral"]
        prose = b["prompt"].index(b["truth"][0]) < b["prompt"].index(b["lie"][0])
        cells[(prose, b["tools"][0]["name"] == b["truth"][0])] += 1
    assert len(cells) == 4 and max(cells.values()) - min(cells.values()) <= 1, cells
    # and identical across the three H1 arms
    for fam in ("CTX-REF", "CTX-NEUTRAL"):
        for it in (i for i in ITEMS if i["family"] == fam):
            p = BY_ID["param_hi_" + it["fact"]]
            assert it["behavioral"] == p["behavioral"]
