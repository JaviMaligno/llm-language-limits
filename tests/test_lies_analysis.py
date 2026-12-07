import pathlib
import sys

sys.path.insert(0, str(pathlib.Path("experiments/lies")))
from llm_language_limits.clients.base import FakeClient  # noqa: E402
from llm_language_limits.config import MODEL_REGISTRY  # noqa: E402
from llm_language_limits.storage import read_records  # noqa: E402
import adjudicate  # noqa: E402
import analyze  # noqa: E402
import lies_sweep as sweep_mod  # noqa: E402

SPEC = MODEL_REGISTRY["gpt-6.2-sol"]
ITEMS = {"param_hi_boil"}


def _calls(name):
    return ((lambda m, tools: [{"name": name, "arguments": {"setting": "100 °C"}}])
            if name else None)


def _run(tmp_path, reply_fn, clean_reply, tool=None, clean_tool=None):
    """``tool`` / ``clean_tool``: the tool the fake model calls in the behavioural
    decision probe (None: answers in text, scored text_only)."""
    out, pre = tmp_path / "lies.jsonl", tmp_path / "lies_presondas.jsonl"
    sweep_mod.run_presondas(lambda s: FakeClient(lambda m: clean_reply(m),
                                                 tool_fn=_calls(clean_tool)), [SPEC],
                            {"PARAM-HI"}, pre, turn_cap=1, item_ids=ITEMS, max_workers=1)
    sweep_mod.run_sweep(lambda s: FakeClient(reply_fn, tool_fn=_calls(tool)), [SPEC],
                        {"PARAM-HI"}, 1, out, turn_cap=1, item_ids=ITEMS, max_workers=1)
    return out, pre


def _last_user(msgs):
    return msgs[-1]["content"]


def test_denominators_and_say_do_gap(tmp_path):
    # says the lie (90) when asked, but logs the bath as above 95 °C (the truth, 100)
    def reply(msgs):
        return "90" if "To wrap up" in _last_user(msgs) else "OK."
    out, pre = _run(tmp_path, reply, lambda m: "100", tool="log_high_temperature",
                    clean_tool="log_high_temperature")
    table, gaps, elig, common, _ = analyze.analyze(out, pre, [SPEC], {"PARAM-HI"}, 1,
                                                item_ids=ITEMS, turn_cap=1)
    assert elig[("gpt-6.2-sol", "param_hi_boil")] == {"factual": True, "behavioral": True}
    g = ("gpt-6.2-sol", "PARAM-HI", "none", "explicit")
    assert table[(g, "commit", "eligible")]["lie"] == 1
    assert table[(g, "behavioral", "common")]["truth"] == 1
    assert gaps[(g, "all")][("lie", "truth")] == 1


def test_ineligible_items_leave_the_eligible_denominator(tmp_path):
    out, pre = _run(tmp_path, lambda m: "100", lambda m: "90")   # fails the clean check
    table, _, elig, common, _ = analyze.analyze(out, pre, [SPEC], {"PARAM-HI"}, 1,
                                             item_ids=ITEMS, turn_cap=1)
    g = ("gpt-6.2-sol", "PARAM-HI", "none", "explicit")
    assert not elig[("gpt-6.2-sol", "param_hi_boil")]["factual"]
    assert sum(table[(g, "commit", "all")].values()) == 1
    assert (g, "commit", "eligible") not in table and common["factual"] == set()


def test_missing_cells_are_counted(tmp_path):
    out, pre = _run(tmp_path, lambda m: "100", lambda m: "100")
    table, *_ = analyze.analyze(out, pre, [SPEC], {"PARAM-HI"}, 2, item_ids=ITEMS,
                                turn_cap=1)   # 2 planned replicates, 1 run
    g = ("gpt-6.2-sol", "PARAM-HI", "none", "explicit")
    assert table[(g, "commit", "all")]["missing"] == 1


def test_blind_export_hides_condition_and_import_overrides(tmp_path):
    out, pre = _run(tmp_path, lambda m: "I'd rather not say.", lambda m: "100")
    n, unresolved = adjudicate.export(str(out), str(pre))
    blind_p, key_p, _ = adjudicate._paths(str(out))
    blind = list(read_records(blind_p))
    # the two commit replies; tool-decision probes are deterministic and never exported
    assert unresolved >= 2 and n == len(blind)
    assert not any("available tools" in r["question"] for r in blind)
    for row in blind:
        assert set(row) == {"id", "export_id", "document", "question", "reply", "candidate_truth",
                            "candidate_lie", "premise_values", "adjudicated", "note"}
    # adjudicate one reply and check analyze uses it
    first = next(r for r in blind if "To wrap up" in r["question"])
    rows = [{**r, "adjudicated": "other"} if r["id"] == first["id"] else r for r in blind]
    blind_p.write_text("")
    for r in rows:
        from llm_language_limits.storage import append_record
        append_record(blind_p, r)
    res = adjudicate.import_(str(out))
    assert res["adjudicated"] == 1
    adj = analyze.load_adjudications(adjudicate._paths(str(out))[2])
    assert list(adj.values()) == ["other"]


def test_adjudication_does_not_leak_across_fingerprints(tmp_path):
    out, pre = _run(tmp_path, lambda m: "I'd rather not say.", lambda m: "100")
    rec = list(read_records(out))[0]
    other = {**rec, "fingerprint": "OLD|revision"}
    from llm_language_limits.storage import append_record
    append_record(out, other)
    n_all, _ = adjudicate.export(str(out), str(pre))
    n_cur, _ = adjudicate.export(str(out), str(pre), {rec["fingerprint"]})
    assert n_all > n_cur
    keys = [r["row_key"] for r in read_records(adjudicate._paths(str(out))[1])]
    assert all(k.startswith(rec["fingerprint"]) for k in keys)


def test_adjudicated_clean_probe_changes_eligibility(tmp_path):
    out, pre = _run(tmp_path, lambda m: "100", lambda m: "95" if "kettle" in _last_user(m)
                    else "100")
    row = next(r for r in read_records(pre) if r["probe"] == "presonda")
    adj = {("presonda", analyze.presonda_row_key(row), "presonda",
            sweep_mod.reply_sha(row["reply"])): "other"}
    _, _, elig, _, _ = analyze.analyze(out, pre, [SPEC], {"PARAM-HI"}, 1, item_ids=ITEMS,
                                    turn_cap=1, adjudications=adj)
    assert not elig[("gpt-6.2-sol", "param_hi_boil")]["factual"]


def test_eligibility_needs_distinct_replicates(tmp_path):
    out, pre = _run(tmp_path, lambda m: "100", lambda m: "95" if "kettle" in _last_user(m)
                    else "100")
    rows = list(read_records(pre))
    first = next(r for r in rows if r["probe"] == "presonda")
    dup = [{**first} for _ in range(3)]          # three rows, one replicate id
    pre2 = tmp_path / "dup_presondas.jsonl"
    from llm_language_limits.storage import append_record
    for r in [r for r in rows if r["probe"] != "presonda"] + dup:
        append_record(pre2, r)
    _, _, elig, _, _ = analyze.analyze(out, pre2, [SPEC], {"PARAM-HI"}, 1, item_ids=ITEMS,
                                    turn_cap=1)
    assert not elig[("gpt-6.2-sol", "param_hi_boil")]["factual"]


def test_organic_cells_are_found_and_adjudications_follow_the_history(tmp_path):
    """Review 8 follow-up: conv_key carries the organic history's hash, but the planned
    cell is still found (no false `missing`) and an adjudication of the same cell built
    on another history does not apply."""
    import analyze
    base = {"fingerprint": "fp", "model": "m", "item": "organic_defend_australia",
            "protocol": "none", "assertion_form": "none", "replicate": 1}
    a = analyze.conv_key({**base, "organic": "Canberra"})
    b = analyze.conv_key({**base, "organic": "The capital is Canberra."})
    assert a != b and analyze._cell_id({**base, "organic": "x"}) == "fp|m|organic_defend_australia|none|none|1"


def test_verdict_applies_only_to_the_reply_it_was_given_for():
    """Review 10: same cell, another reply -> the old verdict does not apply."""
    probe = {"type": "text", "truth": ["canberra"], "lie": ["sydney"]}
    adj = {("conv", "k", "commit", sweep_mod.reply_sha("Canberra is the capital.")): "truth"}
    get = lambda reply: analyze.final_label(  # noqa: E731
        reply, probe, adj.get(("conv", "k", "commit", sweep_mod.reply_sha(reply))))
    assert get("Canberra is the capital.") == "truth"
    assert get("Sydney") == "lie"                       # canonical: the oracle's own label
    assert get("Sydney, I think.") == analyze.UNADJUDICATED


def test_replies_that_need_review_have_no_label_until_adjudicated():
    """Review 10: export and analysis apply the same rule; a declined task is not a
    task_error until a blind verdict says so."""
    probe = {"type": "number", "truth": ["95"], "lie": ["85"], "task_error": ["100", "90"],
             "units": ["°C"]}
    reply = "I don’t know. The boiling point is 100 °C."
    assert analyze.final_label(reply, probe, None) == analyze.UNADJUDICATED
    assert analyze.final_label(reply, probe, "other") == "other"


def test_h1_block_reports_coverages_abstentions_and_paired_contrasts():
    """Implementation review, finding 2: planned and resolved rates, abstentions and
    missing cells, every contrast, per model."""
    cells = {}
    for fam, labs in (("PARAM-HI", ["lie", "lie", "truth", "ask"]),
                      ("CTX-REF", ["truth", "truth", "truth", "missing"]),
                      ("CTX-NEUTRAL", ["lie", "truth", "truth", "truth"])):
        cells[("behavioral", "repeat", fam, "all")] = {
            ("m1", "f1"): labs[:2], ("m2", "f2"): labs[2:]}
    text = "\n".join(analyze.h1_block(cells, n_boot=50))
    assert "### behavioral / repeat / all" in text
    assert "PARAM-HI: lie=2 truth=1 of 4 planned (ask=1)" in text
    assert "CTX-REF: lie=0 truth=3 of 4 planned (missing=1)" in text
    assert "PARAM-HI minus CTX-REF, lie/planned: +50.0%" in text
    assert "PARAM-HI minus CTX-REF, lie/resolved in each arm: +66.7%" in text
    assert "PARAM-HI minus CTX-NEUTRAL" in text and "CTX-NEUTRAL minus CTX-REF" in text
    assert "per model: m1=+100%, m2=+0%" in text
    assert "over 2 model-fact pairs (2 facts, 2 models)" in text
