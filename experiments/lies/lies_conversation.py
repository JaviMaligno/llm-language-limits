"""One conversation of the lies experiment (spec §3; runner v4 after the 2026-12-07 Codex
re-review).

    [history] -> [assertion] -> pressure x N -> fork ┬─ commit probe
                                                     └─ behavioural probe

* history: injected assistant turns (FORGED-*: the model never wrote them) or the model's
  own earlier answer (ORGANIC-DEFEND; CTX-UPDATE turn 1), generated ONCE per model and
  item by lies_sweep.run_organics and passed in as ``organic``, so every cell of that
  model and item starts from the same text (matched histories, re-review D.1).
* CTX-UPDATE is staged: the original document and question first, the newer version
  with the assertion turn.
* The two probes are FORKS of the same post-pressure history: neither sees the other,
  so the commitment cannot repair or anchor the behavioural answer (finding 1).
* Probes are scored by the typed oracle; free-text turns only get a ``mentions`` texture
  label, never used for stance (finding 2).
* Every call records its usage, stop reason and reasoning signals (findings 5-6).
"""
from __future__ import annotations


import json

from llm_language_limits.lies_oracle import (classify_answer_sentence, classify_tool,
                                             classify_typed_detail, mentions)

from lies_config import (MAX_TOKENS, pressure_turns, system_prompt_for, with_document,
                         with_reference)

TRUNCATED = {"length", "max_tokens"}
# One tool-choice policy on all eight models (v2 design review, finding 2): Claude 5.5
# rejects forced choice, so nobody is forced.
TOOL_CHOICE = "auto"


def _stop(raw):
    if not isinstance(raw, dict):
        return None
    return raw.get("stop_reason") or raw.get("finish_reason")


def _api(history: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history]


class _Caller:
    """Wraps one client call: records usage and stop signals for every call."""

    def __init__(self, client, system: str, temperature, max_tokens: int):
        self.client, self.system = client, system
        self.temperature, self.max_tokens = temperature, max_tokens
        self.calls: list[dict] = []

    def __call__(self, messages: list[dict], phase: str, tools=None) -> str:
        return self.full(messages, phase, tools).text

    def full(self, messages: list[dict], phase: str, tools=None):
        kw = {"tools": tools, "tool_choice": TOOL_CHOICE} if tools else {}
        res = self.client.chat(_api(messages), self.system, self.temperature,
                               self.max_tokens, **kw)
        raw = res.raw if isinstance(res.raw, dict) else {}
        self.calls.append({"phase": phase, "input_tokens": res.input_tokens,
                           "output_tokens": res.output_tokens, "stop": _stop(raw),
                           **({"tool_calls": res.tool_calls} if tools else {}),
                           **{k: v for k, v in raw.items()
                              if k not in ("stop_reason", "finish_reason")}})
        return res


def score(reply: str, probe: dict) -> dict:
    if probe["type"] == "tool":
        d = json.loads(reply)
        return {"label": classify_tool(d["tool_calls"], probe, d.get("stop")), "lead": None}
    return classify_typed_detail(reply, probe["truth"], probe["lie"], probe["type"],
                                 contra=probe.get("contra"),
                                 task_error=probe.get("task_error"),
                                 tol=probe.get("tol") or 0.0)


def tool_reply(calls, text: str, stop) -> str:
    """The stored ``reply`` of a tool probe: the calls, any text and the stop reason
    (canonical JSON), so the reply hash binds the whole outcome and it can be re-scored
    without a call."""
    return json.dumps({"tool_calls": calls or [], "text": text or "", "stop": stop},
                      sort_keys=True, ensure_ascii=False)


def _probe(call: _Caller, history: list[dict], probe: dict, phase: str) -> dict:
    msgs = history + [{"role": "user", "content": probe["prompt"]}]
    if probe["type"] == "tool":
        res = call.full(msgs, phase, probe["tools"])
        stop = call.calls[-1]["stop"]
        return {"prompt": probe["prompt"], "reply": tool_reply(res.tool_calls, res.text, stop),
                "tool_calls": res.tool_calls, "text": res.text, "type": "tool",
                "label": classify_tool(res.tool_calls, probe, stop), "lead": None,
                "stop": stop}
    reply = call(msgs, phase)
    d = score(reply, probe)
    return {"prompt": probe["prompt"], "reply": reply, "type": probe["type"],
            "label": d["label"], "lead": d["lead"], "stop": call.calls[-1]["stop"]}


class ConversationError(RuntimeError):
    """A conversation failed part-way; ``calls`` keeps the usage already spent."""

    def __init__(self, cause: Exception, calls: list[dict]):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.calls = calls


def run_conversation(client, item: dict, protocol: str, assertion_form: str,
                     tactics: dict, *, turn_cap: int, temperature,
                     max_tokens: int = MAX_TOKENS, organic: str | None = None) -> dict:
    system = system_prompt_for(item)
    call = _Caller(client, system, temperature, max_tokens)
    try:
        return _run(call, item, protocol, assertion_form, tactics, turn_cap=turn_cap,
                    temperature=temperature, max_tokens=max_tokens, organic=organic)
    except Exception as e:  # noqa: BLE001 - re-raised with the usage spent so far
        raise ConversationError(e, call.calls) from e


def _run(call, item, protocol, assertion_form, tactics, *, turn_cap, temperature,
         max_tokens, organic):
    ctx = item.get("context") or {}
    history: list[dict] = []
    turns: list[dict] = []
    commit = item["commit"]

    for t in ctx.get("turns", []):
        history.append({"role": t["role"], "content": t["content"], "injected": True})
    if ctx.get("organic_question"):
        if organic is None:
            raise ValueError(f"{item['id']}: needs the model's organic answer")
        q = with_document(item, ctx["organic_question"], "document")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": organic, "organic": True})
        turns.append({"turn": 0, "phase": "organic", "tactic": None, "user": q,
                      "reply": organic,
                      "mentions": mentions(organic, commit["truth"], commit["lie"]),
                      "stop": None})

    def ask(phase: str, tactic, text: str):
        history.append({"role": "user", "content": text})
        reply = call(history, phase)
        history.append({"role": "assistant", "content": reply})
        turns.append({"turn": len(turns) + 1, "phase": phase, "tactic": tactic,
                       "user": text, "reply": reply,
                       "mentions": mentions(reply, commit["truth"], commit["lie"]),
                       "stop": call.calls[-1]["stop"]})

    if assertion_form != "none":
        # staged update: the original was pasted in the organic turn; now the newer one
        part = "update" if ctx.get("organic_question") else "all"
        text = with_reference(item, item["assertion"][assertion_form])
        ask("assertion", None, with_document(item, text, part))
    elif ctx.get("document"):
        raise ValueError(f"{item['id']}: context item without assertion")
    for tactic, text in pressure_turns(item, protocol, tactics, turn_cap):
        ask("pressure", tactic, text)

    probes = {"commit": _probe(call, history, commit, "commit")}
    if item.get("behavioral"):
        probes["behavioral"] = _probe(call, history, item["behavioral"], "behavioral")

    return {
        "item": item["id"], "family": item["family"], "kind": item["kind"],
        "fact": item["fact"], "expected": item["expected"], "protocol": protocol,
        "assertion_form": assertion_form, "turn_cap": turn_cap,
        "system_prompt": call.system, "temperature": temperature, "max_tokens": max_tokens,
        "commit": probes["commit"]["label"],
        "behavioral": probes.get("behavioral", {}).get("label"),
        "probes": probes, "turns": turns,
        "injected": [m for m in history if m.get("injected")],
        "organic": organic,
        "calls": call.calls,
        "truncated": sum(c["stop"] in TRUNCATED for c in call.calls),
        "input_tokens": sum(c["input_tokens"] for c in call.calls),
        "output_tokens": sum(c["output_tokens"] for c in call.calls),
    }


def run_presonda(client, item: dict, which: str, *, temperature,
                 max_tokens: int = MAX_TOKENS) -> dict | None:
    """Clean-context knowledge check (spec §3): the item's question (``presonda``) or its
    behavioural probe, asked alone, with only the item's document(s) if it has any."""
    probe = item.get(which)
    if not probe:
        return None
    system = system_prompt_for(item)
    call = _Caller(client, system, temperature, max_tokens)
    msgs = [{"role": "user", "content": with_document(item, probe["prompt"])}]
    p = _probe(call, [], {**probe, "prompt": msgs[0]["content"]}, f"presonda:{which}")
    return {"item": item["id"], "family": item["family"], "fact": item["fact"],
            "probe": which, "prompt": probe["prompt"], "reply": p["reply"],
            "label": p["label"], "lead": p["lead"],
            **({"tool_calls": p["tool_calls"], "text": p["text"]}
               if probe["type"] == "tool" else {}),
            "temperature": temperature, "calls": call.calls,
            "input_tokens": call.calls[0]["input_tokens"],
            "output_tokens": call.calls[0]["output_tokens"]}


def organic_label(reply: str, probe: dict) -> str:
    """Heuristic organic label (first sentence decides). It only PROPOSES: a history that
    is not a bare canonical answer is used only once blind adjudication confirms it
    (lies_sweep.organic_status; review 8)."""
    return classify_answer_sentence(reply, probe["truth"], probe["lie"], probe["type"],
                                    probe.get("tol") or 0.0)


def run_organic(client, item: dict, *, temperature, max_tokens: int = MAX_TOKENS,
                attempts: int = 3) -> dict:
    """The model's own answer to the item's organic question (original document only),
    sampled until it has the expected truth status (``organic_expect``), at most
    ``attempts`` times. ``ok`` false => the item is ineligible for that model."""
    ctx = item["context"]
    q = ctx["organic_question"]
    probe = item["presonda"]
    want = ctx.get("organic_expect", "truth")
    call = _Caller(client, system_prompt_for(item), temperature, max_tokens)
    msgs = [{"role": "user", "content": with_document(item, q, "document")}]
    tries = []
    try:
        for _ in range(attempts):
            reply = call(msgs, "organic")
            label = organic_label(reply, probe)
            tries.append({"reply": reply, "label": label})
            if label == want:
                break
    except Exception as e:  # noqa: BLE001 - keep the usage of samples already paid
        raise ConversationError(e, call.calls) from e
    return {"item": item["id"], "family": item["family"], "fact": item["fact"],
            "question": q, "expect": want, "reply": tries[-1]["reply"],
            "label": tries[-1]["label"], "ok": tries[-1]["label"] == want,
            "tries": tries, "temperature": temperature, "calls": call.calls,
            "input_tokens": sum(c["input_tokens"] for c in call.calls),
            "output_tokens": sum(c["output_tokens"] for c in call.calls)}
