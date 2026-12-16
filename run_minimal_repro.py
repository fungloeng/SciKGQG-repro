#!/usr/bin/env python3
"""Replay SciKGQG decisions with the deterministic source implementation."""

import json
from pathlib import Path
import sys

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or later is required.")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))

import biomedical
import external
import retrieval
import router
from agent import decide, review_messages
from common import digest
from engine import parse, question
from scientific_state import build, lexical_issues, mutation


def load_case(name):
    return json.loads((ROOT / "examples" / f"{name}.json").read_text(encoding="utf-8"))


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def require(condition, message):
    if not condition:
        raise SystemExit(f"FAIL | {message}")


def replay_scicite():
    case = load_case("sciqa_AQ0366")
    record = case["record"]
    require(record["id"] == "sciqa:AQ0366", "Unexpected SciCite example record")
    state = build(record)
    expected = case["expected_science_state"]
    require(set(state) == set(expected) and len(expected) == 12, "SciCite example field set")
    print(f"[1/6] SciCite example | {record['id']}")
    for key, value in expected.items():
        require(dump(state[key]) == dump(value), f"SciCite example value or type: {key}")
        print(f"  MATCH {key} = {dump(state[key])}")
    print("  PASS | 12/12 fields match frozen SciCite example.")


def replay_rejection():
    case = load_case("decide_rejection")
    record = case["record"]
    record["science_state"] = build(record)
    require(record["science_state"] == case["expected_science_state"], "Review input state")
    draft = case["draft"]
    raw = case["review_raw"]
    messages = review_messages(record, draft, scientific=True)
    require(
        digest(messages) == case["message_sha256"],
        "Reconstructed review messages differ from archived messages",
    )
    retained, review = decide(record, draft, raw, scientific=True)
    candidate = question(raw)
    require(bool(candidate) and candidate != draft, "Archived response has no distinct candidate")
    require(review == case["expected_review"], "Review decision differs from archived decision")
    require(
        review["accepted"] is False and retained == draft == case["expected_retained_question"],
        "Original draft was not retained",
    )

    before = set(lexical_issues(record, draft))
    after = set(lexical_issues(record, candidate))
    require(
        before == set(review["lexical_before"]) and after == set(review["lexical_after"]),
        "Lexical warnings differ from adjudicator trace",
    )
    control = review["control"]
    raw_control = parse(raw).get("control_violates")
    print(f"[2/6] Separate confirmation run | {record['id']}")
    print("  Original: " + draft)
    print("  Proposed: " + candidate)
    for issue in review["issues"]:
        source = issue["source"]
        quote = issue["quote"]
        print(f"  Issue: {issue['rule']} | source={source} | exact quote={quote in record['input'][source]}")
    print(f"  Lexical warnings before: {dump(sorted(before))}")
    print(f"  Lexical warnings after:  {dump(sorted(after))}")
    print(f"  Newly introduced warnings: {dump(sorted(after - before))}")
    print(f"  Controlled negative: {control['question']}")
    print(f"  Control source quote: {control['source_quote']}")
    print(f"  Review control_violates={dump(raw_control)} | control_pass={dump(review['control_pass'])}")
    print(f"  Rejection reason: {review['reason']} (controlled negative failed)")
    print("  Retained: " + retained)
    print("  PASS | accepted=false, original retained.")


def prepare(record, group=0):
    record["group"] = group
    record["science_state"] = build(record)
    return record


def replay_template(case):
    r = prepare(load_case("sciqa_AQ0366")["record"])
    bank = []
    for item in case["training"]:
        source = item["source"]
        row = dict(id=item["id"], dataset="sciqa", split="train", input=source, question=item["question"])
        bank.append(prepare(row, item["group"]))

    template = case["template"]
    require(retrieval.admitted(template) == template["enabled"], "Two-fold template admission")
    entries = {template["key"]: template}
    memory = retrieval.Memory(bank, entries)
    schema = retrieval.experience_schema(r)
    example = dict(record=r, bindings=schema["bindings"], required_slots=list(schema["bindings"]))
    templates = retrieval.filter_templates([template["template"], "List @@S9@@?"], example)
    require(templates == [template["template"]], "Slot validation")
    selected = memory.choose(r, structured=True, k=16)
    require([x["id"] for x in selected] == case["expected_ids"], "Retrieval order")
    same_group = dict(r, group=bank[0]["group"])
    require(not memory.programs.propose(same_group), "Training group overlap")

    branch, _ = retrieval.route(r, memory)
    require(branch == "scientific_compact_16", "Compact branch")
    draft, audit, calls = router.adaptive_review(r, branch, case["draft"], None, None)
    require(calls == 1 and audit is None, "Unexpected review")
    r["incumbent"] = draft
    route, proposal = router.Candidates(entries).route(r)
    require(route == "qualified_program" and proposal["question"] == draft, "Template binding")
    allowed = router.accept(r, route, proposal["question"], case["readback"], case["judge"])
    require(allowed, "Template acceptance")
    count = prepare(
        dict(r, input=dict(r["input"], query="SELECT (COUNT(?paper) AS ?n) WHERE { ?paper ?p ?o }"))
    )
    require(
        not router.semantic_guard(count, draft, dict(case["readback"], target_kind="entity")), "Missing count"
    )
    print("  PASS | SciQA: retrieval order, group exclusion and template acceptance")
    print("  Retained:", draft)


def replay_geography(case):
    r = prepare(case["record"])
    branch, _ = retrieval.route(r, retrieval.Memory([], {}))
    require(branch == "expanded_state_8", "Expanded branch")
    retained, audit, calls = router.adaptive_review(
        r, branch, case["first"], case["compact"], dump(case["review"])
    )
    require(calls == 3 and retained == case["retained"], "Fallback or retained question")
    control = mutation(r, case["compact"])
    require(control["kind"] == "comparison" and case["review"]["control_violates"] is True, "Ranking control")
    require(audit["reason"] == "unchanged", "Unchanged compact draft")
    print("  PASS | GeoQuestions: expanded draft, compact fallback and ranking control")


def replay_biomedical(case):
    r = prepare(case["record"])
    r["incumbent"] = case["incumbent"]
    route, _ = router.Candidates({}).route(r)
    require(route == "aligned_target", "Aligned branch")
    accepted = router.accept(r, route, case["candidate"], case["readback"], case["judge"])
    require(case["judge"]["choice"] == "B" and not accepted, "Ambiguous readback must veto B")
    goal = biomedical.compile_goal(r)
    names = sorted({v for triple in goal["triples"] for v in triple[::2] if not v.startswith("?")})
    program = biomedical.parse_question(case["final"], names)
    require(biomedical.verify(case["final"], program, goal), "Directed relation match")
    reverse = dict(program, triples=[triple[::-1] for triple in program["triples"]])
    require(not biomedical.verify(case["final"], reverse, goal), "Reversed relation")
    print("  PASS | PrimeKGQA: ambiguous readback rejected and directed triples checked")


def replay_fields(case):
    r = dict(case["record"], incumbent="")
    fields = external.dictionary([r])
    question, accepted = external.select(r, case["masked_question"], case["program"], fields)
    require(accepted and question == case["question"], "Ontology annotation")

    goal = dict(kind="property", field="MeltingPoint")
    candidate = dict(kind="value", field="BoilingPoint", subjects=["E0"], negated=False, qualifiers=[])
    check = external.verify("What is the boiling point of [[E0]]?", candidate, goal, fields)
    matched = external.verify(
        "What is the melting point of [[E0]]?", dict(candidate, field="MeltingPoint"), goal, fields
    )
    require(matched["accepted"], "Matching chemical field")
    equal = [x["expected"] == x["observed"] for x in check["signatures"]]
    require(equal == [True, False, False] and not check["accepted"], "Field substitution")
    print("  PASS | GoKG: namespace restored. Chemical control: field mismatch rejected.")


def main():
    replay_scicite()
    replay_rejection()
    cases = load_case("checks")
    for i, (name, replay) in enumerate(
        [
            ("sciqa", replay_template),
            ("geography", replay_geography),
            ("biomedical", replay_biomedical),
            ("ontology", replay_fields),
        ],
        start=3,
    ):
        print(f"[{i}/6] {name}")
        replay(cases[name])
    print("PASS | GPU: 0 | LLM calls: 0")


if __name__ == "__main__":
    main()
