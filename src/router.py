"""Candidate selection from a decoded readback and a pairwise judgment."""

import re
from retrieval import scientific_view, experience_schema, render
from scientific_state import lexical_issues


class Candidates:
    def __init__(self, entries):
        self.entries = entries

    def program(self, r):
        s = experience_schema(r)
        e = self.entries.get(s["key"]) if s else None
        if not e or not e["enabled"] or r["group"] in e["train_groups"]:
            return None
        if s.get("require_all_slots") and set(re.findall(r"@@(S\d+)@@", e["template"])) != set(s["bindings"]):
            return None
        q = render(e["template"], s["bindings"])
        if not q or lexical_issues(r, q):
            return None
        return dict(
            question=q,
            key=s["key"],
            train_support=e["support_groups"],
            crossfit_gain=e["crossfit_gain_vs_standard"],
            bindings=s["bindings"],
        )

    def route(self, r):
        p = self.program(r)
        if p:
            return "qualified_program", p
        # A source capability, not a test-score lookup by dataset.
        if scientific_view(r).get("source_aligned_answer_masked_facts"):
            return "aligned_target", None
        return "incumbent", None


def valid_readback(q, p):
    if set(p) != {"target_kind", "target_quote", "condition_quotes", "entity_quotes", "ambiguous"}:
        return False
    if (
        p["target_kind"] not in ["entity", "property", "relation", "boolean", "count"]
        or p["ambiguous"] is not False
    ):
        return False
    if not isinstance(p["target_quote"], str) or not p["target_quote"].strip() or p["target_quote"] not in q:
        return False
    for key in ["condition_quotes", "entity_quotes"]:
        if not isinstance(p[key], list) or not all(
            isinstance(x, str) and x.strip() and x in q for x in p[key]
        ):
            return False
    return True


def semantic_guard(r, q, p):
    if not valid_readback(q, p) or not q.endswith("?") or q.count("?") != 1:
        return False
    f = r["science_state"]["features"]
    kind = p["target_kind"]
    # Only directly licensed target categories. Unclassified properties/entities remain LM reviewed.
    if f["ask"] and kind != "boolean":
        return False
    if f["relation_target"] and kind != "relation":
        return False
    head = re.split(r"\bWHERE\b", r["input"]["query"], flags=re.I)[0]
    if re.search(r"\bCOUNT\s*\(", head, re.I) and kind != "count":
        return False
    return not (set(lexical_issues(r, q)) - set(lexical_issues(r, r["incumbent"])))


def accept(r, route, q, p, j):
    safe = semantic_guard(r, q, p)
    if route == "qualified_program":
        return (
            safe
            and j.get("B_valid") is True
            and j.get("uncertain") is False
            and j.get("choice") in ["B", "equal"]
        )
    if route == "aligned_target":
        equal_shorter = j.get("choice") == "equal" and len(q.split()) < len(r["incumbent"].split())
        return (
            safe
            and j.get("B_valid") is True
            and j.get("uncertain") is False
            and (j.get("choice") == "B" or equal_shorter)
        )
    return False


def adaptive_review(r, branch, first, compact, review):
    """Replay the adaptive decision on decoded, unmasked drafts."""
    from agent import decide

    if branch == "expanded_state_8":
        if not lexical_issues(r, first):
            return first, None, 1
        draft, calls = compact, 2
    elif branch == "scientific_compact_16":
        draft, calls = first, 1
    else:
        raise ValueError(branch)
    result, audit = draft, None
    if lexical_issues(r, draft):
        result, audit = decide(r, draft, review, scientific=True)
        calls += 1
    if branch == "expanded_state_8" and len(lexical_issues(r, result)) >= len(lexical_issues(r, first)):
        result = first
    return result, audit, calls
