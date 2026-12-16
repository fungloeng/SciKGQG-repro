"""Typed checks on chemical properties and ontology annotations."""

import json
import re

OBO_FIELDS = {
    "namespace": "namespace",
    "alt_id": "alternative identifier",
    "replaced_by": "replacement term",
    "name": "name",
    "id": "identifier",
}


def flat_answer(source):
    try:
        a = json.loads(source["answer_preview"])
    except (ValueError, TypeError):
        return None
    while isinstance(a, list) and len(a) == 1:
        a = a[0]
    if not isinstance(a, str):
        return None
    options = {
        m.group(1): m.group(2)
        for s in source.get("options", [])
        if (m := re.fullmatch(r"([A-Z])[.)]\s*(.+)", s))
    }
    return options.get(a, a)


def compile_goal(r):
    src = r["input"]
    q = src["query"]
    e = src["qg_evidence"]
    if q:
        if not re.search(r"\bos:Species\b", q) or re.search(
            r"\b(FILTER|COUNT|GROUP|ORDER|LIMIT|UNION|MINUS|BIND)\b", q, re.I
        ):
            return None
        props = list(
            dict.fromkeys(
                x
                for x in re.findall(r"os:has([A-Z][A-Za-z0-9]*)", q)
                if x not in ["Identifier", "Provenance", "ReferenceState"]
            )
        )
        if len(props) != 1:
            return None
        try:
            bindings = json.loads(e.removeprefix("Published query bindings: "))
        except (ValueError, TypeError):
            return None
        subject = bindings.get("species")
        if not isinstance(subject, str) or subject not in q:
            return None
        if len(bindings) != 1:
            return None
        field = props[0]
        label = re.sub(r"([a-z])([A-Z])", r"\1 \2", field)
        return dict(
            kind="property",
            field=field,
            label=label,
            subject=subject,
            subject_id="E0",
            qualifiers=[],
            source_kind="chemical_observation",
            intent="source_query_projection",
            quote="os:has" + field,
        )
    if "[Term]" not in e:
        return None
    a = flat_answer(src)
    if a is None:
        return None
    fields = {}
    for line in e.splitlines():
        m = re.match(r"^([a-z][a-z0-9_]*):\s*(.*)", line)
        if m:
            fields.setdefault(m.group(1), []).append(m.group(2))
    if len(fields.get("id", [])) != 1 or len(fields.get("name", [])) != 1:
        return None
    if a.lower() in ["true", "false"]:
        # An explicit field is required; absence of is_obsolete is not treated as false.
        if fields.get("is_obsolete") != [a.lower()]:
            return None
        field = "is_obsolete"
        kind = "boolean"
        label = "obsolete"
    else:
        hits = []
        for key in OBO_FIELDS:
            if a in fields.get(key, []):
                hits.append(key)
        if len(hits) != 1:
            return None
        field = hits[0]
        kind = "annotation"
        label = OBO_FIELDS[field]
    subject = fields["name"][0] if field == "id" else fields["id"][0]
    return dict(
        kind=kind,
        field=field,
        label=label,
        subject=subject,
        subject_id="E0",
        qualifiers=[],
        source_kind="ontology_record",
        intent="one_source_supported_goal_not_unique_author_intent",
        quote=field + ": " + fields[field][0],
    )


def restore(question, goal):
    if question.count("[[E0]]") != 1 or re.findall(r"\[\[E\d+\]\]", question) != ["[[E0]]"]:
        return None
    return question.replace("[[E0]]", goal["subject"])


def dictionary(rows):
    fields = dict(OBO_FIELDS, is_obsolete="obsolete")
    for r in rows:
        g = compile_goal(r)
        if g:
            fields[g["field"]] = g["label"]
    for f in ["MeltingPoint", "BoilingPoint", "MolecularWeight", "LogP"]:
        fields.setdefault(f, re.sub(r"([a-z])([A-Z])", r"\1 \2", f))
    return fields


def valid(p, q, fields):
    if set(p) != {"kind", "field", "subjects", "negated", "qualifiers"}:
        return False
    if (
        not isinstance(p["field"], str)
        or p["kind"] not in ["value", "boolean", "unit"]
        or p["field"] not in fields
    ):
        return False
    aliases = {
        "replaced_by": ["replacement term", "replaces", "replaced by"],
        "alt_id": ["alternative identifier", "alternate identifier", "alternative id", "alternate id"],
        "is_obsolete": ["obsolete"],
    }
    normalize = lambda x: " ".join(re.findall(r"[a-z0-9]+", x.lower()))
    text = " " + normalize(q) + " "
    labels = aliases.get(p["field"], [fields[p["field"]], p["field"]])
    if not any(" " + normalize(label) + " " in text for label in labels):
        return False
    if p["field"] == "id" and any(" " + a + " " in text for a in aliases["alt_id"]):
        return False
    if not isinstance(p["negated"], bool) or not isinstance(p["subjects"], list) or not p["subjects"]:
        return False
    if not all(isinstance(x, str) for x in p["subjects"]):
        return False
    if len(set(p["subjects"])) != len(p["subjects"]) or any(
        s not in ["E0", "E1"] or "[[" + s + "]]" not in q for s in p["subjects"]
    ):
        return False
    if set(p["subjects"]) != set(re.findall(r"\[\[(E\d+)\]\]", q)):
        return False
    if not isinstance(p["qualifiers"], list) or any(
        not isinstance(x, str) or not x or x not in q for x in p["qualifiers"]
    ):
        return False
    return True


def worlds(goal, program):
    fields = sorted({goal["field"], program["field"], "OtherField"})
    out = []
    for number in [0, 1, 2]:
        graph = {}
        for i, field in enumerate(fields):
            for j, subject in enumerate(["E0", "E1"]):
                value = (
                    bool((number + j) % 2)
                    if field == "is_obsolete"
                    else ("same" if number == 0 else "value_" + str(number) + "_" + str(i) + "_" + str(j))
                )
                graph[(subject, field)] = dict(value=value, unit="unit_" + str(i) + "_" + str(j))
        out.append(graph)
    return out


def execute(p, graph):
    if p["qualifiers"] or len(p["subjects"]) != 1:
        return None
    item = graph.get((p["subjects"][0], p["field"]))
    if item is None:
        return None
    value = item["unit"] if p["kind"] == "unit" else item["value"]
    if p["kind"] == "boolean":
        if not isinstance(value, bool):
            return None
        value = not value if p["negated"] else value
    elif p["negated"]:
        return None
    return (type(value).__name__, str(value))


def normalize(p):
    p = dict(p)
    if p.get("kind") in ["property", "annotation"]:
        p["kind"] = "value"
    if isinstance(p.get("subjects"), list):
        p["subjects"] = [
            x[2:-2] if isinstance(x, str) and re.fullmatch(r"\[\[E\d+\]\]", x) else x for x in p["subjects"]
        ]
    return p


def verify(q, p, goal, fields):
    p = normalize(p)
    if not valid(p, q, fields) or p["qualifiers"]:
        return dict(accepted=False, status="unsupported_or_ungrounded_interpretation")
    expected = dict(
        kind="value" if goal["kind"] in ["property", "annotation"] else goal["kind"],
        field=goal["field"],
        subjects=["E0"],
        negated=False,
        qualifiers=[],
    )
    signatures = [dict(expected=execute(expected, g), observed=execute(p, g)) for g in worlds(goal, p)]
    equal = all(s["expected"] is not None and s["expected"] == s["observed"] for s in signatures)
    accepted = (
        equal
        and p["kind"] == expected["kind"]
        and p["field"] == expected["field"]
        and p["subjects"] == ["E0"]
        and p["negated"] is False
    )
    return dict(
        accepted=accepted,
        status="synthetic_target_program_agreement" if accepted else "typed_target_program_disagreement",
        signatures=signatures,
        scope="Finite synthetic records; parser validity remains empirical, not a free-English proof or actual KG answer check",
    )


def select(r, q, p, fields):
    """Check a masked candidate and return the retained question."""
    g = compile_goal(r)
    if g is None:
        return r["incumbent"], False
    check = verify(q, p, g, fields)
    candidate = restore(q, g)
    answer = flat_answer(r["input"])
    leak = bool(
        candidate
        and g["kind"] == "annotation"
        and answer
        and re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", candidate, re.I)
    )
    accept = check["accepted"] and bool(candidate) and not leak and q.endswith("?") and q.count("?") == 1
    return (candidate if accept else r["incumbent"]), accept
