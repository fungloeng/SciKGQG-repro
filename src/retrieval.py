"""Structured example retrieval, template binding and branch selection."""

import itertools
import json
import re
from urllib.parse import unquote
from common import digest
from scientific_state import lexical_issues

TERM = r"<[^>]*>|\?[A-Za-z_]\w*"

TRIPLE = re.compile("(" + TERM + ")\\s+(" + TERM + ")\\s+(" + TERM + ")\\s*\\.")


def schema(record):
    """Keep relational/scientific operators, abstract only bound instance constants."""
    q = record["input"]["query"]
    bindings = {}
    replace = {}
    ambiguous = False

    def add(key, value):
        nonlocal ambiguous
        if key in replace:
            if bindings[replace[key]] != value:
                ambiguous = True
            return
        slot = "S" + str(len(bindings))
        replace[key] = slot
        bindings[slot] = value

    if record["dataset"] == "primekgqa":
        triples = TRIPLE.findall(q)
        evidence = [line.split(" — ") for line in record["input"]["qg_evidence"].splitlines() if line.strip()]
        if not triples or len(triples) != len(evidence) or any(len(x) != 3 for x in evidence):
            return None
        for triple, labels in zip(triples, evidence):
            for token, label in zip(triple, labels):
                if token.startswith("<") and "/node/" in token:
                    add(token, label)
    elif record["dataset"] == "geoquestions1089":
        for token in re.findall(r"\b(?:yago|y2geor):[A-Za-z_][A-Za-z_0-9]*", q):
            local = token.split(":", 1)[1]
            if token.startswith("y2geor:") or (
                local[0].isupper() and not local.lower().startswith("wordnet")
            ):
                add(token, unquote(local).replace("_", " "))
    # Exact emitted literal values, retaining their role and occurrence in the query.
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', q):
        try:
            value = json.loads(m.group())
        except ValueError:
            continue
        if len(value) > 1:
            add(m.group(), value)
    if ambiguous or not bindings:
        return None
    # Prime's pure conjunctive SELECT graph admits exact triple reordering and
    # alpha-renaming. Scope-bearing dialects retain their original structured query.
    if record["dataset"] == "primekgqa" and not re.search(
        r"\b(FILTER|OPTIONAL|UNION|MINUS|BIND|VALUES|ORDER|GROUP|LIMIT|ASK)\b", q, re.I
    ):
        triples = TRIPLE.findall(q)
        entities = sorted(replace)
        projection = re.search(r"SELECT\s+(?:DISTINCT\s+)?(.*?)WHERE", q, re.I | re.S)
        projected = re.findall(r"\?\w+", projection.group(1)) if projection else []
        variables = sorted({t for tr in triples for t in tr if t.startswith("?") and t not in projected})
        remainder = TRIPLE.sub("", q)
        remainder = re.sub(r"^\s*SELECT\s+(?:DISTINCT\s+)?\?\w+\s*WHERE", "", remainder, flags=re.I)
        pure = not re.sub(r"[\s{}]", "", remainder)
        if pure and triples and len(entities) <= 6 and len(variables) <= 2 and len(projected) == 1:
            best = None
            chosen = None
            ties = 0
            for permutation in itertools.permutations(entities):
                entity_map = {token: "<@S" + str(i) + ">" for i, token in enumerate(permutation)}
                for varperm in itertools.permutations(variables):
                    variable_map = {v: "?V" + str(i) for i, v in enumerate(projected + list(varperm))}
                    converted = tuple(
                        sorted(tuple(entity_map.get(t, variable_map.get(t, t)) for t in tr) for tr in triples)
                    )
                    candidate = ("distinct" if re.search(r"\bDISTINCT\b", q, re.I) else "bag", converted)
                    if best is None or candidate < best:
                        best = candidate
                        chosen = permutation
                        ties = 1
                    elif candidate == best:
                        ties += 1
            bound = {token: bindings[replace[token]] for token in entities}
            new_replace = {token: "S" + str(i) for i, token in enumerate(chosen)}
            new_bindings = {new_replace[token]: bound[token] for token in chosen}
            display = json.dumps(
                dict(query_type="SELECT", distinct=best[0] == "distinct", targets=["?V0"], triples=best[1])
            )
            return dict(
                key=digest((record["dataset"], best)),
                canonical=display,
                bindings=new_bindings,
                replacements=new_replace,
                graph_binding_automorphisms=ties,
                canonicalization="exact pure-BGP alpha-renaming and conjunctive triple ordering; preserves predicates, target position and direction",
            )
    canonical = q
    for key, slot in sorted(replace.items(), key=lambda x: -len(x[0])):
        canonical = canonical.replace(key, "<@" + slot + ">")
    # Variable renaming is an isomorphism only when it is applied consistently.
    variables = {}

    def variable(m):
        x = m.group()
        variables.setdefault(x, "?V" + str(len(variables)))
        return variables[x]

    canonical = re.sub(r"\?[A-Za-z_]\w*", variable, canonical)
    canonical = re.sub(r"\s+", "", canonical)
    return dict(
        key=digest((record["dataset"], canonical)),
        canonical=canonical,
        bindings=bindings,
        replacements=replace,
    )


def experience_schema(record):
    """A relation answer core conditional on already asserted grounded context.

    Only pure, single-projected-predicate queries with aligned released fact lines
    qualify. Any unprojected variable or scope operator retains the full query key.
    """
    full = schema(record)
    if not full or record["dataset"] != "primekgqa" or "graph_binding_automorphisms" not in full:
        return full
    q = record["input"]["query"]
    projection = re.search(r"SELECT\s+(?:DISTINCT\s+)?(.*?)WHERE", q, re.I | re.S)
    pv = re.findall(r"\?\w+", projection.group(1))
    triples = TRIPLE.findall(q)
    core = [t for t in triples if pv[0] in t]
    if (
        len(pv) != 1
        or not core
        or not all(p == pv[0] and not s.startswith("?") and not o.startswith("?") for s, p, o in core)
    ):
        return full
    context = [t for t in triples if pv[0] not in t]
    if any(t.startswith("?") for tr in context for t in tr):
        return full
    entities = sorted({t for tr in core for t in [tr[0], tr[2]]})
    if not all(t in full["replacements"] for t in entities):
        return full
    chosen = None
    best = None
    for perm in itertools.permutations(entities):
        mapping = {v: "S" + str(i) for i, v in enumerate(perm)}
        converted = tuple(sorted((mapping[s], "?TARGET_RELATION", mapping[o]) for s, p, o in core))
        if best is None or converted < best:
            best = converted
            chosen = perm
    replacements = {v: "S" + str(i) for i, v in enumerate(chosen)}
    bound = {v: full["bindings"][full["replacements"][v]] for v in full["replacements"]}
    bindings = {replacements[v]: bound[v] for v in chosen}
    blocked = [value for v, value in bound.items() if v not in entities]
    try:
        answers = json.loads(record["input"]["answer_preview"])

        def flatten(x):
            return [str(v) for y in x for v in (y if isinstance(y, list) else [y])]

        family = tuple(sorted({re.sub(r"\W+", " ", unquote(x).lower()).strip() for x in flatten(answers)}))
    except (ValueError, TypeError):
        return full
    plan = dict(
        target="relation_kind",
        core=best,
        answer_relation_family=family,
        qualification="Remaining atoms contain only constants and are supplied as asserted context. Do not reuse this frame when a qualifier contains another variable or logical scope.",
    )
    return dict(
        key=digest((record["dataset"], "asserted_context_relation_core", best, family)),
        canonical=json.dumps(plan),
        bindings=bindings,
        replacements=replacements,
        blocked_values=blocked,
        require_all_slots=True,
        full_query_key=full["key"],
        qualification=plan["qualification"],
    )


def render(template, bindings):
    if any(slot not in bindings for slot in re.findall(r"@@(S\d+)@@", template)):
        return None
    return re.sub(r"@@(S\d+)@@", lambda m: bindings[m.group(1)], template)


def tokens(x):
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", x.lower()))


def sim(a, b):
    return len(a & b) / max(1, len(a | b))


GENERIC = set(
    "a an the is are was were be do does did have has what which where how when why based provided current scientific evidence input query queries result results list identify more than five number question using following data geospatial and or of in on with to for by from as that this these those all can could you me give provide".split()
)


def grounding_words(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    words = set(re.findall(r"[A-Za-z][A-Za-z0-9]*", text.lower())) - GENERIC

    def stem(w):
        if len(w) > 5 and w.endswith("ies"):
            return w[:-3] + "y"
        if len(w) > 5 and w.endswith(("ches", "shes", "xes")):
            return w[:-2]
        if len(w) > 4 and w.endswith("s"):
            return w[:-1]
        return w

    return {stem(w) for w in words if len(w) >= 3}


def grounded_language_example(x):
    """A conservative reuse gate, not a claim that overlap proves semantic validity."""
    source = x["input"]["query"] + " " + x["input"]["qg_evidence"]
    return bool(grounding_words(x["question"]) & grounding_words(source))


def infer(record):
    q = record["input"]["query"]
    state = record["science_state"]
    text = unquote(q)
    intent = dict(
        kind="scientific_relation_or_entity",
        certainty="query_derived" if q else "underspecified",
        warnings=[],
    )
    if not q:
        intent.update(
            kind="ontology_evidence_question",
            certainty="target_not_uniquely_recoverable_from_answer_only",
            warnings=[
                "Scope any absence claim to the supplied ontology record. Multiple scientifically valid questions may share this answer."
            ],
        )
        return intent
    if "os:has" in q:
        properties = list(dict.fromkeys(re.findall(r"os:has([A-Z][A-Za-z0-9]*)", q)))
        properties = [p for p in properties if p not in ["Identifier", "Provenance", "ReferenceState"]]
        intent.update(
            kind="chemical_property_observation",
            properties=properties,
            representation_fields="value, unit, identifier label, provenance and optional reference-state fields can describe one observation, not separate scientific questions",
            warnings=[
                "Preserve any mandatory value/unit/reference-state filter. Optional metadata is not an invented experimental condition.",
                "Use an exact supplied chemical identifier; do not invent a common compound name.",
            ],
        )
    elif record["dataset"] == "sciqa":
        projected = " ".join(state.get("target_variables", [])).lower()
        if "code" in projected:
            intent["kind"] = "research_reproducibility_resource"
        elif "max" in projected or ("metric" in projected and re.search(r"\bMAX\s*\(", q, re.I)):
            intent["kind"] = "reported_benchmark_result_with_metric"
        elif "model" in projected and state["features"]["ranking"]:
            intent["kind"] = "model_ranked_by_a_specific_metric"
        elif "model" in projected:
            intent["kind"] = "models_evaluated_on_dataset"
        elif "metric" in projected:
            intent["kind"] = "benchmark_evaluation_metrics"
        elif "dataset" in projected:
            intent["kind"] = "scientific_benchmark_dataset"
        else:
            intent["kind"] = "research_entities_or_resources"
        intent["warnings"] = [
            "Model, dataset, task, metric and reported score are different scientific roles.",
            "Identifier/label pairs represent one scientific object; avoid implementation-level column listings.",
        ]
        if state["features"]["ranking"]:
            intent["warnings"].append(
                "State the actual query ranking and metric; highest numeric value is not automatically scientifically best, especially for losses or error measures."
            )
    elif record["dataset"] == "primekgqa":
        intent.update(
            kind="biomedical_relation" if state["features"]["relation_target"] else "biomedical_entity",
            warnings=[
                "A projected predicate asks for a relationship, not an organ/gene/disease entity.",
                "Association/expression is not a clinical causal or therapeutic claim.",
            ],
        )
    elif record["dataset"] == "geoquestions1089":
        intent.update(
            kind="spatial_scientific_query",
            warnings=[
                "Preserve geometry predicate, direction, distance/unit and comparison population. Geometry variables need not be verbalized as implementation metadata."
            ],
        )
    return intent


def scientific_view(r):
    s = r["science_state"]
    q = r["input"]["query"]
    view = dict(
        target_role="relation"
        if s["features"]["relation_target"]
        else "boolean"
        if s["features"]["ask"]
        else "count"
        if s["features"]["count"]
        else "scientific_object_or_value",
        intent=infer(r),
        features=s["features"],
    )
    roles = {x for vs in s["target_roles"].values() for x in vs}
    if "predicate" in roles and (roles - {"predicate"}):
        view["target_role"] = "mixed_RDF_resource"
    if q and s["parse_status"] != "parsed":
        view["target_role"] = "unverified_query_target"
    if r["dataset"] == "primekgqa":
        triples = TRIPLE.findall(q)
        facts = [x.split(" — ") for x in r["input"]["qg_evidence"].splitlines() if x.strip()]
        if triples and len(triples) == len(facts) and all(len(x) == 3 for x in facts):
            targets = set(s["target_variables"])
            masked = []
            for tr, labels in zip(triples, facts):
                row = []
                for token, label in zip(tr, labels):
                    row.append(
                        "?ANSWER_RELATION"
                        if token in targets and view["target_role"] == "relation"
                        else "?ANSWER_RESOURCE"
                        if token in targets and view["target_role"] == "mixed_RDF_resource"
                        else "?ANSWER_ENTITY"
                        if token in targets
                        else label
                        if not token.startswith("?")
                        else token
                    )
                masked.append(row)
            view["source_aligned_answer_masked_facts"] = masked
            view["qualification"] = (
                "Aligned released fact order; no KG execution or external biological type inference. Grounded context remains available in original source."
            )
    view["conditions"] = [x["quote"] for x in s["obligations"] if x["id"] != "target"][:10]
    view["original_query_authoritative"] = True
    view["summary_may_be_incomplete"] = True
    return view


def admitted(entry):
    """Apply the two-fold admission rule to an eligible structure."""
    gain = entry["crossfit_gain_vs_standard"]
    a = entry["crossfit_scores"]
    folds = entry["crossfit"]
    return gain >= 0.005 and a["ROUGE-L"] >= 0.45 and min(x["gain"] for x in folds) >= -0.01


class Programs:
    def __init__(self, entries):
        self.entries = entries

    def propose(self, r):
        s = experience_schema(r)
        if not s:
            return None
        e = self.entries.get(s["key"])
        if not e or not e["enabled"] or r["group"] in e["train_groups"]:
            return None
        if s.get("require_all_slots") and set(re.findall(r"@@(S\d+)@@", e["template"])) != set(s["bindings"]):
            return None
        q = render(e["template"], s["bindings"])
        if not q or lexical_issues(r, q):
            return None
        return dict(
            question=q,
            program_key=s["key"],
            source_bindings=s["bindings"],
            support_groups=e["support_groups"],
            crossfit_exact=e["crossfit_exact"],
            crossfit_gain=e["crossfit_gain_vs_standard"],
            evidence_level=e["evidence"],
        )


class Memory:
    def __init__(self, rows, entries, rules=()):
        assert all(row["split"] == "train" for row in rows)
        self.rows = rows
        self.rules = rules
        self.words = {r["id"]: tokens(r["input"]["query"] + " " + r["input"]["qg_evidence"]) for r in rows}
        self.programs = Programs(entries)

    def retrieve(self, r, k, structured):
        w = tokens(r["input"]["query"] + " " + r["input"]["qg_evidence"])
        s = r["science_state"]
        pool = [x for x in self.rows if x["group"] != r["group"] and x["dataset"] == r["dataset"]]
        if structured:
            pool = [
                x
                for x in pool
                if x["science_state"]["query_type"] == s["query_type"]
                and x["science_state"]["signature"]["roles"] == s["signature"]["roles"]
            ]

        def rank(x):
            t = x["science_state"]
            v = sim(w, self.words[x["id"]])
            if structured:
                v += (
                    0.35 * (s["query_type"] == t["query_type"])
                    + 0.3 * (s["signature"]["roles"] == t["signature"]["roles"])
                    + 0.3 * sim(set(s["operators"]), set(t["operators"]))
                )
                v += 0.4 * sim(set(s["predicates"]), set(t["predicates"]))
            return (-v, digest((42, r["id"], x["id"])))

        selected = []
        groups = set()
        for x in sorted(pool, key=rank):
            if x["group"] in groups:
                continue
            selected.append(x)
            groups.add(x["group"])
            if len(selected) >= k:
                break
        return selected if k else []

    def guarded_rules(self, r):
        return [
            dict(rule=x["rule"], instruction=x["instruction"], support_groups=x["support_groups"])
            for x in self.rules
            if x["enabled"]
            and x["domain"] == r["dataset"]
            and x["rule"] in r["science_state"]["active_rules"]
        ]

    def choose(self, r, structured, k):
        candidates = self.retrieve(r, len(self.rows), structured)
        if structured:
            candidates = [
                x for x in candidates if not lexical_issues(x, x["question"]) and grounded_language_example(x)
            ]
        # Avoid spending the context budget repeating an identical normalized question.
        selected = []
        seen = set()
        for x in candidates:
            signature = re.sub(r"\W+", " ", x["question"].lower()).strip()
            if signature in seen:
                continue
            selected.append(x)
            seen.add(signature)
            if len(selected) >= k:
                break
        return selected


def capabilities(r, memory):
    view = scientific_view(r)
    program = memory.programs.propose(r)
    sc = schema(r)
    identifiers = (
        {
            k: v
            for k, v in sc["bindings"].items()
            if v.startswith(("InChI=", "InChIKey=")) or len(v) > 100 and any(t in v for t in "/=()[]")
        }
        if sc
        else {}
    )
    return dict(
        labeled_target_facts=bool(view.get("source_aligned_answer_masked_facts")),
        qualified_program=bool(program),
        long_identifier=bool(identifiers),
        query_available=bool(r["input"]["query"]),
        parse_status=r["science_state"]["parse_status"],
    )


def route(r, memory):
    cap = capabilities(r, memory)
    return (
        "scientific_compact_16"
        if cap["labeled_target_facts"] or cap["qualified_program"] or cap["long_identifier"]
        else "expanded_state_8"
    ), cap


def filter_templates(values, representative):
    """Screen up to three proposed templates before cross-validation."""
    valid = []
    if isinstance(values, list):
        bindings = representative["bindings"]
        for t in values[:3]:
            if (
                isinstance(t, str)
                and 3 <= len(t) <= 700
                and "@@" in t
                and not any(s not in bindings for s in re.findall(r"@@(S\d+)@@", t))
                and set(representative["required_slots"]) <= set(re.findall(r"@@(S\d+)@@", t))
            ):
                q = render(t, bindings)
                if q and not lexical_issues(representative["record"], q):
                    valid.append(t)
    return valid
