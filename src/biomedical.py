"""Directed triples for the supported single-target biomedical queries."""

import collections
import re
from urllib.parse import unquote
from retrieval import TRIPLE


def compile_view(row):
    if row["dataset"] != "primekgqa" or row["science_state"]["parse_status"] != "parsed":
        return None
    q = row["input"]["query"]
    if re.search(
        r"\b(OPTIONAL|UNION|MINUS|FILTER|BIND|SERVICE|VALUES|GROUP|ORDER|LIMIT|OFFSET|COUNT|ASK)\b", q, re.I
    ):
        return None
    # Only the released SELECT DISTINCT simple conjunction format is admitted.
    if not re.fullmatch(r"\s*SELECT\s+(?:DISTINCT\s+)?(?:\?\w+\s*)+WHERE\s*\{+.*\}+\s*", q, re.I | re.S):
        return None
    triples = TRIPLE.findall(q)
    facts = [x.split(" — ") for x in row["input"]["qg_evidence"].splitlines() if x.strip()]
    if not triples or len(triples) != len(facts) or any(len(x) != 3 for x in facts):
        return None
    body = q[q.index("{") :]
    residual = TRIPLE.sub("", body)
    if re.sub(r"[\s{}.]+", "", residual):
        return None
    mapping = collections.defaultdict(set)
    for triple, labels in zip(triples, facts):
        for token, label in zip(triple, labels):
            mapping[token].add(label.strip())
    if any(len(labels) != 1 for labels in mapping.values()):
        return None
    targets = row["science_state"]["target_variables"]
    if not targets or any(t not in mapping for t in targets):
        return None
    cleanfacts = [
        " — ".join(token if token.startswith("?") else label.strip() for token, label in zip(triple, labels))
        for triple, labels in zip(triples, facts)
    ]
    constants = sorted(
        {
            next(iter(mapping[token]))
            for triple in triples
            for token in [triple[0], triple[2]]
            if not token.startswith("?")
        }
    )
    answers = sorted({next(iter(mapping[t])) for t in targets if all(triple[1] != t for triple in triples)})
    return dict(
        source=dict(query=q, qg_evidence="\n".join(cleanfacts), answer_preview="", options=[]),
        targets=targets,
        triples=triples,
        required_node_labels=constants,
        answer_only_labels=[x for x in answers if x.casefold() not in {c.casefold() for c in constants}],
        qualification="Released triple/fact order alignment with consistent labels. All original query text and triple constraints retained; answer bindings omitted from the language-model source view. Not KG execution.",
    )


def parse_question(question, names):
    text = " ".join(question.casefold().split())
    if "@" in text or not text.endswith("?") or text.count("?") != 1:
        return None
    if len({n.casefold() for n in names}) != len(names):
        return None
    labels = {f"@{i}": name for i, name in enumerate(names)}
    for i, name in sorted(enumerate(names), key=lambda x: len(x[1]), reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", f"@{i}", text)
    text = text[:-1]
    triples = []
    var = "?answer"

    def refs(body):
        if not re.fullmatch(r"@\d+(?:(?:, |,? and )@\d+)*", body):
            return None
        found = re.findall(r"@\d+", body)
        return [labels[x] for x in found] if all(x in labels for x in found) else None

    verbs = [
        (r"interacts with (?:both )?", "interacts with", False),
        (r"is interacted with by (?:both )?", "interacts with", True),
        (r"is associated with (?:both )?", "associated with", False),
        (r"presents the expression of (?:both )?", "expression present", False),
        (r"whose expression is presented by (?:both )?", "expression present", True),
        (r"is in a protein-protein interaction with (?:both )?", "ppi", False),
    ]

    def clause(subject, body):
        for pattern, predicate, reverse in verbs:
            m = re.fullmatch(pattern + r"(.+)", body)
            if m:
                objects = refs(m[1])
                if objects is None:
                    return False
                triples.extend(
                    [[obj, predicate, subject] if reverse else [subject, predicate, obj] for obj in objects]
                )
                return True
        return False

    def clauses(body, subject=None):
        look = (
            r"(?=@\d+ (?:interacts |is |presents |whose ))"
            if subject is None
            else r"(?=(?:interacts |is |presents |whose ))"
        )
        chunks = re.split(r"(?:, (?:and )?| and )" + look, body)
        for chunk in chunks:
            if subject is None:
                m = re.fullmatch(r"(@\d+) (.+)", chunk)
                if not m or m[1] not in labels or not clause(labels[m[1]], m[2]):
                    return False
            elif not clause(subject, chunk):
                return False
        return True

    m = re.fullmatch(r"(?:which|what) entity (?!does )(.+)", text)
    if m:
        if not clauses(m[1], var):
            return None
    else:
        m = re.fullmatch(r"(?:which|what) entity does (@\d+) interact with", text)
        # This alternative must be checked independently of the generic entity head.
        if m and m[1] in labels:
            triples = [[labels[m[1]], "interacts with", var]]
        else:
            m = re.fullmatch(r"of (?:which|what) entity does (@\d+) present the expression", text)
            if m and m[1] in labels:
                triples = [[labels[m[1]], "expression present", var]]
            else:
                m = re.fullmatch(r"which (single common relation|relation) holds (.+)", text)
                if not m:
                    return None
                pieces = m[2].split(", given that ")
                if len(pieces) > 2:
                    return None
                pairs = pieces[0]
                if not re.fullmatch(r"from @\d+ to @\d+(?:(?:, |,? and )from @\d+ to @\d+)*", pairs):
                    return None
                edges = re.findall(r"from (@\d+) to (@\d+)", pairs)
                if m[1] == "relation" and len(edges) != 1:
                    return None
                for a, b in edges:
                    if a not in labels or b not in labels:
                        return None
                    triples.append([labels[a], var, labels[b]])
                if len(pieces) == 2 and not clauses(pieces[1]):
                    return None
    return dict(
        target=var, triples=triples, unsupported=False, type_restrictions=[], negated=False, disjunction=False
    )


PREFIX = "<https://zitniklab.hms.harvard.edu/projects/PrimeKG/vocab/"

KEYS = {"target", "triples", "unsupported", "type_restrictions", "negated", "disjunction"}


def compile_goal(row):
    v = compile_view(row)
    if not v or len(v["targets"]) != 1:
        return None
    variable = v["targets"][0]
    if {t for tr in v["triples"] for t in tr if t.startswith("?")} != {variable}:
        return None
    labels = {}
    facts = [x.split(" — ") for x in row["input"]["qg_evidence"].splitlines() if x.strip()]
    for tr, ls in zip(v["triples"], facts):
        for index in [0, 2]:
            if tr[index] != variable:
                labels[tr[index]] = ls[index].strip()
    if len({x.casefold() for x in labels.values()}) != len(labels):
        return None
    atoms = []
    for s, p, o in v["triples"]:
        if p != variable and not p.startswith(PREFIX):
            return None
        rel = "?answer" if p == variable else unquote(p[len(PREFIX) : -1])
        atoms.append(
            ["?answer" if s == variable else labels[s], rel, "?answer" if o == variable else labels[o]]
        )
    return dict(
        target="?answer",
        triples=atoms,
        unsupported=False,
        type_restrictions=[],
        negated=False,
        disjunction=False,
    )


def canonical(program):
    if not isinstance(program, dict) or set(program) != KEYS:
        return None
    if (
        program["unsupported"] is not False
        or program["negated"] is not False
        or program["disjunction"] is not False
        or program["type_restrictions"] != []
    ):
        return None
    target = program["target"]
    if not isinstance(target, str) or not re.fullmatch(r"\?[a-zA-Z][a-zA-Z0-9_]*", target):
        return None
    triples = program["triples"]
    if not isinstance(triples, list) or not triples:
        return None
    if any(
        not isinstance(tr, list) or len(tr) != 3 or any(not isinstance(t, str) or not t.strip() for t in tr)
        for tr in triples
    ):
        return None
    variables = {t for tr in triples for t in tr if t.startswith("?")}
    if variables != {target}:
        return None
    return sorted(
        {tuple("?answer" if t == target else " ".join(t.casefold().split()) for t in tr) for tr in triples}
    )


def verify(question, program, goal):
    actual = canonical(program)
    expected = canonical(goal)
    if actual is None or expected is None or actual != expected:
        return False
    # Reject interpretations that invent a named entity absent from the question.
    text = " ".join(re.findall(r"[a-z0-9]+", question.casefold()))
    for tr in program["triples"]:
        for term in [tr[0], tr[2]]:
            if term.startswith("?"):
                continue
            name = " ".join(re.findall(r"[a-z0-9]+", term.casefold()))
            if not name or not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text):
                return False
    return True
