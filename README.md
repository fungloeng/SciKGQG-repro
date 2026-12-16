# SciKGQG

Offline replay of retrieval and verification in scientific knowledge graph question generation. The examples reproduce individual decisions, without recomputing benchmark scores.

## Run

Use Python 3.11 or 3.12 in a clean environment.

```sh
python -m pip install -r requirements.txt
python run_minimal_repro.py
```

The script runs on a CPU using recorded model outputs. It exits on a failed check and prints `PASS | GPU: 0 | LLM calls: 0` on success.

## Examples

**Main run (seed 42).** A lexical warning on an expanded draft triggers compact generation. A warning on a compact draft triggers one review. Initial generation and review take at most three model calls in total. Of the 16 reviews, only GeoQuestions 817 included a controlled negative.

| Input | What to check |
|---|---|
| [SciQA AQ0366](examples/sciqa_AQ0366.json) | Parse the SciCite query and match all 12 state fields. Rank three training examples, check template admission and bind the dataset name. The template and draft match. |
| [GeoQuestions 817](examples/checks.json) | A lexical warning triggers a compact fallback. The model flags the reversed ranking condition but leaves the compact draft unchanged. Both drafts have the same warning count, so the first is retained. |
| [PrimeKGQA 5491](examples/checks.json) | An ambiguous readback overrides a favorable model judgment. The biomedical check accepts the matching relation and rejects the reversed direction. |
| [GoKG and chemistry](examples/checks.json) | Restore the ontology identifier. For the chemical control, switching melting point to boiling point gives the same value in the first synthetic record and different values in the other two. |

The retrieval example reranks the first three selected records, supplied in reverse order with local group identifiers. Template admission uses the recorded two-fold scores. The reversed relation and chemical field substitution are test controls.

In AQ0366 the reader labeled a list request as a count. The check enforces a count when the query specifies `COUNT`. The original query did not, and the final question stayed unchanged.

**Separate confirmation run.** [PrimeKGQA 4352](examples/decide_rejection.json) comes from a run that retrieved up to eight examples and reviewed every draft. The replay starts with the saved draft and checks the review message digest. The model failed to flag a controlled negative, so the program retained the draft. This example is outside the 16 reviews in the main run.

## Method

* [Prompt text and payload construction](PROMPTS.md) and [rules and templates](RULES_AND_TEMPLATES.md)
* [State construction](src/scientific_state.py), [retrieval](src/retrieval.py) and [initial review](src/agent.py)
* [Routing and candidate acceptance](src/router.py), [field checks](src/external.py) and [biomedical relations](src/biomedical.py)
