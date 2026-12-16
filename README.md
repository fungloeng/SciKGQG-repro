# SciKGQG

Minimal reproduction of two decisions in experience-enhanced question generation for scientific knowledge graphs.

## Run

Use Python 3.11 or 3.12 in a clean environment.

```sh
python -m pip install -r requirements.txt
python run_minimal_repro.py
```

After installation, both examples run offline on a CPU. A successful run ends with `PASS | GPU: 0 | LLM calls: 0`.

## What the script checks

1. **[SciQA](examples/sciqa_AQ0366.json).** Parse the SciCite SPARQL query, construct the scientific question state and compare all 12 fields with their expected values.
2. **[PrimeKGQA](examples/decide_rejection.json).** Reconstruct the review messages and verify their digest. Replay a recorded model response. It fails to flag a controlled negative, so the program rejects the revision and retains the draft.

The replay checks state construction and the review decision. It uses a fixed response and does not regenerate benchmark scores.

## Method

* [Prompt text and payload construction](PROMPTS.md)
* [Rule list, selection thresholds and templates](RULES_AND_TEMPLATES.md)
* [State construction](src/scientific_state.py) and [acceptance checks](src/agent.py)
