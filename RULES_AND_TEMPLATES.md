# Rules and templates

## Wording rules

Each row lists one enabled domain rule. Support counts distinct training groups. A rule needs at least three groups. The full configuration uses 606 training records. The 50, 100 and 200 record configurations disable these rules and both geography policies.

| Dataset | Rule | Groups | Instruction |
|---|---|---:|---|
| geoquestions1089 | `comparison` | 34 | A highest/lowest result requires the corresponding ranking, metric and comparison population. A count is not a list. Preserve threshold direction and units. |
| geoquestions1089 | `measurement` | 8 | Preserve the requested scientific property and any stated unit or reference state. Do not invent experimental conditions, measurement units or provenance absent from the input. |
| geoquestions1089 | `memory_is_not_evidence` | 96 | Examples explain how to ask a question. Their organisms, chemicals, cities, measurements and answers are never evidence about this instance. |
| geoquestions1089 | `scope` | 73 | Preserve conjunction, alternatives, negation and comparison scope. OPTIONAL metadata must not become a mandatory scientific condition. |
| geoquestions1089 | `target_role` | 96 | Ask for exactly the projected scientific object or relation, not its answer value. Entity labels accompanying identifiers are presentation fields, not additional scientific targets. |
| primekgqa | `memory_is_not_evidence` | 202 | Examples explain how to ask a question. Their organisms, chemicals, cities, measurements and answers are never evidence about this instance. |
| primekgqa | `relation_strength` | 148 | Keep relation direction and evidence strength. An association, interaction or expression observation does not establish causality, treatment efficacy or mechanism. |
| primekgqa | `target_role` | 202 | Ask for exactly the projected scientific object or relation, not its answer value. Entity labels accompanying identifiers are presentation fields, not additional scientific targets. |
| sciqa | `comparison` | 86 | A highest/lowest result requires the corresponding ranking, metric and comparison population. A count is not a list. Preserve threshold direction and units. |
| sciqa | `memory_is_not_evidence` | 254 | Examples explain how to ask a question. Their organisms, chemicals, cities, measurements and answers are never evidence about this instance. |
| sciqa | `scientific_context` | 254 | Preserve the research dataset, task, metric, method and experimental comparison named by the query; do not substitute one for another. |
| sciqa | `scope` | 246 | Preserve conjunction, alternatives, negation and comparison scope. OPTIONAL metadata must not become a mandatory scientific condition. |
| sciqa | `target_role` | 254 | Ask for exactly the projected scientific object or relation, not its answer value. Entity labels accompanying identifiers are presentation fields, not additional scientific targets. |

## Geographic wording

Both policies require at least five independent groups, a strict majority and a preferred wording rate of at least 75%.

* **Borders.** In a compiled spatial query with a touches predicate, change “touch” to “border” and “touches” to “borders”. Skip the rewrite if either form occurs in an entity name. Keep the qualifiers.
* **Direction.** Use “north of”, “south of”, “east of” and “west of” for “above”, “below”, “right of” and “left of” when the source confirms the direction and the phrase precedes a known entity. Protect entity names.

## Template selection

Split training groups into two folds. Require at least six groups and two examples per fold. For each fold, select a template on one half and evaluate it on the other. Model proposals must be among the first three candidates, span 3 to 700 characters, bind all required slots, use only allowed slots and pass the lexical checks after substitution.

Admit a query structure if pooled held-out ROUGE-L is at least 0.45, its mean BLEU-4 and ROUGE-L gain over Direct Prompt is at least 0.005 and neither fold falls below a gain of −0.01. Scores use a 0 to 1 scale. At inference, check source-group separation, slot bindings and lexical constraints again.

| Dataset | Groups | Enabled | Template |
|---|---:|---|---|
| sciqa | 34 | yes | `Can you list the metrics used to evaluate models on the @@S0@@ dataset?` |
| sciqa | 34 | yes | `What is the top benchmark score and its metric on the @@S0@@ dataset?` |
| sciqa | 55 | yes | `List the code links in papers that use the @@S0@@ model in any benchmark?` |
| sciqa | 46 | yes | `What is the name of the top performing model in terms of @@S0@@ score when benchmarked on the @@S1@@ dataset?` |
| sciqa | 33 | yes | `What are the models that have been benchmarked on the @@S0@@ dataset?` |
| primekgqa | 7 | no | `What is the association between @@S0@@ and the expression of @@S1@@?` |
| sciqa | 32 | yes | `Give me a list of research papers along with their titles and IDs, that have performed benchmarks on the @@S0@@ dataset?` |

The [state builder](src/scientific_state.py) defines the lexical checks and negative controls. The [review step](src/agent.py) applies the acceptance conditions.
