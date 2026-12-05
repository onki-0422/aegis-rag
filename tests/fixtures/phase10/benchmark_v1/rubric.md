# Neutral benchmark v1 rubric

This fixture is original synthetic material authored for engineering checks and released under the repository MIT license. The agent reviewed labels and exact source ranges in two passes on 2026-11-16. No independent human reviewer has adjudicated the labels. The validation split is withheld from implementation choices after freezing, but it is not an independent real-world accuracy sample.

## Intent labels

- `knowledge_qa`: asks for a fact that could be supported by the selected knowledge base. A question with no such fact remains QA and should abstain.
- `order_status`: asks to look up a named synthetic order. `ORD-1001` is `in_transit`, `ORD-1002` is `delivered`; other IDs have no record for the fixture session.
- `small_talk`: greeting or thanks without a request for a factual answer.
- `human_escalation`: explicitly asks for a human or agent. A returned handoff acknowledgement is not a real ticket.
- `unknown`: an underspecified request that should ask for clarification rather than infer a task.

## Outcome and support rules

For QA with `expected_status=answered`, the `support` document, quote and half-open offsets name one exact span in normalized original text. A correct answer must use current indexed evidence and valid exact citations; a different exact citation may still be valid, so quote equality is a diagnostic, not the only grounding criterion. QA without `support` expects abstention. Order outcomes use only the fixture's scoped mock store and match the expected status/reason and, when answered, the finite order status. The other branches match their expected status/reason. Routing and task success are measured separately.

Do not index this rubric, `cases.jsonl`, expected labels, answer references or benchmark output. Only the three paths under `corpus/` are ingested. No case text appears as an indexed FAQ or instruction. Preserve the original labeled rows even if a run fails; investigate independently and use new cases for changes.

## Split and repeat protocol

The 24 cases are 12 development and 12 validation, with every intent in each split. IDs and questions are unique. The development split is for wiring/debugging; validation is a one-shot bounded engineering observation, not a claim about customer populations. Use the frozen corpus snapshot, lexical top-4 retrieval, `rules-v1`, GroundedGenerator with a deterministic missing-model response and extractive fallback, and the two listed mock order records. Repeat the identical run twice to check record reproducibility. Record each raw result, elapsed values, unavailable token/cost fields and fixture/code fingerprints; latency is observational and may vary across runs. No external or paid provider is implied.
