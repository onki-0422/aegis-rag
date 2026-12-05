# Phase 4 reference material

All content is synthetic. Keep this directory outside every imported knowledge-base root.

- `faq.jsonl`: 38 authored FAQ entries with document sources. These are reference material, not retriever input.
- `cases.jsonl`: 30 independent scenarios, 10 development cases (`D`) and 20 held-out comparison cases (`H`). A scenario may contain multiple turns. `behavior` is `answer`, `clarify` or `insufficient`; `contains` lists required customer-facing content, not an exact full reply. `evidence` pairs a document name with an exact source quote.
- `evidence_spans.json`: absolute half-open character offsets in the NFC/LF-normalized Markdown source. `scripts/build_phase4_spans.py` regenerates them; `tests/test_phase4_data.py` checks every slice.

Only the seven files under `examples/synthetic-shop/policies/` form the main knowledge base. The separate `alternate/returns.md` is an intentionally different policy snapshot for import-switch tests. Do not index these references or tune on held-out questions before the recorded comparison.
