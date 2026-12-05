# AegisRAG

A local-first reference implementation of a retrieval-augmented customer-support assistant. Ask a question against a versioned knowledge base, inspect the passages behind the answer, and replay the steps that produced it. The project includes a FastAPI backend, a browser-based Knowledge Studio, synthetic examples, and experiments for a resident language model on a laptop GPU.

**Status:** Active development. The public-facing examples use fictional data. The measured configuration is a single local Windows workstation.

## Background and intended use

A support assistant needs to do more than retrieve a relevant paragraph. A follow-up may refer to a different item, two documents may disagree, or a requested fact may be missing altogether. Calling a model at every step also makes a simple lookup expensive on local hardware.

AegisRAG makes these decisions inspectable. A developer can use the backend as an integration example, a team evaluating local RAG can replay a cited conversation in Studio, and an inference engineer can use the paired benchmarks to see where time goes. The most portable pieces are the source-offset contract, the scoped conversation workflow, and the measurement harness.

## Run the synthetic demo

Use Python 3.11 or 3.12 and uv. From the repository root, run these PowerShell commands. The first command prepares the environment from the lockfile. The demo itself needs no model weights or hosted inference account.

```powershell
uv sync --locked --extra retrieval
$env:AEGISRAG_STUDIO_TOKEN = (uv run --offline --frozen --no-sync python -c "import secrets; print(secrets.token_urlsafe(32))")
uv run --offline --frozen --no-sync python -m aegisrag.studio_local --data-dir .uv-cache/studio-demo --sample-benchmark
```

Open [local Studio](http://127.0.0.1:8765/studio). Read the token from your own launch terminal with `$env:AEGISRAG_STUDIO_TOKEN` and enter it in Studio. Select **University helpdesk**, upload the sample Markdown file, and ask **“What color is the library card?”** Look for **blue**, inspect the cited passage, then open the trace. Select **Neutral benchmark** to explore the bundled development run. [Sample to upload](examples/university-helpdesk/library.md)

## Architecture and technology stack

| Layer | Implementation and responsibility |
| --- | --- |
| API and Studio | Python, FastAPI and Uvicorn serve the workflow and a same-origin HTML/JavaScript interface. Server-sent events expose workflow progress and the terminal result. |
| Knowledge and isolation | SQLite stores workspace-owned knowledge bases, document versions, conversations and traces. Authorization and active-version checks precede evidence access. Citations retain document text offsets. |
| Retrieval | Lexical retrieval is the default. Optional paths use BM25 and local E5 embeddings, with reranking and neighboring passages available for evaluation. |
| Conversation | The runtime tracks user-supplied constraints, plans the requested facts, reads evidence, assesses coverage, and can request one supplemental read within its budget. |
| Generation | A local llama.cpp runtime can serve a resident GGUF model. Grammar-constrained model outputs are parsed and checked in Python. The model-backed answer path synthesizes a reply and checks whether its cited passages support it. |

For a structured catalog question, the workflow can read the authorized attribute row and return its exact source span. For a prose question, the planner works from the question and conversation state before the runtime opens the evidence. The coverage stage distinguishes supported, missing and conflicting facts. This separation matters when a user's preference resembles a fact about the item they are asking about.

## Inference optimization and measured results

We measured authenticated Studio requests on an RTX 4060 Laptop GPU running Qwen3-8B Q4_K_M through llama.cpp with Vulkan, one slot and an 8,192-token context. The experiments target two different costs.

| Change and workload | Baseline → optimized | Quality check |
| --- | --- | --- |
| Read an exact catalog field directly, 6 synthetic request pairs | 36 → 0 model calls in total. Median end-to-end latency 7.619 → 0.213 s | Both paths returned the expected values and exact source offsets in 6/6 cases. |
| Decode evidence IDs for short passages, 4 general QA pairs | Coverage output 219 → 26 tokens. Median latency 5.276 → 4.157 s (−21.2%). Both paths made 19 calls. | Both passed 4/4 cases, including a question with missing evidence. |
| Transfer the same protocol to 4 new request pairs | Coverage output 269 → 86 tokens. Median latency 5.788 → 4.656 s (−19.6%). Both paths made 20 calls. | Both passed 4/4, covering a follow-up, conflicting sources and a Chinese multi-sentence fallback. |

**Why the second change helps.** The model already sees the retrieved text. Generating it again as an intermediate quotation consumes decode time. For eligible short passages, the experimental protocol asks for a coverage judgment and passage IDs. Python validates the IDs and restores the exact source text before synthesis and support verification. Longer or multi-sentence passages use the original excerpt protocol. To try it, set `AEGISRAG_COMPACT_COVERAGE=1` before starting a model-backed service configured with a resident model.

In the transfer run, aggregate prefill time **increased** from 2.24 to 2.68 seconds while decode time fell from 17.95 to 14.12 seconds. The improvement came from generating fewer intermediate tokens. These small paired experiments measure that mechanism on this hardware. Production accuracy, concurrent throughput and tail latency remain open questions. [Aggregate QA measurements](docs/phases/20-rag-inference/MEASUREMENTS.json) · [Catalog measurements](docs/phases/19-inference-optimization/EFFICIENCY.json)

## Reproduce the checks

The comparison scripts use synthetic documents and your own local model and server executable. Run them from the repository root. Inspect each script's command-line arguments with `--help`. The catalog benchmark compares routing, the coverage benchmark compares protocols through Studio, and the prefix benchmark measures a repeated prompt at the model server. [Catalog benchmark](scripts/measure_catalog_inference.py) · [Coverage benchmark](scripts/measure_coverage_inference.py) · [Prefix benchmark](scripts/measure_prefix_reuse.py)

```powershell
uv run --offline --frozen --no-sync ruff check .
uv build --offline --out-dir .uv-cache/local-dist
$env:AEGISRAG_DIST_DIR = ".uv-cache/local-dist"
uv run --offline --frozen --no-sync pytest -q
```

The Phase 20 development tree passed 414 offline regression tests. The Studio launcher binds to loopback. A deployment for multiple organizations would need its own identity, operations and load validation.

## License

The project code is available under the [MIT License](LICENSE). Bring your own model weights and documents under terms that permit your intended use.
