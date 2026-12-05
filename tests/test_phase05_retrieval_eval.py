import importlib.util
from pathlib import Path

from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus


def _evaluation_module():
    path = Path(__file__).resolve().parents[1] / "scripts/phase05_retrieval_eval.py"
    spec = importlib.util.spec_from_file_location("phase05_retrieval_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retrieval_metrics_keep_every_labeled_case_and_denominator():
    documents = {
        "returns.md": "# Returns\nA return is available within 30 days of delivery.\n",
        "warranty.md": "# Warranty\nThe warranty excludes water damage.\n",
    }
    evidence = EvidenceIndex(Corpus.build(documents), documents)
    cases = [
        {"id": "R1", "question": "When can I return after delivery?", "source": "returns.md"},
        {"id": "R2", "question": "Is water damage covered by warranty?", "source": "warranty.md"},
    ]
    rows, summaries = _evaluation_module().evaluate(cases, evidence)
    assert len(rows) == 4
    assert {summary["variant"] for summary in summaries} == {"bm25", "bm25_rerank"}
    assert all(summary["denominator"] == 2 for summary in summaries)
    assert all(summary["recall_at_5"] == 2 for summary in summaries)
    assert all(row["failure_stage"] == "selected_in_final_four" for row in rows)
