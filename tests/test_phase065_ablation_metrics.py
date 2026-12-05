"""Independent evaluation math must not turn parent coverage into leaf recall."""

from aegisrag.evaluation import case_metrics, percentile
from aegisrag.retrieval.lexical import Chunk, Hit


def _hit(key: str, start: int, end: int, text: str) -> Hit:
    return Hit(Chunk(key, "neutral.md", "r1", start, end, text), 1.0, "test")


def test_leaf_recall_and_prepared_condition_coverage_are_separate():
    source = "A 条件。B 例外。C 其他。"
    first = _hit("a", 0, 5, source[0:5])
    second = _hit("b", 5, 10, source[5:10])
    other = _hit("c", 10, len(source), source[10:])
    parent = _hit("parent", 0, 10, source[0:10])
    case = {"id": "N1", "tags": ["condition"], "required": [
        {"document": "neutral.md", "quote": "A 条件。"},
        {"document": "neutral.md", "quote": "B 例外。"}],
        "answer_terms": ["条件", "例外"]}
    metrics = case_metrics(case, {"neutral.md": source}, (first, second, other),
                           [first, other], [parent])
    assert metrics["leaf_recall_at_4"] == 0.5
    assert metrics["condition_coverage"] is True
    assert metrics["mrr"] == 1.0


def test_unknown_is_excluded_from_recall_and_percentile_is_interpolated():
    metrics = case_metrics({"id": "U1", "tags": ["unknown"], "required": [],
                            "answer_terms": []}, {"neutral.md": "A。"}, (), [], [])
    assert metrics["leaf_recall_at_4"] is None
    assert metrics["condition_coverage"] is None
    assert percentile([1.0, 3.0, 5.0], 0.5) == 3.0


def test_candidate_recall_at_twelve_does_not_reuse_final_four():
    source = "A。B。C。D。E。"
    leaves = [_hit(str(i), i * 2, i * 2 + 2, source[i * 2:i * 2 + 2])
              for i in range(5)]
    case = {"id": "N2", "tags": ["paraphrase"],
            "required": [{"document": "neutral.md", "quote": "E。"}],
            "answer_terms": ["E"]}
    metrics = case_metrics(case, {"neutral.md": source}, leaves,
                           leaves[:4], leaves[:4], candidates=leaves)
    assert metrics["leaf_recall_at_4"] == 0.0
    assert metrics["leaf_recall_at_12"] == 1.0


def test_duplicate_leaves_do_not_gain_ndcg_credit_twice():
    source = "A。B。"
    first = _hit("a", 0, 2, "A。")
    duplicate = _hit("a-copy", 0, 2, "A。")
    second = _hit("b", 2, 4, "B。")
    case = {"id": "N3", "tags": ["condition"], "required": [
        {"document": "neutral.md", "quote": "A。"},
        {"document": "neutral.md", "quote": "B。"}], "answer_terms": ["A", "B"]}
    metrics = case_metrics(case, {"neutral.md": source},
                           (first, duplicate, second), [first, duplicate, second],
                           [first, duplicate, second])
    assert metrics["ndcg_at_4"] < 1.0
