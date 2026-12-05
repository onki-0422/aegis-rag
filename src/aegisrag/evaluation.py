"""Source-leaf evaluation math, separate from indexed documents and prompts."""

import math

from aegisrag.retrieval.lexical import Hit


def percentile(values: list[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("nonempty values and a percentile in [0, 1] required")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 3)


def _requirements(case: dict, documents: dict[str, str]) -> list[tuple[str, int, int]]:
    result = []
    for requirement in case["required"]:
        name, quote = requirement["document"], requirement["quote"]
        source = documents[name]
        if source.count(quote) != 1:
            raise ValueError("required quote must occur exactly once in source")
        start = source.index(quote)
        result.append((name, start, start + len(quote)))
    return result


def _covers(hit: Hit, requirement: tuple[str, int, int]) -> bool:
    document, start, end = requirement
    return (hit.chunk.document == document and hit.chunk.start <= start
            and hit.chunk.end >= end)


def case_metrics(case: dict, documents: dict[str, str], all_leaves,
                 ranked: list[Hit], prepared: list[Hit], *,
                 candidates: list[Hit] | None = None) -> dict:
    """Score leaf ranking and prepared context independently against exact spans."""
    requirements = _requirements(case, documents)
    if not requirements:
        return {"leaf_recall_at_4": None, "leaf_recall_at_12": None,
                "mrr": None, "ndcg_at_4": None, "condition_coverage": None}
    if any(not any(_covers(leaf, req) for leaf in all_leaves) for req in requirements):
        raise ValueError("required quote lacks an evidence leaf")
    selected = ranked[:4]
    candidate_pool = candidates if candidates is not None else ranked
    first_rank = next((rank for rank, hit in enumerate(ranked, 1)
                       if any(_covers(hit, req) for req in requirements)), None)
    covered: set[int] = set()
    gains = []
    for rank, hit in enumerate(selected, 1):
        new = {i for i, req in enumerate(requirements)
               if i not in covered and _covers(hit, req)}
        if new:
            gains.append(1 / math.log2(rank + 1))
            covered.update(new)
    ideal = sum(1 / math.log2(rank + 1)
                for rank in range(1, min(4, len(requirements)) + 1))
    tagged = bool({"condition", "exception"} & set(case["tags"]))
    return {
        "leaf_recall_at_4": round(sum(any(_covers(hit, req) for hit in selected)
                                       for req in requirements) / len(requirements), 6),
        "leaf_recall_at_12": round(sum(any(_covers(hit, req) for hit in candidate_pool[:12])
                                        for req in requirements) / len(requirements), 6),
        "mrr": round(1 / first_rank, 6) if first_rank else 0.0,
        "ndcg_at_4": round(sum(gains) / ideal, 6),
        "condition_coverage": (all(any(_covers(hit, req) for hit in prepared)
                                   for req in requirements) if tagged else None),
    }
