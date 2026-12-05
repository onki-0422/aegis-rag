import json

import pytest

from aegisrag.contracts import AnswerResult, Budget, Citation, QueryRequest

REQUEST = QueryRequest(1, "q1", "Where?", "fixed", "toy", "cfg", Budget(2, 1, 0))
ANSWER = AnswerResult(
    1, "answered", "Here.", (Citation("Here", "c1", 8, 12),), "supported"
)
EVIDENCE = {"c1": (8, 12)}


def test_request_round_trip():
    assert QueryRequest.from_json(REQUEST.to_json(), snapshots={"toy"}) == REQUEST


@pytest.mark.parametrize("cap", [-1, True, 1.5, "1"])
def test_invalid_budget(cap):
    fields = json.loads(REQUEST.to_json())
    fields["budget"]["steps"] = cap
    with pytest.raises(ValueError, match="nonnegative"):
        QueryRequest.from_json(json.dumps(fields), snapshots={"toy"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("mode", "other"),
        ("corpus_snapshot", "x"),
    ],
)
def test_invalid_request(field, value):
    raw = json.loads(REQUEST.to_json()) | {field: value}
    with pytest.raises(ValueError):
        QueryRequest.from_json(json.dumps(raw), snapshots={"toy"})


@pytest.mark.parametrize(
    "result",
    [
        ANSWER,
        AnswerResult(1, "abstained", None, (), "insufficient"),
        AnswerResult(1, "error", None, (), "timeout"),
    ],
)
def test_result_round_trip(result):
    raw = result.to_json(evidence=EVIDENCE)
    assert AnswerResult.from_json(raw, evidence=EVIDENCE) == result


@pytest.mark.parametrize("bounds", [{}, {"c1": (9, 12)}, {"c1": (8, 11)}])
def test_dangling_or_out_of_bounds_citation(bounds):
    with pytest.raises(ValueError, match="outside"):
        ANSWER.to_json(evidence=bounds)
    with pytest.raises(ValueError, match="outside"):
        AnswerResult.from_json(ANSWER.to_json(evidence=EVIDENCE), evidence=bounds)


@pytest.mark.parametrize(
    "patch",
    [
        {"schema_version": 2},
        {"citations": []},
        {"citations": {}},
        {"status": "error"},
        {"answer": "different claim"},
    ],
)
def test_invalid_result(patch):
    raw = json.loads(ANSWER.to_json(evidence=EVIDENCE)) | patch
    with pytest.raises(TypeError if patch == {"citations": {}} else ValueError):
        AnswerResult.from_json(json.dumps(raw), evidence=EVIDENCE)
