"""Reproducible, local-only Phase 05 retrieval and answer diagnostics."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

from aegisrag.adapters.llama_cpp import LocalChat
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.redaction import redact
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus, Hit, read_documents, support_tokens
from aegisrag.retrieval.rerank import CandidateRerankIndex
from aegisrag.support import SupportChain
from aegisrag.verification import VerifyingGenerator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_fingerprint() -> str:
    if code_fingerprint_kind() == "source_tree":
        files = sorted((ROOT / "src").rglob("*.py"))
        files += sorted((ROOT / "scripts").glob("*.py"))
        files += [ROOT / "pyproject.toml", ROOT / "uv.lock"]
        payload = "\n".join(f"{path.relative_to(ROOT).as_posix()} {sha256(path)}"
                            for path in files)
    else:
        package = Path(__file__).resolve().parent
        files = sorted(path for path in package.rglob("*")
                         if path.is_file() and (path.suffix == ".py" or path.name == "order_rules.txt"
                                              or path.relative_to(package).parts[0] in {
                                                  "web", "studio_web", "studio_fixture"}))
        payload = "installed_package\n" + "\n".join(
            f"{path.relative_to(package).as_posix()} {sha256(path)}" for path in files)
    return hashlib.sha256(payload.encode()).hexdigest()


def code_fingerprint_kind() -> str:
    return ("source_tree" if (ROOT / "pyproject.toml").is_file()
            and (ROOT / "uv.lock").is_file() and (ROOT / "src/aegisrag").is_dir()
            else "installed_package")


def git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def load_cases(path: Path, documents: dict[str, str]) -> list[dict]:
    if path.suffix == ".jsonl":
        lines = path.read_text(encoding="utf-8").splitlines()
        cases = [json.loads(line) for line in lines if line.strip()]
    elif path.suffix == ".json":
        cases = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cases, list):
            raise TypeError("JSON cases must be a list")
        cases = [_legacy_case(case, documents) for case in cases]
    else:
        raise ValueError("cases must be .jsonl or .json")
    if not cases or len({case.get("id") for case in cases}) != len(cases):
        raise ValueError("cases must be nonempty and have unique IDs")
    for case in cases:
        if not isinstance(case.get("id"), str) or not case["id"]:
            raise ValueError("case id must be nonempty text")
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError("each case needs at least one turn")
        for turn in turns:
            if not isinstance(turn.get("q"), str) or not turn["q"].strip():
                raise ValueError("turn question must be nonempty text")
            if "session_id" in turn and (
                not isinstance(turn["session_id"], str) or not turn["session_id"].strip()
            ):
                raise ValueError("session_id must be nonempty text")
            if turn.get("behavior") not in {"answer", "clarify", "abstain"}:
                raise ValueError("turn behavior must be answer, clarify or abstain")
            if not isinstance(turn.get("contains"), list) or not all(
                isinstance(piece, str) and piece for piece in turn["contains"]
            ):
                raise ValueError("contains must be a list of nonempty strings")
            if not isinstance(turn.get("contains_any", []), list) or not all(
                isinstance(piece, str) and piece for piece in turn.get("contains_any", [])
            ):
                raise ValueError("contains_any must be a list of nonempty strings")
            evidence = turn.get("evidence")
            if not isinstance(evidence, list):
                raise TypeError("evidence must be a list")
            for item in evidence:
                if not isinstance(item, list) or len(item) != 2:
                    raise ValueError("evidence entries must be [document, source text]")
                document, span = item
                if document not in documents or not isinstance(span, str) or span not in documents[document]:
                    raise ValueError("an evidence label is absent from the corpus")
    return cases


def _legacy_case(case: dict, documents: dict[str, str]) -> dict:
    """Read the frozen pilot/full label shape without mutating its source file."""
    source = case["source"]
    if source not in documents:
        raise ValueError("legacy source label is absent from the corpus")
    if "required_spans" in case:
        contains = [span["text"] for span in case["required_spans"]]
        contains_any = []
        evidence = [[source, span["text"]] for span in case["required_spans"]]
    else:
        contains = []
        contains_any = [case["expected_contains"]] + [
            item["text"] for item in case.get("accepted_alternatives", [])
        ]
        evidence = [[source, documents[source][case["start"] : case["end"]]]]
    return {
        "id": case["id"],
        "turns": [{"q": case["question"], "behavior": case["expected_behavior"],
                   "contains": contains, "contains_any": contains_any,
                   "evidence": evidence}],
    }


class RecordingIndex:
    def __init__(self, index: EvidenceIndex | CandidateRerankIndex):
        self.index = index
        self.snapshot = index.snapshot
        self.hits: list[Hit] = []
        self.candidate_rows: list[dict] = []

    def search(self, query: str, k: int) -> list[Hit]:
        self.hits = self.index.search(query, k)
        ranked = getattr(self.index, "last_candidates", None)
        self.candidate_rows = [
            {"evidence_id": item.hit.chunk.id, "document": item.hit.chunk.document,
             "start": item.hit.chunk.start, "end": item.hit.chunk.end,
             "score": round(item.score, 6), "lexical_rank": item.lexical_rank,
             "dense_rank": item.dense_rank, "features": item.features}
            for item in ranked
        ] if ranked is not None else [
            {"evidence_id": hit.chunk.id, "document": hit.chunk.document,
             "start": hit.chunk.start, "end": hit.chunk.end, "score": round(hit.score, 6)}
            for hit in self.hits
        ]
        return self.hits


class AbstainingModel:
    def answer(self, _query: str, _hits: list[Hit]) -> AnswerResult:
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _turn_record(
    case_id: str, number: int, turn: dict, observed, candidates: list[dict],
    documents: dict[str, str], latency_ms: float, verification_trace=None,
) -> dict:
    response = observed.response
    expected_documents = {item[0] for item in turn["evidence"]}
    cited_documents = {source.document for source in response.sources}
    citation_exact = all(
        source.claim == documents[source.document][source.start : source.end]
        for source in response.sources
    )
    behavior_ok = (
        response.result.status == "answered" if turn["behavior"] == "answer"
        else response.result.status == "abstained"
        and (response.result.reason == "missing_context") == (turn["behavior"] == "clarify")
    )
    def quoted(piece: str) -> bool:
        needle = piece.rstrip(".。!? ")
        return needle in response.message and (
            turn["behavior"] != "answer"
            or any(needle in source.claim for source in response.sources)
        )

    contains_ok = all(quoted(piece) for piece in turn["contains"]) and (
        not turn.get("contains_any")
        or any(quoted(piece) for piece in turn["contains_any"])
    )
    source_ok = expected_documents <= cited_documents
    no_abstention_sources = response.result.status == "answered" or not response.sources
    passed = behavior_ok and contains_ok and source_ok and citation_exact and no_abstention_sources
    return {
        "schema_version": SCHEMA_VERSION, "kind": "turn", "case_id": case_id,
        "turn": number, "session_id": redact(observed.session_id),
        "normalized_query": redact(unicodedata.normalize("NFC", observed.resolved_query or turn["q"])),
        "search_terms": sorted(set(support_tokens(redact(observed.resolved_query or turn["q"])))),
        "candidates": candidates,
        "selected_evidence": [
            {"document": source.document, "start": source.start, "end": source.end,
             "claim": redact(source.claim),
             "exact_source_slice": source.claim == documents[source.document][source.start : source.end]}
            for source in response.sources
        ],
        "answer_claims": [redact(source.claim) for source in response.sources],
        "support_decisions": {"exact_source_slices": citation_exact,
                              "semantic_support": "not_evaluated"},
        "status": response.result.status, "reason": response.result.reason,
        "message": redact(response.message), "latency_ms": latency_ms,
        "retrieval_passes": response.retrieval_passes, "generations": response.generations,
        "expected_behavior": turn["behavior"], "behavior_ok": behavior_ok,
        "contains_ok": contains_ok, "expected_source_covered": source_ok,
        "citation_exact": citation_exact, "no_abstention_sources": no_abstention_sources,
        "passed_reference_checks": passed,
        "verification": None if verification_trace is None else {
            "draft_status": verification_trace.draft_status,
            "draft_reason": verification_trace.draft_reason,
            "draft_answer": redact(verification_trace.draft_answer) if verification_trace.draft_answer else None,
            "correction_attempted": verification_trace.correction_attempted,
            "corrected_answer": redact(verification_trace.corrected_answer) if verification_trace.corrected_answer else None,
            "final_reason": verification_trace.final_reason,
            "decisions": [
                {"claim": redact(decision.claim), "outcome": decision.outcome,
                 "reason": decision.reason, "evidence_id": decision.evidence_id}
                for decision in verification_trace.decisions
            ],
        },
    }


def evaluate(
    cases: list[dict], documents: dict[str, str], generator, *, rerank: bool = False,
    verify_claims: bool = False,
) -> tuple[list[dict], dict]:
    corpus = Corpus.build(documents)
    evidence = EvidenceIndex(corpus, documents)
    index = RecordingIndex(CandidateRerankIndex(evidence) if rerank else evidence)
    grounded = GroundedGenerator(generator)
    verifying = VerifyingGenerator(grounded) if verify_claims else None
    service = ConversationService(SupportChain(
        indexes={"lexical": index}, generator=verifying or grounded, k=4,
    ))
    records = []
    for case in cases:
        for number, turn in enumerate(case["turns"], 1):
            index.hits = []
            index.candidate_rows = []
            if verifying:
                verifying.last_trace = None
            started = time.perf_counter()
            observed = service.turn(turn.get("session_id", case["id"]), turn["q"])
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            records.append(_turn_record(
                case["id"], number, turn, observed, index.candidate_rows,
                documents, latency_ms, verifying.last_trace if verifying else None,
            ))
    summary = {
        "schema_version": SCHEMA_VERSION, "kind": "summary",
        "total_turns": len(records),
        "passed_reference_checks": sum(record["passed_reference_checks"] for record in records),
        "behavior_ok": sum(record["behavior_ok"] for record in records),
        "exact_citations": sum(record["citation_exact"] for record in records),
        "expected_source_covered": sum(record["expected_source_covered"] for record in records),
        "reference_correct_answers": sum(
            record["status"] == "answered" and record["passed_reference_checks"]
            for record in records
        ),
        "reference_wrong_answers": sum(
            record["status"] == "answered" and not record["passed_reference_checks"]
            for record in records
        ),
        "reference_correct_abstentions": sum(
            record["status"] == "abstained" and record["expected_behavior"] != "answer"
            and record["passed_reference_checks"] for record in records
        ),
        "reference_wrong_abstentions": sum(
            record["status"] == "abstained" and record["expected_behavior"] == "answer"
            for record in records
        ),
        "correction_attempts": sum(
            bool(record["verification"] and record["verification"]["correction_attempted"])
            for record in records
        ),
        "unsupported_claim_decisions": sum(
            decision["outcome"] != "supported"
            for record in records if record["verification"]
            for decision in record["verification"]["decisions"]
        ),
    }
    return records, summary


def _output_path(path: Path) -> Path:
    output = path.resolve()
    allowed = (ROOT / ".uv-cache",)
    if output.suffix != ".jsonl" or not any(output.is_relative_to(root) for root in allowed):
        raise ValueError("diagnostic output must be JSONL in ignored local .uv-cache/")
    if output.exists():
        raise FileExistsError("diagnostic output already exists; preserve previous runs")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator", choices=("extractive", "local"), default="extractive")
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--llama-executable", type=Path)
    parser.add_argument("--device", default="Vulkan1")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--verify-claims", action="store_true")
    args = parser.parse_args(argv)
    if args.generator == "local" and (args.gguf is None or args.llama_executable is None):
        parser.error("local generator requires --gguf and --llama-executable")
    output = _output_path(args.output)
    documents = read_documents(args.corpus)
    corpus = Corpus.build(documents)
    cases = load_cases(args.cases, documents)
    model = args.gguf.resolve(strict=True) if args.generator == "local" else None
    executable = args.llama_executable.resolve(strict=True) if args.generator == "local" else None
    generator = LocalChat(executable, model, args.device) if model and executable else AbstainingModel()
    evaluation_class = (
        "revealed_regression" if args.cases.suffix == ".json" else "development"
    )
    header = {
        "schema_version": SCHEMA_VERSION, "kind": "run", "evaluation_class": evaluation_class,
        "git_revision": git_revision(), "code_tree_sha256": code_fingerprint(),
        "lock_sha256": sha256(ROOT / "uv.lock"), "corpus_snapshot": corpus.snapshot,
        "cases_sha256": sha256(args.cases), "model_sha256": sha256(model) if model else None,
        "llama_executable_sha256": sha256(executable) if executable else None,
        "adapter_sha256": sha256(ROOT / "src/aegisrag/adapters/llama_cpp.py") if model else None,
        "generator": args.generator, "device": args.device if model else None,
        "local_temperature": 0 if model else None, "explicit_random_seed": None,
        "retrieval": {"index": "CandidateRerankIndex" if args.rerank else "EvidenceIndex",
                      "strategy": "lexical", "k": 4,
                      "candidate_k": 20 if args.rerank else 4, "dense": False},
        "budget": {"steps": 2, "retrievals": 1, "generations": 1},
        "python": sys.version.split()[0], "platform": platform.system(),
        "case_count": len(cases), "turn_count": sum(len(case["turns"]) for case in cases),
        "claim_verification": "explicit_rule_checks" if args.verify_claims else "off",
    }
    records, summary = evaluate(
        cases, documents, generator, rerank=args.rerank,
        verify_claims=args.verify_claims,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for record in (header, *records, summary):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "sha256": sha256(output), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
