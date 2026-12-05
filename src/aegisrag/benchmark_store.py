"""Scoped local history and comparable exports for completed offline runs."""

import csv
import io
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from aegisrag.benchmark import summarize_rows
from aegisrag.knowledge import AccessScope

_SCHEMA = """
CREATE TABLE benchmark_runs (
    id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('measured', 'demo')),
    manifest_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    rows_json TEXT NOT NULL
);
CREATE INDEX benchmark_scope ON benchmark_runs (principal, workspace_id, kb_id);
"""
_COMPARE = ("dataset_id", "dataset_sha256", "snapshot", "split", "retrieval_strategy",
            "retrieval_k", "generator", "repeat_count")


class IncompatibleRuns(ValueError):
    """Two provider runs do not share a comparison contract."""


class InvalidRun(ValueError):
    """An offline artifact is incomplete or internally inconsistent."""


class BenchmarkRegistry:
    """Operator-register completed reports; never read arbitrary client-supplied paths."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        with self._transaction(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("unsupported benchmark registry schema")
                for statement in _SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute("PRAGMA user_version = 1")
            elif version != 1 or db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'benchmark_runs'").fetchone() is None:
                raise ValueError("unsupported benchmark registry schema")

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @staticmethod
    def _load_report(path: Path) -> tuple[dict, dict, list[dict]]:
        path = Path(path).resolve()
        try:
            for name in ("manifest.json", "summary.json", "rows.jsonl", "traces.jsonl"):
                if (path / name).stat().st_size > 4 * 1024 * 1024:
                    raise InvalidRun("benchmark artifact exceeds local limit")
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in (path / "rows.jsonl").read_text(
                encoding="utf-8").splitlines()]
            traces = [json.loads(line) for line in (path / "traces.jsonl").read_text(
                encoding="utf-8").splitlines()]
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
            raise InvalidRun("incomplete benchmark report") from exc
        if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
                or manifest["schema_version"] != 1
                or not isinstance(manifest.get("run_id"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", manifest["run_id"])
                or any(key not in manifest for key in (*_COMPARE, "provider_id", "started_at",
                                                       "code_fingerprint"))
                or not isinstance(summary, dict) or not rows or len(rows) > 1000
                or len(traces) != len(rows)):
            raise InvalidRun("invalid benchmark report")
        try:
            if summarize_rows(rows) != summary:
                raise InvalidRun("benchmark summary does not match raw rows")
            identities = {(row["case_id"], row["repeat"]) for row in rows}
            if (len(identities) != len(rows)
                    or any(row["repeat"] not in range(1, manifest["repeat_count"] + 1)
                           for row in rows)
                    or len({row["case_id"] for row in rows}) != summary["case_count"]):
                raise InvalidRun("benchmark row/repeat mismatch")
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRun("invalid benchmark rows") from exc
        return manifest, summary, rows

    def register(self, scope: AccessScope, report_path: Path, *, kind: str) -> str:
        if kind not in {"measured", "demo"}:
            raise ValueError("invalid benchmark label")
        manifest, summary, rows = self._load_report(report_path)
        with self._transaction(write=True) as db:
            count = db.execute("SELECT COUNT(*) FROM benchmark_runs WHERE kb_id = ?",
                               (scope.kb_id,)).fetchone()[0]
            if count >= 100:
                raise InvalidRun("benchmark history capacity exhausted")
            db.execute("INSERT INTO benchmark_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (manifest["run_id"], scope.principal, scope.workspace_id, scope.kb_id,
                        kind, json.dumps(manifest, sort_keys=True),
                        json.dumps(summary, sort_keys=True), json.dumps(rows, sort_keys=True)))
        return manifest["run_id"]

    @staticmethod
    def _wire(row: sqlite3.Row, *, include_rows: bool = False) -> dict:
        manifest = json.loads(row["manifest_json"])
        result = {"kind": "MEASURED" if row["kind"] == "measured" else "DEMO DATA",
                  "manifest": manifest, "summary": json.loads(row["summary_json"])}
        if include_rows:
            result["rows"] = json.loads(row["rows_json"])
        return result

    def list(self, scope: AccessScope) -> list[dict]:
        with self._transaction() as db:
            rows = db.execute("""SELECT * FROM benchmark_runs WHERE principal = ?
                AND workspace_id = ? AND kb_id = ? ORDER BY rowid DESC""",
                              (scope.principal, scope.workspace_id, scope.kb_id)).fetchall()
        return [self._wire(row) for row in rows]

    def read(self, scope: AccessScope, run_id: str) -> dict | None:
        with self._transaction() as db:
            row = db.execute("""SELECT * FROM benchmark_runs WHERE id = ? AND principal = ?
                AND workspace_id = ? AND kb_id = ?""",
                             (run_id, scope.principal, scope.workspace_id, scope.kb_id)).fetchone()
        return self._wire(row, include_rows=True) if row else None

    def compare(self, scope: AccessScope, left_id: str, right_id: str) -> dict:
        left, right = self.read(scope, left_id), self.read(scope, right_id)
        if left is None or right is None:
            raise LookupError("benchmark run unavailable")
        if any(left["manifest"][key] != right["manifest"][key] for key in _COMPARE):
            raise IncompatibleRuns("benchmark configurations differ")
        def cases(run):
            return {(row["case_id"], row["repeat"]): row["expected_intent"]
                    for row in run["rows"]}

        if cases(left) != cases(right):
            raise IncompatibleRuns("benchmark case identities differ")
        return {"schema_version": 1, "comparable": True, "left": left, "right": right,
                "comparison_keys": list(_COMPARE)}

    def export(self, scope: AccessScope, run_id: str, format_name: str) -> tuple[str, str]:
        run = self.read(scope, run_id)
        if run is None:
            raise LookupError("benchmark run unavailable")
        if format_name == "json":
            return json.dumps(run, indent=2, sort_keys=True) + "\n", "application/json"
        if format_name == "csv":
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=["kind", *run["rows"][0]])
            writer.writeheader()
            writer.writerows({"kind": run["kind"], **row} for row in run["rows"])
            return output.getvalue(), "text/csv"
        if format_name == "md":
            summary = run["summary"]
            return (f"# {run['kind']} Benchmark Run\n\n"
                    f"Run: `{run_id}` · Dataset: `{run['manifest']['dataset_id']}`\n\n"
                    f"Routing accuracy: {summary['routing_accuracy']:.3f}\n"
                    f"Task success: {summary['task_success_rate']:.3f}\n"
                    "Observed tokens: not measured\nEstimated cost: not measured\n"), "text/markdown"
        raise ValueError("unsupported benchmark export format")
