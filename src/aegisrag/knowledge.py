"""Local catalog of workspace-owned, versioned source snapshots."""

import hashlib
import re
import sqlite3
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol
from uuid import uuid4

from aegisrag.index_cache import IndexCache
from aegisrag.retrieval.context import PreparedEvidenceIndex
from aegisrag.retrieval.evidence import EvidenceIndex, redact_sensitive_source
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.hybrid import HybridEvidenceIndex, TextEncoder
from aegisrag.retrieval.lexical import Corpus, Hit, digest
from aegisrag.retrieval.model_rerank import CrossEncoderEvidenceIndex, PairScorer

_SCHEMA = """
CREATE TABLE workspaces (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL
);
CREATE TABLE knowledge_bases (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id),
    name TEXT NOT NULL,
    active_version TEXT,
    UNIQUE (workspace_id, name),
    FOREIGN KEY (id, active_version) REFERENCES versions(kb_id, id)
);
CREATE TABLE versions (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id),
    snapshot TEXT NOT NULL,
    hierarchy_fingerprint TEXT NOT NULL,
    UNIQUE (kb_id, id)
);
CREATE TABLE version_documents (
    version_id TEXT NOT NULL REFERENCES versions(id),
    name TEXT NOT NULL,
    document_id TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (version_id, name)
);
CREATE TABLE ingestion_jobs (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL UNIQUE REFERENCES versions(id)
);
"""
_UPLOAD_SCHEMA = """
CREATE TABLE upload_jobs (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id),
    request_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ready', 'failed')),
    error TEXT,
    version_id TEXT REFERENCES versions(id),
    document_id TEXT,
    document_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    UNIQUE (kb_id, request_id)
)
"""
_MAX_UPLOAD_BYTES = 256 * 1024
_MAX_DOCUMENTS = 32
_MAX_CORPUS_BYTES = 2 * 1024 * 1024


class KnowledgeUnavailable(LookupError):
    """A requested knowledge base or version cannot be used in this scope."""


class CatalogEncoder(TextEncoder, Protocol):
    revision: str
    weight_sha256: str


@dataclass(frozen=True)
class AccessScope:
    """A server-authenticated principal and the requested resource identifiers."""

    principal: str
    workspace_id: str
    kb_id: str


@dataclass(frozen=True)
class SourceVersion:
    id: str
    snapshot: str
    hierarchy_fingerprint: str
    document_ids: Mapping[str, str]


@dataclass(frozen=True)
class PublishedIngestion:
    """Record of a completed local publication."""

    job_id: str
    version: SourceVersion


@dataclass(frozen=True)
class ScopedSearch:
    version: SourceVersion
    hits: tuple[Hit, ...]
    manifest: dict


@dataclass(frozen=True)
class UploadJob:
    id: str
    request_id: str
    status: str
    error: str | None
    version_id: str | None
    document_id: str | None
    document_count: int
    chunk_count: int


def _text(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")


def _check_documents(documents: Mapping[str, str], *, allow_empty: bool = False) -> None:
    names = set()
    for name, source in documents.items():
        _text(name)
        _text(source)
        if (any(part in {"", ".", ".."} for part in name.split("/"))
                or any(char in name for char in "\\:") or any(ord(char) < 32 for char in name)
                or not name.lower().endswith((".md", ".txt"))):
            raise ValueError("expected a relative Markdown or text source name")
        folded = name.casefold()
        if folded in names:
            raise ValueError("duplicate source name")
        names.add(folded)
    if not names and not allow_empty:
        raise ValueError("publication requires at least one document")


def _build_sources(documents: Mapping[str, str]) -> tuple[EvidenceIndex, SourceHierarchy]:
    evidence = EvidenceIndex(Corpus.build(documents), documents)
    return evidence, SourceHierarchy(evidence, documents)


class KnowledgeCatalog:
    """Single-machine storage with atomic source publication and explicit rollback."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self._indexes = IndexCache()
        with self._transaction(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 3:
                if not self._has_tables(db, {"workspaces", "knowledge_bases", "versions",
                                             "version_documents", "ingestion_jobs", "upload_jobs"}):
                    raise ValueError("unsupported knowledge catalog schema")
                return
            if version not in (0, 1, 2):
                raise ValueError("unsupported knowledge catalog schema")
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("unsupported knowledge catalog schema")
                for statement in _SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
            elif not self._has_tables(db, {"workspaces", "knowledge_bases", "versions",
                                      "version_documents", "ingestion_jobs"}):
                raise ValueError("unsupported knowledge catalog schema")
            if version in (0, 1):
                db.execute(_UPLOAD_SCHEMA)
            elif not self._has_tables(db, {"upload_jobs"}):
                raise ValueError("unsupported knowledge catalog schema")
            db.execute("ALTER TABLE upload_jobs ADD COLUMN operation TEXT NOT NULL DEFAULT 'upload'")
            db.execute("PRAGMA user_version = 3")

    @staticmethod
    def _has_tables(db: sqlite3.Connection, required: set[str]) -> bool:
        found = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        return required <= found

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def create_workspace(self, owner: str) -> str:
        _text(owner)
        workspace_id = uuid4().hex
        with self._transaction(write=True) as db:
            db.execute("INSERT INTO workspaces VALUES (?, ?)", (workspace_id, owner))
        return workspace_id

    def create_knowledge_base(self, principal: str, workspace_id: str, name: str) -> str:
        _text(name)
        kb_id = uuid4().hex
        with self._transaction(write=True) as db:
            if db.execute("SELECT 1 FROM workspaces WHERE id = ? AND owner = ?",
                          (workspace_id, principal)).fetchone() is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
            db.execute("INSERT INTO knowledge_bases VALUES (?, ?, ?, NULL)",
                       (kb_id, workspace_id, name))
        return kb_id

    def verify_scope(self, scope: AccessScope) -> None:
        """Check a resource before an HTTP adapter consumes an upload or search body."""
        with self._transaction() as db:
            self._authorize(db, scope)

    def list_knowledge_bases(self, principal: str) -> list[dict]:
        """List only resources owned by the authenticated principal."""
        with self._transaction() as db:
            rows = db.execute("""SELECT ws.id AS workspace_id, kb.id AS kb_id,
                kb.name, kb.active_version FROM knowledge_bases kb
                JOIN workspaces ws ON ws.id = kb.workspace_id
                WHERE ws.owner = ? ORDER BY kb.name, kb.id""", (principal,)).fetchall()
            result = []
            for row in rows:
                version_id = row["active_version"]
                documents = []
                if version_id is not None:
                    version, _ = self._version(db, row["kb_id"], version_id)
                    documents = [{"name": name, "document_id": identity}
                                 for name, identity in version.document_ids.items()]
                result.append({"workspace_id": row["workspace_id"], "kb_id": row["kb_id"],
                               "name": row["name"], "version_id": version_id,
                               "documents": documents})
            return result

    @staticmethod
    def _authorize(db: sqlite3.Connection, scope: AccessScope) -> str | None:
        row = db.execute("""
            SELECT kb.active_version FROM knowledge_bases kb
            JOIN workspaces ws ON ws.id = kb.workspace_id
            WHERE kb.id = ? AND ws.id = ? AND ws.owner = ?
        """, (scope.kb_id, scope.workspace_id, scope.principal)).fetchone()
        if row is None:
            raise KnowledgeUnavailable("knowledge base unavailable")
        return row["active_version"]

    @staticmethod
    def _version(db: sqlite3.Connection, kb_id: str,
                 version_id: str | None) -> tuple[SourceVersion, dict[str, str]]:
        row = db.execute("SELECT * FROM versions WHERE id = ? AND kb_id = ?",
                         (version_id, kb_id)).fetchone()
        if row is None:
            raise KnowledgeUnavailable("knowledge base unavailable")
        documents = db.execute("""
            SELECT name, document_id, source FROM version_documents WHERE version_id = ?
            ORDER BY name
        """, (version_id,)).fetchall()
        version = SourceVersion(row["id"], row["snapshot"], row["hierarchy_fingerprint"],
                                MappingProxyType({d["name"]: d["document_id"] for d in documents}))
        return version, {d["name"]: d["source"] for d in documents}

    def publish(self, scope: AccessScope, documents: Mapping[str, str]) -> PublishedIngestion:
        version_id, job_id = uuid4().hex, uuid4().hex
        with self._transaction(write=True) as db:
            self._authorize(db, scope)
            return self._publish(db, scope, documents, version_id, job_id)

    @staticmethod
    def _publish(db: sqlite3.Connection, scope: AccessScope, documents: Mapping[str, str],
                 version_id: str, job_id: str, *, allow_empty: bool = False) -> PublishedIngestion:
        documents = dict(documents)
        _check_documents(documents, allow_empty=allow_empty)
        evidence, hierarchy = _build_sources(documents)
        document_ids = {name: digest("catalog-document-v1", scope.kb_id, name)
                        for name in evidence.sources}
        fingerprint = hierarchy.manifest["fingerprint"]
        db.execute("INSERT INTO versions VALUES (?, ?, ?, ?)",
                   (version_id, scope.kb_id, evidence.snapshot, fingerprint))
        db.executemany("INSERT INTO version_documents VALUES (?, ?, ?, ?)", [
            (version_id, name, document_ids[name], source)
            for name, source in evidence.sources.items()
        ])
        db.execute("INSERT INTO ingestion_jobs VALUES (?, ?)", (job_id, version_id))
        db.execute("UPDATE knowledge_bases SET active_version = ? WHERE id = ?",
                   (version_id, scope.kb_id))
        return PublishedIngestion(job_id, SourceVersion(
            version_id, evidence.snapshot, fingerprint, MappingProxyType(document_ids),
        ))

    @staticmethod
    def _upload_job(row: sqlite3.Row) -> UploadJob:
        return UploadJob(row["id"], row["request_id"], row["status"], row["error"],
                         row["version_id"], row["document_id"], row["document_count"],
                         row["chunk_count"])

    def ingest_upload(self, scope: AccessScope, name: str, content: bytes,
                      request_id: str, *, content_sha256: str | None = None) -> UploadJob:
        if not isinstance(content, bytes) or not isinstance(request_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", request_id):
            raise ValueError("invalid upload request")
        content_hash = content_sha256 or hashlib.sha256(content).hexdigest()
        with self._transaction(write=True) as db:
            active = self._authorize(db, scope)
            previous = db.execute("SELECT * FROM upload_jobs WHERE kb_id = ? AND request_id = ?",
                                  (scope.kb_id, request_id)).fetchone()
            if previous is not None:
                if previous["content_sha256"] != content_hash or previous["name"] != name:
                    raise ValueError("upload request conflict")
                return self._upload_job(previous)
            documents = self._version(db, scope.kb_id, active)[1] if active else {}
            error = None
            source = None
            try:
                _check_documents({name: "placeholder"})
                if len(name.encode("utf-8")) > 255:
                    error = "invalid_name"
                elif name in documents:
                    error = "document_exists"
                elif len(content) > _MAX_UPLOAD_BYTES:
                    error = "too_large"
                else:
                    source = content.decode("utf-8-sig", errors="strict")
                    if not source.strip() or "\x00" in source:
                        error = "invalid_text"
                    elif len(documents) + (name not in documents) > _MAX_DOCUMENTS:
                        error = "document_limit"
                    elif sum(len(text.encode("utf-8")) for text in documents.values()) + len(content) > _MAX_CORPUS_BYTES:
                        error = "corpus_limit"
            except UnicodeDecodeError:
                error = "invalid_utf8"
            except ValueError:
                error = "invalid_name"
            upload_id = uuid4().hex
            version_id = None
            document_id = None
            chunk_count = 0
            if error is None:
                documents[name] = source
                publication = self._publish(db, scope, documents, uuid4().hex, uuid4().hex)
                version_id = publication.version.id
                document_id = publication.version.document_ids[name]
                chunk_count = len(_build_sources(documents)[0].chunks)
            db.execute("""INSERT INTO upload_jobs
                (id, kb_id, request_id, content_sha256, name, status, error,
                 version_id, document_id, document_count, chunk_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (upload_id, scope.kb_id, request_id, content_hash, name,
                        "failed" if error else "ready", error, version_id, document_id,
                        len(documents), chunk_count))
            return UploadJob(upload_id, request_id, "failed" if error else "ready", error,
                             version_id, document_id, len(documents), chunk_count)

    def replace_document(self, scope: AccessScope, document_id: str, content: bytes,
                         request_id: str, *, content_sha256: str | None = None) -> UploadJob:
        """Atomically replace one active source while preserving its logical document ID."""
        return self._mutate_document(scope, document_id, request_id, "replace", content,
                                     content_sha256=content_sha256)

    def delete_document(self, scope: AccessScope, document_id: str,
                        request_id: str) -> UploadJob:
        """Publish a new version without the document, including an empty last version."""
        return self._mutate_document(scope, document_id, request_id, "delete", b"")

    def _mutate_document(self, scope: AccessScope, document_id: str, request_id: str,
                         operation: str, content: bytes, *,
                         content_sha256: str | None = None) -> UploadJob:
        if (not isinstance(content, bytes) or not isinstance(document_id, str)
                or not isinstance(request_id, str) or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", request_id)):
            raise ValueError("invalid mutation request")
        content_hash = content_sha256 or hashlib.sha256(content).hexdigest()
        with self._transaction(write=True) as db:
            active = self._authorize(db, scope)
            previous = db.execute("SELECT * FROM upload_jobs WHERE kb_id = ? AND request_id = ?",
                                  (scope.kb_id, request_id)).fetchone()
            if previous is not None:
                if (previous["content_sha256"] != content_hash or previous["name"] != document_id
                        or previous["operation"] != operation):
                    raise ValueError("upload request conflict")
                return self._upload_job(previous)
            version, documents = self._version(db, scope.kb_id, active)
            name = next((name for name, identity in version.document_ids.items()
                         if identity == document_id), None)
            if name is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
            error = None
            if operation == "replace":
                if len(content) > _MAX_UPLOAD_BYTES:
                    error = "too_large"
                else:
                    try:
                        source = content.decode("utf-8-sig", errors="strict")
                    except UnicodeDecodeError:
                        error = "invalid_utf8"
                    else:
                        if not source.strip() or "\x00" in source:
                            error = "invalid_text"
                        elif (sum(len(text.encode("utf-8")) for key, text in documents.items()
                                   if key != name) + len(content) > _MAX_CORPUS_BYTES):
                            error = "corpus_limit"
                        else:
                            documents[name] = source
            else:
                del documents[name]
            version_id = None
            chunk_count = 0
            if error is None:
                publication = self._publish(db, scope, documents, uuid4().hex, uuid4().hex,
                                            allow_empty=True)
                version_id = publication.version.id
                chunk_count = len(_build_sources(documents)[0].chunks)
            upload_id = uuid4().hex
            db.execute("""INSERT INTO upload_jobs
                (id, kb_id, request_id, content_sha256, name, status, error,
                 version_id, document_id, document_count, chunk_count, operation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (upload_id, scope.kb_id, request_id, content_hash, document_id,
                        "failed" if error else "ready", error, version_id, document_id,
                        len(documents), chunk_count, operation))
            return UploadJob(upload_id, request_id, "failed" if error else "ready", error,
                             version_id, document_id, len(documents), chunk_count)

    def get_upload_job(self, principal: str, workspace_id: str, kb_id: str,
                       request_id: str) -> UploadJob:
        with self._transaction() as db:
            self._authorize(db, AccessScope(principal, workspace_id, kb_id))
            row = db.execute("SELECT * FROM upload_jobs WHERE kb_id = ? AND request_id = ?",
                             (kb_id, request_id)).fetchone()
            if row is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
            return self._upload_job(row)

    def inspect_upload_job(self, scope: AccessScope, job_id: str) -> UploadJob:
        with self._transaction() as db:
            self._authorize(db, scope)
            row = db.execute("SELECT * FROM upload_jobs WHERE kb_id = ? AND id = ?",
                             (scope.kb_id, job_id)).fetchone()
            if row is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
            return self._upload_job(row)

    def inspect_document(self, scope: AccessScope, document_id: str) -> dict:
        with self._transaction() as db:
            active = self._authorize(db, scope)
            version, documents = self._version(db, scope.kb_id, active)
            name = next((name for name, identity in version.document_ids.items()
                         if identity == document_id), None)
            if name is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
        evidence, _ = self._restore_sources(version, documents)
        source = unicodedata.normalize("NFC", documents[name].replace("\r\n", "\n").replace("\r", "\n"))
        chunks = [{"id": chunk.id, "start": chunk.start, "end": chunk.end,
                   "text": chunk.text, "context": chunk.context}
                  for chunk in evidence.chunks if chunk.document == name]
        return {"document_id": document_id, "name": name, "version_id": version.id,
                "source": redact_sensitive_source(source), "chunks": chunks}

    def current(self, scope: AccessScope) -> SourceVersion:
        with self._transaction() as db:
            version_id = self._authorize(db, scope)
            return self._version(db, scope.kb_id, version_id)[0]

    def read_bound_document(self, scope: AccessScope, name: str, snapshot: str) -> tuple[SourceVersion, str]:
        """Read one unredacted, citable source from a single authorized active snapshot."""
        with self._transaction() as db:
            version, documents = self._version(db, scope.kb_id, self._authorize(db, scope))
            if version.snapshot != snapshot or name not in documents:
                raise KnowledgeUnavailable("document version unavailable")
            source = unicodedata.normalize("NFC", documents[name].replace("\r\n", "\n").replace("\r", "\n"))
            if redact_sensitive_source(source) != source:
                raise KnowledgeUnavailable("document unavailable")
            return version, source

    def get_job(self, scope: AccessScope, job_id: str) -> PublishedIngestion:
        with self._transaction() as db:
            self._authorize(db, scope)
            row = db.execute("""
                SELECT j.version_id FROM ingestion_jobs j
                JOIN versions v ON v.id = j.version_id
                WHERE j.id = ? AND v.kb_id = ?
            """, (job_id, scope.kb_id)).fetchone()
            if row is None:
                raise KnowledgeUnavailable("knowledge base unavailable")
            return PublishedIngestion(job_id, self._version(db, scope.kb_id, row["version_id"])[0])

    def activate(self, scope: AccessScope, version_id: str) -> None:
        with self._transaction(write=True) as db:
            self._authorize(db, scope)
            version, documents = self._version(db, scope.kb_id, version_id)
            self._restore_sources(version, documents)
            db.execute("UPDATE knowledge_bases SET active_version = ? WHERE id = ?",
                       (version.id, scope.kb_id))

    @staticmethod
    def _restore_sources(version: SourceVersion, documents: dict[str, str]
                         ) -> tuple[EvidenceIndex, SourceHierarchy]:
        evidence, hierarchy = _build_sources(documents)
        if (evidence.snapshot != version.snapshot
                or hierarchy.manifest["fingerprint"] != version.hierarchy_fingerprint):
            raise ValueError("knowledge source identity mismatch")
        return evidence, hierarchy

    def search(self, scope: AccessScope, query: str, *, encoder: CatalogEncoder | None = None,
               reranker: PairScorer | None = None, source_context: bool = False) -> ScopedSearch:
        version, index, manifest = self.open_index(scope, encoder=encoder, reranker=reranker,
                                                   source_context=source_context)
        return ScopedSearch(version, tuple(index.search(query, 4)), manifest)

    def open_index(self, scope: AccessScope, *, encoder: CatalogEncoder | None = None,
                   reranker: PairScorer | None = None, source_context: bool = False):
        """Pin a single authorized publication for all reads in one turn."""
        with self._transaction() as db:
            version_id = self._authorize(db, scope)
            version, documents = self._version(db, scope.kb_id, version_id)
        if reranker is not None and encoder is None:
            raise ValueError("reranker requires hybrid retrieval")
        key = (scope.workspace_id, scope.kb_id, version.id, version.snapshot,
               version.hierarchy_fingerprint, digest(documents),
               id(encoder), getattr(encoder, "revision", None),
               getattr(encoder, "weight_sha256", None), getattr(encoder, "dimension", None),
               id(reranker), getattr(reranker, "revision", None),
               getattr(reranker, "weight_sha256", None), source_context)
        index, manifest = self._indexes.get(key, lambda: self._build_index(
            version, documents, encoder, reranker, source_context))
        manifest.update(workspace_id=scope.workspace_id, kb_id=scope.kb_id,
                        version_id=version.id, source_context=source_context)
        return version, index, manifest

    def _build_index(self, version, documents, encoder, reranker, source_context):
        evidence, hierarchy = self._restore_sources(version, documents)
        index = evidence
        manifest = {"snapshot": version.snapshot, "strategy": "lexical",
                    "hierarchy": version.hierarchy_fingerprint}
        if encoder is not None:
            index = HybridEvidenceIndex(
                evidence, encoder, model_revision=encoder.revision,
                model_sha256=encoder.weight_sha256, dimension=encoder.dimension,
            )
            manifest.update(index.manifest, strategy="hybrid")
        if reranker is not None:
            index = CrossEncoderEvidenceIndex(index, reranker)
            manifest.update(index.manifest, strategy="hybrid_rerank")
        if source_context:
            index = PreparedEvidenceIndex(index, hierarchy)
            manifest.update(index.manifest)
        return index, manifest
