"""Request-local observations; no stored traces or invented execution stages."""

import re
from contextvars import ContextVar
from time import perf_counter

from aegisrag.redaction import redact

events: ContextVar[list | None] = ContextVar("execution_events", default=None)


def safe(value):
    if isinstance(value, str):
        return redact(re.sub(
            r"(?i)(bearer\s+|(?:password|secret|api_key|token)\s*[=:]\s*)\S+",
            r"\1[REDACTED]", value,
        ))
    if isinstance(value, dict):
        return {key: safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    return value


def record(stage, **data):
    target = events.get()
    if target is not None:
        target.append(safe({"sequence": len(target) + 1, "stage": stage, **data}))


class ObservedIndex:
    def __init__(self, index):
        self.index = index
        self.snapshot = index.snapshot

    @property
    def chunks(self):
        return getattr(self.index, "chunks", ())

    @property
    def search_candidates(self):
        return getattr(self.index, "search_candidates", None)

    def restore_chunk(self, identity):
        resolver = getattr(self.index, "restore_chunk", None)
        return resolver(identity) if resolver else None

    def search(self, query, k):
        started = perf_counter()
        try:
            hits = self.index.search(query, k)
        except Exception:
            record("retrieval", status="error", elapsed_ms=(perf_counter()-started)*1000)
            raise
        record("retrieval", status="completed", elapsed_ms=(perf_counter()-started)*1000,
               query=query, candidates=[{
                   "document": h.chunk.document, "chunk_id": h.chunk.id,
                   "score": h.score, "method": h.method,
                   "start": h.chunk.start, "end": h.chunk.end, "text": h.chunk.text,
               } for h in hits])
        return hits


class ObservedGenerator:
    def __init__(self, generator):
        self.generator = generator

    def answer(self, query, hits):
        started = perf_counter()
        try:
            result = self.generator.answer(query, hits)
        except Exception:
            record("generation", status="error", elapsed_ms=(perf_counter()-started)*1000)
            raise
        from aegisrag.baseline import CitedReply

        evidence = result.evidence if isinstance(result, CitedReply) else result
        record("generation", status=evidence.status, reason=evidence.reason,
               elapsed_ms=(perf_counter()-started)*1000)
        return result


def instrument(service):
    # Install once, not on each request. ContextVars keep simultaneous callers apart.
    chain = service.chain
    chain.indexes = {name: index if isinstance(index, ObservedIndex) else ObservedIndex(index)
                     for name, index in chain.indexes.items()}
    if not isinstance(chain.generator, ObservedGenerator):
        chain.generator = ObservedGenerator(chain.generator)


def manifest(service):
    index = next(iter(service.chain.indexes.values()))
    index = index.index if isinstance(index, ObservedIndex) else index
    chunks = getattr(index, "chunks", ())
    return safe({
        "schema_version": 1, "kind": "loaded_snapshot", "snapshot": service.snapshot,
        "method": service.chain.strategy, "index": type(index).__name__,
        "chunk_count": len(chunks), "documents": sorted({c.document for c in chunks}),
        "preparation": getattr(service, "preparation", []),
        "modules": [
            {"path": path, "purpose": purpose} for path, purpose in (
                ("src/aegisrag/cli.py", "导入文档、规范化并创建快照"),
                ("src/aegisrag/conversation.py", "保留会话上下文、处理澄清与追问"),
                ("src/aegisrag/dialogue.py", "通用问题状态与可选的资料依据澄清配置"),
                ("src/aegisrag/retrieval/evidence.py", "关键词检索与原文位置映射"),
                ("src/aegisrag/grounded.py", "模型回答与有依据的原文回退"),
                ("src/aegisrag/support.py", "验证引用并组装回复"),
                ("src/aegisrag/api.py", "提供独立 HTTP 服务"),
            )],
    })
