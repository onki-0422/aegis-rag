"""Neutral source-bound wording never escapes the current retrieval/source scope."""

import hashlib

import pytest

from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.semantic_support import SourceAlignmentCatalog, SourceBoundGenerator


class StubModel:
    def __init__(self, output="SUPPORTED"):
        self.output = output
        self.calls = []

    def complete_support_verdict(self, prompt):
        self.calls.append(prompt)
        if isinstance(self.output, BaseException):
            raise self.output
        return self.output


def _source():
    documents = {"devices/guide.md": "清洁说明\nT4测距仪仅可用软布擦拭。"}
    corpus = Corpus.build(documents)
    index = EvidenceIndex(corpus, documents)
    quote = "T4测距仪仅可用软布擦拭。"
    text = index.sources["devices/guide.md"]
    start = text.index(quote)
    payload = {"schema_version": 1, "snapshot": corpus.snapshot, "entries": [{
        "document": "devices/guide.md",
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "start": start, "end": start + len(quote),
        "translation": "The T4 rangefinder may only be wiped with a soft cloth.",
        "aliases": [["distance meter", "rangefinder"]],
    }]}
    return index, payload, quote, start


def test_catalog_binds_current_snapshot_document_and_exact_indexed_span():
    index, payload, quote, start = _source()
    catalog = SourceAlignmentCatalog.from_dict(payload, index)
    alignment = catalog.get("devices/guide.md", start, start + len(quote))
    assert alignment is not None and alignment.source_key == "devices/guide.md"
    assert alignment.translation == "The T4 rangefinder may only be wiped with a soft cloth."

    bad = dict(payload, snapshot="stale")
    with pytest.raises(ValueError, match="snapshot"):
        SourceAlignmentCatalog.from_dict(bad, index)
    bad = dict(payload, entries=[dict(payload["entries"][0], document="other/guide.md")])
    with pytest.raises(ValueError, match="source"):
        SourceAlignmentCatalog.from_dict(bad, index)
    bad = dict(payload, entries=[dict(payload["entries"][0], start=start + 1)])
    with pytest.raises(ValueError, match="source"):
        SourceAlignmentCatalog.from_dict(bad, index)


def test_generator_uses_only_current_hit_and_exact_source_slice():
    index, payload, quote, start = _source()
    catalog = SourceAlignmentCatalog.from_dict(payload, index)
    model = StubModel()
    generator = GroundedGenerator(SourceBoundGenerator(catalog, model), semantic_selection=True)
    hit = Hit(next(chunk for chunk in index.chunks if chunk.start <= start
                   and start + len(quote) <= chunk.end), 1.0, "lexical")
    answer = generator.answer("How should the T4 distance meter be wiped?", [hit])
    assert answer.status == "answered" and answer.reason == "verified_semantic_quote"
    assert answer.answer == quote and len(answer.citations) == 1
    assert (answer.citations[0].start, answer.citations[0].end) == (start, start + len(quote))
    assert generator.last_generations == 1 and len(model.calls) == 1

    model.calls.clear()
    missing = generator.answer("How should the T5 distance meter be wiped?", [hit])
    assert missing.status == "abstained" and generator.last_generations == 0
    assert not model.calls
    no_hit = generator.answer("How should the T4 distance meter be wiped?", [])
    assert no_hit.status == "abstained" and not model.calls


def test_invalid_or_failed_verdict_never_produces_an_answer():
    index, payload, quote, start = _source()
    catalog = SourceAlignmentCatalog.from_dict(payload, index)
    hit = Hit(next(chunk for chunk in index.chunks if chunk.start <= start
                   and start + len(quote) <= chunk.end), 1.0, "lexical")
    for output in ("UNSUPPORTED", "SUPPORTED because T4", TimeoutError("late")):
        model = StubModel(output)
        generator = SourceBoundGenerator(catalog, model)
        if isinstance(output, TimeoutError):
            with pytest.raises(TimeoutError):
                generator.answer("How should the T4 distance meter be wiped?", [hit])
        else:
            answer = generator.answer("How should the T4 distance meter be wiped?", [hit])
            assert answer.status == "abstained" and not answer.citations
        assert generator.last_generations == 1


def test_two_current_retrieved_sources_are_not_merged_into_one_answer():
    index, payload, quote, start = _source()
    duplicate = "backup/guide.md"
    source = index.sources["devices/guide.md"]
    documents = {"devices/guide.md": source, duplicate: source}
    both = EvidenceIndex(Corpus.build(documents), documents)
    payload["snapshot"] = both.snapshot
    entry = payload["entries"][0]
    payload["entries"].append(dict(entry, document=duplicate))
    catalog = SourceAlignmentCatalog.from_dict(payload, both)
    model = StubModel()
    hits = [Hit(chunk, 1.0, "lexical") for chunk in both.chunks
            if chunk.start <= start and start + len(quote) <= chunk.end]
    answer = SourceBoundGenerator(catalog, model).answer(
        "How should the T4 distance meter be wiped?", hits)
    assert (answer.status, answer.reason) == ("abstained", "ambiguous_source_alignment")
    assert not model.calls


def test_english_original_preserves_its_explicit_negation_in_sidecar():
    source = "R5 lantern must not be opened outdoors."
    documents = {"lantern.md": source}
    index = EvidenceIndex(Corpus.build(documents), documents)
    payload = {"schema_version": 1, "snapshot": index.snapshot, "entries": [{
        "document": "lantern.md", "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "start": 0, "end": len(source), "translation": source, "aliases": [],
    }]}
    catalog = SourceAlignmentCatalog.from_dict(payload, index)
    assert catalog.get("lantern.md", 0, len(source)) is not None
