"""NFC/LF corpus snapshots and deterministic Unicode-token BM25 retrieval."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi


def digest(*parts: object) -> str:
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def policy_tokens(text: str) -> list[str]:
    """Also match adjacent Han character pairs in unsegmented customer questions."""
    words = tokens(text)
    # Unicode \w joins Han and ASCII; retain the original token and expose embedded identifiers.
    for word in tuple(words):
        if re.search(r"[\u3400-\u9fff]", word):
            words.extend(re.findall(r"[a-z][a-z0-9]*", word))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        if len(run) > 2:
            words.extend(run[i : i + 2] for i in range(len(run) - 1))
    return words


def support_tokens(text: str) -> list[str]:
    """Fold common English inflections while retaining Han pair matching."""
    result = []
    variants = {
        "supported": "support", "supporting": "support", "returned": "return",
        "received": "receive", "used": "use", "charged": "charge",
        "cpus": "cpu", "recommended": "recommend", "recommendation": "recommend",
        "ships": "ship", "shipped": "ship", "shipping": "ship",
    }
    for word in policy_tokens(text):
        word = variants.get(word, word)
        if word == "preferred":
            word = "prefer"
        if word.isascii() and len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word.isascii() and len(word) > 8 and word.endswith("ation"):
            word = word[:-5]
        result.append(word)
    return result


def keyword_query(text: str) -> str:
    """Normalize conversational question phrasing; retain facts, model codes and negation."""
    text = re.sub(r"^(?:另外|换个问题|还有个问题|新问题|another question)[，,:：\s]*", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"能告诉我|想了解|了解一下|请问|一下|到底|大概|多长时间|多少年|几年|多久|是什么|时间|我想|要怎么做|怎么做|怎么办|怎么处理|[吗呢呀啊]",
        " ", text,
    )
    return re.sub(r"(^|\s)能(?=[\u3400-\u9fff])", r"\1", text)


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    revision: str
    start: int
    end: int
    text: str
    context: str = ""


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    method: str


@dataclass(frozen=True)
class Corpus:
    snapshot: str
    chunks: tuple[Chunk, ...]

    @classmethod
    def build(
        cls, documents: Mapping[str, str], size: int = 512, overlap: int = 64
    ) -> "Corpus":
        if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
            raise ValueError("expected chunk size > overlap >= 0")
        config = ("nfc-lf-v1", size, overlap)
        chunks = []
        revisions = []
        for name, raw in sorted(documents.items()):
            text = unicodedata.normalize(
                "NFC", raw.replace("\r\n", "\n").replace("\r", "\n")
            )
            revision = digest(text)
            revisions.append((name, revision))
            for start in range(0, len(text), size - overlap):
                end = min(start + size, len(text))
                part = text[start:end]
                if part.strip():
                    chunks.append(
                        Chunk(
                            digest(config, name, revision, start, end),
                            name,
                            revision,
                            start,
                            end,
                            part,
                        )
                    )
                if end == len(text):
                    break
        return cls(digest(config, revisions), tuple(chunks))


def read_documents(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise ValueError("source must be a directory")
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(root.rglob("*"))
        if path.suffix.lower() in {".md", ".txt"}
        and not path.is_symlink()
        and path.is_file()
        and path.resolve().is_relative_to(root.resolve())
    }


def check_k(k: int) -> None:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")


class LexicalIndex:
    def __init__(
        self, corpus: Corpus, *, tokenize: Callable[[str], list[str]] = tokens
    ):
        self.snapshot = corpus.snapshot
        self.chunks = corpus.chunks
        self._tokenize = tokenize
        words = [tokenize(c.text) for c in self.chunks]
        self._terms = [set(row) for row in words]
        self._model = BM25Okapi(words) if any(words) else None

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        words = self._tokenize(query)
        if self._model is None or not words:
            return []
        scores = self._model.get_scores(words)
        hits = [
            Hit(c, float(s), "lexical")
            for c, terms, s in zip(self.chunks, self._terms, scores, strict=True)
            if not terms.isdisjoint(words)
        ]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:k]
