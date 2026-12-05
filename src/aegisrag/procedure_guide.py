"""Source-owned guidance for narrow procedural questions."""

import unicodedata

from aegisrag.support import Source
from aegisrag.tracing import span

PROCEDURE_DOCUMENT = "procedure-guide.txt"


def procedure_source(document: str, text: str, question: str) -> Source | None:
    prompt = unicodedata.normalize("NFKC", question).casefold()
    matches = []
    start = 0
    for line in text.splitlines(keepends=True):
        record = line.rstrip("\n")
        end = start + len(record)
        if record and not record.startswith("#"):
            pattern, separator, claim = record.partition("\t")
            groups = [part.split("|") for part in pattern.casefold().split("+")]
            if (not separator or "\t" in claim or not claim.strip() or len(claim) > 750
                    or not 2 <= len(groups) <= 6 or any(not item.strip() for group in groups for item in group)):
                raise ValueError("invalid procedure record")
            if all(any(term in prompt for term in group) for group in groups):
                matches.append(Source(document, record, claim, end - len(claim), end))
        start += len(line)
    return matches[0] if len(matches) == 1 else None


def read_procedure(catalog, scope, version, question):
    if PROCEDURE_DOCUMENT not in version.document_ids:
        return None
    with span("retrieval"):
        _, text = catalog.read_bound_document(scope, PROCEDURE_DOCUMENT, version.snapshot)
    return procedure_source(PROCEDURE_DOCUMENT, text, question)
