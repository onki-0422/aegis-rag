"""Refresh exact normalized-source offsets for authored Phase 4 case evidence."""

import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/fixtures/phase4/cases.jsonl"
OUTPUT = ROOT / "tests/fixtures/phase4/evidence_spans.json"
POLICIES = ROOT / "examples/synthetic-shop/policies"
ALTERNATE = ROOT / "examples/synthetic-shop/alternate"


def main() -> None:
    rows = []
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        root = ALTERNATE if case.get("corpus") == "alternate" else POLICIES
        turns = []
        for turn in case["turns"]:
            sources = []
            for document, quote in turn["evidence"]:
                text = (root / document).read_text(encoding="utf-8")
                text = unicodedata.normalize(
                    "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
                )
                start = text.index(quote)
                sources.append(
                    {
                        "document": document,
                        "start": start,
                        "end": start + len(quote),
                        "quote": quote,
                    }
                )
            turns.append({"sources": sources})
        rows.append({"id": case["id"], "turns": turns})
    OUTPUT.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
