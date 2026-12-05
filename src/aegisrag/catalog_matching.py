"""Compare bounded numeric catalog attributes within one configuration at a time."""

import re
from dataclasses import dataclass, field

from aegisrag.support import Source

_FIELD = re.compile(r"[a-z][a-z0-9_]{0,31}")


@dataclass(frozen=True)
class Requirements:
    minimum: dict[str, int]
    preferred: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CatalogCell:
    value: int | str
    source: Source


@dataclass(frozen=True)
class CatalogMatch:
    family: str
    configuration: str
    cells: dict[str, CatalogCell]
    preference_count: int


@dataclass(frozen=True)
class CatalogTable:
    rows: dict[tuple[str, str], dict[str, CatalogCell]]

    @classmethod
    def parse(cls, document: str, text: str):
        rows = {}
        start = 0
        for line in text.splitlines(keepends=True):
            record = line.rstrip("\n")
            end = start + len(record)
            if record and not record.startswith("#"):
                fields = record.split("\t")
                if (len(fields) != 4 or any(not part.strip() or len(part) > 160 for part in fields[:2])
                        or not _FIELD.fullmatch(fields[2])):
                    raise ValueError("invalid catalog attribute")
                family, configuration, attribute, value = fields
                if attribute == "graphics" and 1 <= len(value.strip()) <= 120:
                    parsed_value = value
                elif attribute != "graphics" and re.fullmatch(r"[0-9]{1,8}", value):
                    parsed_value = int(value)
                else:
                    raise ValueError("invalid catalog attribute value")
                cells = rows.setdefault((family, configuration), {})
                if attribute in cells:
                    raise ValueError("duplicate configuration attribute")
                cells[attribute] = CatalogCell(parsed_value, Source(document, record, record, start, end))
            start += len(line)
        if not rows or len(rows) > 100 or any(len(cells) > 24 for cells in rows.values()):
            raise ValueError("catalog outside supported bounds")
        return cls(rows)

    def match(self, requirements: Requirements) -> tuple[CatalogMatch, ...]:
        def satisfied(cells, attribute, minimum):
            return attribute in cells and (minimum == 0 or
                                           isinstance(cells[attribute].value, int) and cells[attribute].value >= minimum)

        matches = []
        for (family, configuration), cells in self.rows.items():
            if all(satisfied(cells, name, value) for name, value in requirements.minimum.items()):
                preferred = sum(satisfied(cells, name, value) for name, value in requirements.preferred.items())
                matches.append(CatalogMatch(family, configuration, cells, preferred))
        return tuple(sorted(matches, key=lambda match: -match.preference_count))
