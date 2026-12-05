"""Extract explicit numeric requirements for a configured attribute vocabulary."""

import re
from dataclasses import dataclass

from aegisrag.catalog_matching import Requirements


@dataclass(frozen=True)
class Attribute:
    key: str
    label: str
    expression: re.Pattern
    scales: dict[str, int]
    default: int = 1


COMPUTER_ATTRIBUTES = (
    Attribute("memory_gb", "预装内存", re.compile(
        r"(?P<count>\d{1,4})\s*(?P<unit>GB|TB)\s*(?:内存|RAM)", re.IGNORECASE), {"GB": 1, "TB": 1000}),
    Attribute("storage_gb", "SSD", re.compile(
        r"(?P<count>\d{1,4})\s*(?P<unit>GB|TB)\s*(?:SSD|存储|硬盘)", re.IGNORECASE), {"GB": 1, "TB": 1000}),
    Attribute("hdmi", "HDMI 接口", re.compile(
        r"(?:(?P<count>[一二两三四\d])\s*(?:台|个|路|x|×)\s*(?:只支持\s*)?)?HDMI(?:\s*(?:的)?显示器)?"
        r"(?![A-Za-z0-9])", re.IGNORECASE), {}),
    Attribute("usb4", "USB4 接口", re.compile(r"USB\s*4(?![A-Za-z0-9])", re.IGNORECASE), {}),
)
_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4}
_PREFERENCE = re.compile(r"(?:最好|优先|prefer|ideally)", re.IGNORECASE)
_UNSUPPORTED = re.compile(r"不要|不用|不需要|去掉|最多|不要超过|低于|小于|恰好|exactly|at most|don't|without",
                          re.IGNORECASE)


def extract_requirements(question: str, attributes=COMPUTER_ATTRIBUTES) -> Requirements | None:
    """Only take this path for bounded positive minimums; use general QA otherwise."""
    if _UNSUPPORTED.search(question):
        return None
    minimum, preferred = {}, {}
    for clause in re.split(r"[，。；;！？?!]", question):
        for attribute in attributes:
            for match in attribute.expression.finditer(clause):
                captures = match.groupdict()
                count = captures.get("count")
                if count is None:
                    value = attribute.default
                elif count in _NUMBERS:
                    value = _NUMBERS[count]
                else:
                    value = int(count)
                if unit := captures.get("unit"):
                    value *= attribute.scales[unit.upper()]
                if value < 1:
                    return None
                chosen = preferred if _PREFERENCE.search(clause[:match.start()]) else minimum
                chosen[attribute.key] = max(value, chosen.get(attribute.key, 0))
    return Requirements(minimum, preferred) if minimum or preferred else None
