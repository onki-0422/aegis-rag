"""Use explicit customer requirements with the catalog's versioned attributes."""

import re
from dataclasses import dataclass

from aegisrag.catalog_matching import CatalogTable, Requirements
from aegisrag.catalog_planning import plan_use_case
from aegisrag.catalog_requirements import COMPUTER_ATTRIBUTES, extract_requirements
from aegisrag.conversation_state import ConversationState
from aegisrag.conversation_store import Exchange
from aegisrag.support import Source
from aegisrag.tracing import span

ATTRIBUTE_DOCUMENT = "catalog-attributes.txt"
_FOLLOWUP = re.compile(r"刚才|还必须|还要|再加|再补|另外|接着|also|in addition", re.IGNORECASE)
_SHOPPING = re.compile(r"推荐|机型|哪款|想买|合适|筛选|recommend|which model", re.IGNORECASE)
_LIVE_DATA = re.compile(r"今天多少钱|现在多少钱|有货吗|实时库存|现价|current price|in stock", re.IGNORECASE)
_FIELDS = {"graphics": "显卡", **{a.key: a.label for a in COMPUTER_ATTRIBUTES}}
_SPEC_FIELDS = {
    "内存": "memory_gb", "预装内存": "memory_gb", "ram": "memory_gb", "memory": "memory_gb",
    "ssd": "storage_gb", "ssd 容量": "storage_gb", "存储容量": "storage_gb", "ssd capacity": "storage_gb",
    "显卡": "graphics", "gpu": "graphics", "graphics": "graphics",
    "hdmi 接口": "hdmi", "hdmi ports": "hdmi", "usb4 接口": "usb4", "usb4 ports": "usb4",
}
_FIELD_NAMES = "|".join(map(re.escape, _SPEC_FIELDS))
_SPEC_CN = re.compile(
    rf"(?P<target>.+?)(?:\s*的\s*|\s+)(?P<field>{_FIELD_NAMES})\s*(?:是)?(?:多少|什么|几个)[？?。]?",
    re.IGNORECASE,
)
_SPEC_EN = re.compile(
    rf"What (?:is|are) the (?P<field>{_FIELD_NAMES}) (?:of|for) (?P<target>[^?？\r\n]+)[?？]?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CatalogReply:
    reason: str
    message: str
    sources: tuple[Source, ...] = ()


def read_specification(catalog, scope, version, question: str) -> CatalogReply | None:
    query = question.strip()
    chinese = _SPEC_CN.fullmatch(query)
    match = chinese or _SPEC_EN.fullmatch(query)
    if match is None:
        return None
    target = match["target"].strip().casefold()
    field = _SPEC_FIELDS[match["field"].casefold()]
    with span("retrieval"):
        _, text = catalog.read_bound_document(scope, ATTRIBUTE_DOCUMENT, version.snapshot)
    with span("catalog_filter"):
        table = CatalogTable.parse(ATTRIBUTE_DOCUMENT, text)
        candidates = [(family, config, cells) for (family, config), cells in table.rows.items()
                      if target in (family.casefold(), f"{family} ({config})".casefold())]
        if not any(field in cells for _, _, cells in candidates):
            return None
        if len(candidates) > 1:
            choices = "、".join(f"{family} ({config})" for family, config, _ in candidates[:5])
            prompt = (f"请指定配置，例如 {choices}。" if chinese
                      else f"Which configuration do you mean? For example, {choices}.")
            return CatalogReply("catalog_specification_needs_configuration", prompt)
        family, config, cells = candidates[0]
        cell = cells[field]
        label = _FIELDS[field] if chinese else match["field"]
        units = " GB" if field.endswith("_gb") else ""
        return CatalogReply("catalog_specification", f"{family} ({config}) · {label} {cell.value}{units}",
                            (cell.source,))


def recommend(catalog, scope, version, index, store, key, question: str, model) -> CatalogReply | None:
    if ATTRIBUTE_DOCUMENT not in version.document_ids or store is None:
        return None
    if _LIVE_DATA.search(question):
        return CatalogReply("catalog_live_data_missing", "当前配置资料没有实时价格或库存。")
    specification = read_specification(catalog, scope, version, question)
    if specification is not None:
        return specification
    current = extract_requirements(question)
    # The catalog has its own update protocol, while reset clears both session keys.
    key = (*key, "catalog")
    revision, exchanges = store.load(key, index)
    followup = bool(_FOLLOWUP.search(question))
    plan = None
    if current is None or not (_SHOPPING.search(question) or followup) or (
        followup and exchanges and exchanges[-1].state.goal
    ):
        plan = plan_use_case(model, question, tuple(e.question for e in exchanges))
        if plan is None:
            return None
    prior = exchanges if followup or plan and plan.action == "refine" else ()
    hard, preferred = {}, dict(plan.axes) if plan else {}
    for requirement in [*(extract_requirements(e.question) for e in prior), current]:
        if requirement is not None:
            hard.update(requirement.minimum)
            preferred.update(requirement.preferred)
    with span("retrieval"):
        _, text = catalog.read_bound_document(scope, ATTRIBUTE_DOCUMENT, version.snapshot)
    with span("catalog_filter"):
        matches = CatalogTable.parse(ATTRIBUTE_DOCUMENT, text).match(Requirements(hard, preferred))
    sources = []
    labels = []
    candidates = matches[:3]
    unique_best = False
    if plan and matches:
        numeric_axes = tuple(name for name, threshold in plan.axes.items() if threshold > 0)

        def rank(match):
            return (match.preference_count, sum(name in match.cells for name in plan.axes),
                    tuple(match.cells[name].value if name in match.cells else -1 for name in numeric_axes))

        known = [m for m in matches if any(name in m.cells for name in plan.axes)]
        candidates = tuple(sorted(known, key=rank, reverse=True)[:3])
        unique_best = bool(candidates) and (len(candidates) == 1 or rank(candidates[0]) > rank(candidates[1]))
    for match in candidates:
        relevant = set(plan.axes) | hard.keys() | preferred.keys() if plan else _FIELDS
        values = [f"{_FIELDS[attr]} {cell.value}" + (" GB" if attr.endswith("_gb") else "")
                  for attr, cell in match.cells.items() if attr in _FIELDS and attr in relevant]
        labels.append(f"{match.family}（{match.configuration}） · " + "，".join(values))
        sources.extend(cell.source for attr, cell in match.cells.items() if attr in _FIELDS and attr in relevant)
    if plan:
        strategy = "、".join(
            _FIELDS[name] + (f"（参考 {value}" + (" GB" if name.endswith("_gb") else "") + "）" if value else "")
            for name, value in plan.axes.items()
        )
        question_hint = {
            "workload": "你主要玩哪款游戏或用哪款软件，目标分辨率或画质是什么？",
            "target": "你希望达到什么分辨率、画质或其他性能目标？",
            "budget": "你的预算范围是多少？",
            "none": "",
        }[plan.followup]
        if plan.action == "refine" and prior and plan.followup == "workload":
            question_hint = "如果你提供预算，我还可以继续缩小候选范围。"
        if not question_hint and "graphics" in plan.axes and not prior:
            question_hint = "你主要玩哪款游戏，目标分辨率或画质是什么？"
        introduction = f"针对「{plan.goal}」，我会先比较{strategy}。"
        if labels:
            introduction += (f"\n按已知参数优先看 {candidates[0].family}。" if unique_best
                             else "\n现有资料支持比较以下候选。")
            unmatched = [_FIELDS[name] for name, value in plan.axes.items()
                         if value and not any(name in m.cells and m.cells[name].value >= value for m in candidates)]
            shortfall = "\n候选尚未达到参考值的项目：" + "、".join(unmatched) + "。" if unmatched else ""
            reply = CatalogReply("catalog_use_case", introduction + "\n" + "\n".join(labels) +
                                 shortfall + "\n这些是规格对照，实际性能还取决于具体软件、设置和测试。"
                                 + question_hint, tuple(sources))
        else:
            reply = CatalogReply("catalog_needs_details",
                                 introduction + "\n目前资料不足以确认合适配置。" + question_hint)
    elif labels:
        reply = CatalogReply("catalog_options", "符合已提供条件的配置：\n" + "\n".join(labels), tuple(sources))
    else:
        reply = CatalogReply("catalog_no_match", "现有资料没有能确认满足全部条件的配置。")
    state = ConversationState(goal=plan.goal) if plan else ConversationState()
    if not store.save(key, revision, (*prior[-2:], Exchange(question, reply.message[:800], (), state))):
        return CatalogReply("catalog_session_changed", "当前会话发生变化，请重新查询。")
    return reply
