"""Source-quoted fallback when a small local model misses an answer."""

import re
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

from aegisrag.baseline import Generator
from aegisrag.contracts import AnswerResult, Citation
from aegisrag.dialogue import source_choice
from aegisrag.retrieval.lexical import Hit, keyword_query, support_tokens
from aegisrag.tracing import span

_SENTENCE = re.compile(r"[^。；\n]+[。；]?")
_QUESTION = re.compile(r"[？?]")
_QUANTITY = re.compile(
    r"\d+\s*(?:个)?(?:工作日|自然日|天|个月|月|元|张|支|分钟|days?|months?)",
    re.IGNORECASE,
)
_MONEY_TOPIC = re.compile(r"罚款|费用|收费|价格|价钱|\b(?:fee|fine|price|cost)\b", re.IGNORECASE)
_AMOUNT_ASK = re.compile(r"多少|几元|金额|\bhow much\b", re.IGNORECASE)
_DURATION_ASK = re.compile(r"多少(?:天|日|周|月|年|分钟|小时)|\bhow (?:long|many days)\b", re.IGNORECASE)
_MONEY_EVIDENCE = re.compile(
    r"[¥￥$]\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:元|美元|欧元|英镑|USD|EUR|RMB|dollars?|euros?)"
    r"|免费|不(?:收|需要)(?:取)?(?:任何)?(?:费|罚款)|无(?:需|任何)?(?:费用|罚款)",
    re.IGNORECASE,
)
_CONDITION_REQUEST = re.compile(
    r"\b(?:if|when|unless|after|before|condition|except)\b|若|如果|当|后|前|条件|例外",
    re.IGNORECASE,
)
_NEGATIVE_CLAUSE = re.compile(r"\b(?:not|cannot|never|no)\b|不(?:可|能|支持|会)|无法", re.IGNORECASE)
_GAP = re.compile(r"本资料(?:不提供|没有|未定义|不承诺)|不能.*查询|不在本资料中承诺")
_STOCK_TOPIC = re.compile(r"\b(?:stock|inventory|availability)\b|库存|剩余数量|还剩多少", re.IGNORECASE)
_LIVE_OR_COUNT = re.compile(r"\b(?:now|currently|right now|live|how many|how much)\b|实时|现在|还剩多少|余量", re.IGNORECASE)
_CURRENT_AVAILABLE_COUNT = re.compile(
    r"(?:今天|现在|目前|此刻|实时).{0,24}(?:还有|还剩|尚有|剩余|剩下)"
    r".{0,8}(?:多少|几)\s*[本件个台份张套册支辆座把盒部块]"
)
_MODEL_CODE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{1,6}[- ]?\d+(?:[- ]?[A-Z][A-Z0-9-]*)?(?![A-Za-z0-9])"
)
_STOP = {
    "什么", "多少", "多久", "怎么", "可以", "是否", "请问", "这个", "那个", "商品",
    "a", "an", "the", "i", "my", "your", "is", "are", "do", "does", "can",
    "what", "which", "when", "where", "how", "for", "to", "of", "in",
    "on", "with", "after", "and", "or", "this", "that", "it", "another",
    "should", "could", "would", "please", "me", "our", "we", "you",
    "was", "were", "has", "have", "had", "be", "been", "help", "pc", "mini",
}


def _normalize_query(text: str) -> str:
    return (
        text.replace("不足", "未满")
        .replace("快递", "承运商")
        .replace("收到商品时再付款", "货到付款")
        .replace("收货时付款", "货到付款")
        .replace("没拆封", "未拆封")
        .replace("十四天", "14天")
        .replace("还可以", "仍可")
        .replace("支一盒", "支装")
        .replace("拆开单买", "单支销售")
        .replace("摔坏", "摔损")
        .replace("验收过", "核验通过")
        .replace("报修", "保修申请")
        .replace("交什么", "需提供")
    )


def _terms(text: str) -> set[str]:
    text = _normalize_query(text)
    aliases = {"shipped": "ship", "shipping": "ship", "ships": "ship"}
    return {
        aliases.get(token, token)
        for token in support_tokens(text)
        if len(token) >= 2
    } - _STOP


def _characters(text: str) -> set[str]:
    return set(re.findall(r"[\u3400-\u9fff]", text)) - set("的了是在有和个吗呢请问")


def _query_terms(text: str) -> set[str]:
    """Remove conversational phrasing without dropping requested facts or negation."""
    text = keyword_query(text)
    return {term for term in _terms(text) if not re.fullmatch(r"[\u3400-\u9fff]{3,}", term)}


def _model_codes(text: str) -> set[str]:
    return {
        match.group().replace(" ", "").replace("-", "").casefold()
        for match in _MODEL_CODE.finditer(text)
    }


def _supports_detail(query: str, quote: str, context: str) -> bool:
    detail_terms = _query_terms(query) - _terms(context)
    return not detail_terms or bool(detail_terms & _terms(quote))


def _asks_money_amount(query: str) -> bool:
    """Guard explicit money amounts from unrelated duration/count quotes."""
    return bool(_MONEY_TOPIC.search(query) and _AMOUNT_ASK.search(query)
                and not _DURATION_ASK.search(query))


@dataclass(frozen=True)
class _Candidate:
    hit: Hit
    retrieval_rank: int
    text: str
    start: int
    terms: frozenset[str]
    content_terms: frozenset[str]

    @property
    def citation(self) -> Citation:
        return Citation(
            self.text, self.hit.chunk.id, self.start, self.start + len(self.text)
        )

    @property
    def choice(self):
        return source_choice([SimpleNamespace(claim=self.text, document=self.hit.chunk.document,
                                              start=self.start, end=self.start + len(self.text))])


def _candidates(hits: list[Hit]) -> list[_Candidate]:
    candidates = []
    seen = set()
    for retrieval_rank, hit in enumerate(hits, 1):
        matches = (
            (re.match(r"[\s\S]+", hit.chunk.text),)
            if re.search(r"(?m)^\?{1,2} ", hit.chunk.text)
            else _SENTENCE.finditer(hit.chunk.text)
        )
        for match in matches:
            raw = match.group()
            text = raw.strip(" #\t\r")
            if not text:
                continue
            if text.endswith(("?", "？")) or (text.endswith(":") and "?" in text):
                continue
            start = hit.chunk.start + match.start() + raw.index(text)
            key = (hit.chunk.document, start, text)
            if key not in seen:
                seen.add(key)
                candidates.append(
                    _Candidate(
                        hit, retrieval_rank, text, start,
                        frozenset(_terms(text + " " + hit.chunk.context)),
                        frozenset(_terms(text)),
                    )
                )
    return candidates


def _best(
    query: str, candidates: list[_Candidate], used: set[_Candidate], context: str = ""
):
    terms = _query_terms(query)
    context_terms = _terms(context)
    characters = _characters(keyword_query(query))
    available = [
        candidate
        for candidate in candidates
        if candidate not in used and not _GAP.search(candidate.text)
    ]
    # An article's subject alone cannot establish an undocumented requested detail.
    available = [
        candidate for candidate in available
        if _supports_detail(query, candidate.text, candidate.hit.chunk.context)
    ]
    query_models = _model_codes(query)
    if query_models:
        matching_models = [
            candidate
            for candidate in available
            if not (candidate_models := _model_codes(candidate.text))
            or query_models & candidate_models
        ]
        if not matching_models:
            return None
        available = matching_models
    location_query = bool(
        re.search(r"\bwhere\b.*\b(?:check|find|look)\b", query, re.IGNORECASE)
    )
    if location_query:
        locations = [
            candidate for candidate in available
            if re.search(r"\b(?:check|find|look)\s+(?:in|on|at)\b", candidate.text, re.IGNORECASE)
        ]
        if locations:
            available = locations
    if re.search(r"\bafter\b.*\bship(?:s|ped)?\b", query, re.IGNORECASE):
        shipped = [
            candidate
            for candidate in available
            if re.search(r"\bship(?:s|ped)\b", candidate.text, re.IGNORECASE)
        ]
        if shipped:
            available = shipped
    numbers = set(re.findall(r"(?<![A-Za-z])\d+(?![A-Za-z])", _normalize_query(query)))
    if numbers:
        matching = [
            candidate
            for candidate in available
            if numbers <= set(re.findall(r"\d+", candidate.text))
        ]
        if matching:
            available = matching
    if any(marker in query for marker in ("多久", "保修期", "期限", "多少", "几")) or re.search(
        r"\b(?:how soon|how long|when)\b", query, re.IGNORECASE
    ):
        quantified = [candidate for candidate in available if _QUANTITY.search(candidate.text)]
        if quantified:
            available = quantified
    if "工作日" in query and any(
        marker in query for marker in ("星期", "周末", "周日", "算进去")
    ):
        definitions = [
            candidate
            for candidate in available
            if "工作日指" in candidate.text or "周一至周五" in candidate.text
        ]
        if definitions:
            available = definitions
    if "摔损" in _normalize_query(query) or "进水" in query:
        exclusions = [
            candidate
            for candidate in available
            if "摔损" in candidate.text or "进水" in candidate.text
        ]
        if exclusions:
            available = exclusions
    if "质量问题" in query and "非质量问题" not in query:
        qualified = [
            candidate for candidate in available if "非质量问题" not in candidate.text
        ]
        if qualified:
            available = qualified
    if "已经进入发货处理" in query:
        after_processing = [
            candidate
            for candidate in available
            if "进入发货处理前" not in candidate.text
        ]
        if after_processing:
            available = after_processing
    if any(marker in query for marker in ("交什么", "提供什么", "哪些材料")):
        requirements = [
            candidate
            for candidate in available
            if any(marker in candidate.text for marker in ("需提供", "提交", "材料"))
        ]
        if requirements:
            available = requirements
    eligible = [
        candidate
        for candidate in available
        if len(terms & candidate.terms) >= 2
        or bool(terms & candidate.content_terms)
        or (location_query and len(terms & candidate.content_terms) >= 1)
        or (
            context
            and len(terms & candidate.terms) >= 1
            and len(context_terms & candidate.terms) >= 2
        )
        or (numbers and numbers <= set(re.findall(r"\d+", candidate.text)))
    ]
    if eligible:
        available = eligible
    frequencies = Counter(
        token for candidate in available for token in candidate.terms
    )
    ranked = sorted(
        available,
        key=lambda candidate: (
            -len(terms & candidate.content_terms),
            -(
                2 * sum(1 / frequencies[token] for token in terms & candidate.terms)
                + sum(
                    1 / frequencies[token]
                    for token in context_terms & candidate.terms
                )
            ),
            -len(characters & _characters(candidate.text)),
            candidate.retrieval_rank,
            candidate.start,
        ),
    )
    if ranked and (
        len(terms & ranked[0].terms) >= 2
        or bool(terms & ranked[0].content_terms)
        or (location_query and len(terms & ranked[0].content_terms) >= 1)
        or (
            context
            and len(terms & ranked[0].terms) >= 1
            and len(context_terms & ranked[0].terms) >= 2
        )
        or (numbers and numbers <= set(re.findall(r"\d+", ranked[0].text)))
    ):
        return ranked[0]
    return None


def extract(query: str, hits: list[Hit]) -> AnswerResult:
    """Quote up to two source sentences selected by lexical coverage."""
    candidates = _candidates(hits)
    if "；追问：" in query:
        context, current = query.rsplit("；追问：", 1)
    else:
        context, current = "", query
    # A request for information already supplied is not an answer to the original question.
    candidates = [c for c in candidates if not (c.choice and c.choice.extract(query))]
    if _asks_money_amount(current):
        candidates = [c for c in candidates if _MONEY_EVIDENCE.search(c.text)]
        if not candidates:
            return AnswerResult(1, "abstained", None, (), "no_supported_sentence")
    query_models = _model_codes(current) or _model_codes(context)
    if query_models:
        candidates = [
            candidate for candidate in candidates
            if not (candidate_models := _model_codes(candidate.text))
            or query_models & candidate_models
        ]
    if ((_STOCK_TOPIC.search(current) and _LIVE_OR_COUNT.search(current))
            or _CURRENT_AVAILABLE_COUNT.search(current)):
        return AnswerResult(1, "abstained", None, (), "no_live_inventory")
    if any(marker in current for marker in ("库存", "剩余数量", "还剩多少")) and not any(
        any(marker in candidate.text for marker in ("库存", "剩余", "现存"))
        for candidate in candidates
    ):
        return AnswerResult(1, "abstained", None, (), "no_supported_sentence")
    if any(
        _GAP.search(candidate.text)
        and (
            len(_terms(current) & candidate.content_terms) >= 2
            or ("库存" in current and "库存" in candidate.text)
        )
        for candidate in candidates
    ):
        return AnswerResult(1, "abstained", None, (), "documented_policy_gap")
    clauses = [clause.strip() for clause in _QUESTION.split(current) if clause.strip()]
    if len(clauses) == 1 and "，" in current:
        parts = [part.strip() for part in current.split("，") if part.strip()]
        if len(parts) == 2 and any(marker in parts[0] for marker in ("什么", "谁", "多少", "多久")):
            clauses = parts
    selected: list[_Candidate] = []
    used: set[_Candidate] = set()
    for clause in clauses[:2]:
        best = None
        if any(marker in clause for marker in ("满", "第")):
            numbers = re.findall(r"\d+", _normalize_query(clause))
            boundary = [
                candidate
                for candidate in candidates
                if candidate not in used
                and any(
                    re.search(rf"第\s*{number}\s*天", candidate.text)
                    for number in numbers
                )
            ]
            if boundary:
                best = _best(clause, boundary, used, context)
        if best is None:
            best = _best(clause, candidates, used, context)
        if best is not None:
            selected.append(best)
            used.add(best)
    if len(clauses) <= 1 and selected and any(
        marker in current for marker in ("和", "以及", "、")
    ):
        covered = selected[0].terms
        extra = sorted(
            (candidate for candidate in candidates if candidate not in used),
            key=lambda candidate: (
                -len((_terms(current) & candidate.terms) - covered),
                candidate.retrieval_rank,
            ),
        )
        if extra and len((_terms(current) & extra[0].terms) - covered) >= 2:
            selected.append(extra[0])
    if (len(selected) == 1 and _CONDITION_REQUEST.search(current)
            and selected[0].hit.method in {"parent_merge", "neighbor_context"}):
        first = selected[0]
        complements = [
            candidate for candidate in candidates
            if candidate not in used and candidate.hit.chunk.id == first.hit.chunk.id
            and bool(_NEGATIVE_CLAUSE.search(candidate.text))
            != bool(_NEGATIVE_CLAUSE.search(first.text))
            and _query_terms(current) & candidate.content_terms
        ]
        if complements:
            selected.append(min(complements, key=lambda candidate: candidate.start))
            selected.sort(key=lambda candidate: candidate.start)
    if not selected or any(_GAP.search(candidate.text) for candidate in selected):
        return AnswerResult(1, "abstained", None, (), "no_supported_sentence")
    answer = " ".join(candidate.text for candidate in selected)
    return AnswerResult(
        1, "answered", answer, tuple(candidate.citation for candidate in selected),
        "extractive_fallback",
    )


class GroundedGenerator:
    """Try the configured model, then quote retrieved policy when it is incomplete."""

    def __init__(self, model: Generator, *, semantic_selection: bool = False):
        self.model = model
        self.semantic_selection = semantic_selection

    @property
    def required_generations(self) -> int:
        return self.model.required_generations if self.semantic_selection else 1

    @property
    def last_generations(self) -> int:
        return self.model.last_generations if self.semantic_selection else 1

    def answer(self, query: str, hits: list[Hit]) -> AnswerResult:
        with span("generation") as generation:
            generated = self.model.answer(query, hits)
            generation.annotate(result_status=generated.status)
        fallback = extract(query, hits)
        current = query.rsplit("；追问：", 1)[-1]
        if self.semantic_selection:
            if fallback.reason in {"documented_policy_gap", "no_live_inventory"}:
                return fallback
            if generated.status != "answered":
                return generated
            chunks = {hit.chunk.id: hit.chunk for hit in hits}
            if (generated.reason != "verified_semantic_quote"
                    or len(generated.citations) != 1 or generated.answer != generated.citations[0].claim):
                return AnswerResult(1, "abstained", None, (), "invalid_semantic_choice")
            citation = generated.citations[0]
            chunk = chunks.get(citation.chunk_id)
            if (chunk is None or citation.start < chunk.start or citation.end > chunk.end
                    or chunk.text[citation.start - chunk.start:citation.end - chunk.start]
                    != citation.claim):
                return AnswerResult(1, "abstained", None, (), "invalid_semantic_choice")
            if _asks_money_amount(current) and not _MONEY_EVIDENCE.search(citation.claim):
                return AnswerResult(1, "abstained", None, (), "no_supported_sentence")
            context = query.rsplit("；追问：", 1)[0] if "；追问：" in query else ""
            query_models = _model_codes(current) or _model_codes(context)
            answer_models = _model_codes(generated.answer)
            if query_models and answer_models and not query_models & answer_models:
                return AnswerResult(1, "abstained", None, (), "no_supported_sentence")
            choice = source_choice([SimpleNamespace(
                claim=citation.claim, document=chunk.document, start=citation.start,
                end=citation.end,
            )])
            if choice and choice.extract(query) is not None:
                return AnswerResult(1, "abstained", None, (), "needs_clarification")
            return generated
        if (_asks_money_amount(current) and generated.status == "answered"
                and not generated.citations):
            return fallback
        if (_asks_money_amount(current) and generated.status == "answered"
                and any(not _MONEY_EVIDENCE.search(citation.claim)
                        for citation in generated.citations)):
            return fallback
        if generated.status == "error":
            if fallback.status == "answered":
                return AnswerResult(
                    1,
                    "answered",
                    fallback.answer,
                    fallback.citations,
                    "extractive_after_model_error",
                )
            return generated
        if fallback.reason in {"documented_policy_gap", "no_live_inventory"}:
            return fallback
        if generated.status == "answered" and generated.answer:
            chunks = {hit.chunk.id: hit.chunk for hit in hits}
            choice = source_choice([SimpleNamespace(
                claim=c.claim, document=chunks[c.chunk_id].document, start=c.start, end=c.end,
            ) for c in generated.citations if c.chunk_id in chunks])
            if choice and choice.extract(query) is not None:
                return fallback
            if any(
                citation.chunk_id in chunks
                and not _supports_detail(
                    current, citation.claim, chunks[citation.chunk_id].context,
                )
                for citation in generated.citations
            ):
                return fallback
            query_models = _model_codes(query)
            answer_models = _model_codes(generated.answer)
            if query_models and answer_models and not query_models & answer_models:
                return fallback
        if fallback.status != "answered":
            if generated.status == "answered" and generated.answer and len(generated.answer) >= 12:
                return generated
            return fallback
        if generated.status != "answered" or not generated.answer:
            return fallback
        if len(fallback.citations) > 1:
            return fallback
        if generated.answer not in fallback.answer:
            return generated if len(generated.answer) >= 12 else fallback
        if len(generated.answer) < 12 and not _QUANTITY.search(generated.answer):
            return fallback
        if len(generated.answer) < 0.6 * len(fallback.answer):
            return fallback
        if (
            "after" in query.casefold()
            and "within" in fallback.answer.casefold()
            and "within" not in generated.answer.casefold()
        ):
            return fallback
        if any(marker in query for marker in ("多久", "多少", "几", "期限")) and not (
            _QUANTITY.search(generated.answer)
        ):
            return fallback
        if any(marker in query for marker in ("有没有", "能不能", "是否", "吗")) and not any(
            marker in generated.answer for marker in ("不", "可", "支持", "含", "有", "无")
        ):
            return fallback
        return generated
