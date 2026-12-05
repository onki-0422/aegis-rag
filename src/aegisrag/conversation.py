"""In-memory, session-scoped turn handling for a configured knowledge base."""

import re
from dataclasses import dataclass
from threading import RLock

from aegisrag.assistant import AssistantRuntime
from aegisrag.baseline import generation_requirement
from aegisrag.contracts import AnswerResult, Budget, Citation, QueryRequest
from aegisrag.dialogue import (
    ClarificationField,
    DialogueProfile,
    Issue,
    empty_view,
    source_choice,
)
from aegisrag.support import Source, SupportChain, SupportResponse

_FOLLOWUP = re.compile(
    r"(它|这个|那个|这些|那些|上述|之前|^那(?:么)?|^还是|^仍然|^还没|\b(?:it|that|those|them|this)\b)",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"[?？]|怎么|多久|多少|是否|什么|哪里|为何|"
    r"\b(?:what|when|where|why|how|can|could|does|do|is|are)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConversationTurn:
    session_id: str
    question: str
    resolved_query: str | None
    response: SupportResponse
    dialogue: dict | None = None


class ConversationService:
    """Resolve a follow-up from the session's own user words, then query fresh evidence."""

    def __init__(self, chain: SupportChain, *, config_id: str = "local",
                 profile: DialogueProfile | None = None, assistant: AssistantRuntime | None = None) -> None:
        if not chain.indexes:
            raise ValueError("conversation requires an index")
        self.chain = chain
        self.snapshot = next(iter(chain.indexes.values())).snapshot
        self.config_id = config_id
        self.profile = profile
        self.assistant = assistant
        required = generation_requirement(chain.generator)
        self.default_budget = Budget(1 + required, 1, required)
        self._issues: dict[str, Issue] = {}
        self._sessions: dict[str, list[ConversationTurn]] = {}
        self._lock = RLock()

    def turn(
        self,
        session_id: str,
        question: str,
        *,
        budget: Budget | None = None,
    ) -> ConversationTurn:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be nonempty text")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be nonempty text")
        with self._lock:
            existing = self._issues.get(session_id)
            feedback_text = re.sub(r"[。！!？?\s]+$", "", question)
            control = ({"已解决": "resolved", "解决了": "resolved", "问题解决了": "resolved",
                        "好了谢谢": "resolved", "问其他问题": "new_topic", "我还有其他问题": "new_topic",
                        "换个问题": "new_topic"}.get(feedback_text))
            if existing and not existing.pending and control:
                state = self.feedback(session_id, control)
                message = "已结束当前问题。" if control == "resolved" else "请告诉我新的问题。"
                response = SupportResponse(AnswerResult(1, "abstained", None, (), "task_" + control),
                                           message, (), 0, 0)
                turn = ConversationTurn(session_id, question, None, response, state)
                self._sessions.setdefault(session_id, []).append(turn)
                return turn
            history = self._sessions.setdefault(session_id, [])
            issue = self._issues.get(session_id)
            topic = self.profile.select(question) if self.profile else None
            if self.assistant is not None and not topic and not (
                    issue and issue.topic and issue.phase != "resolved"
                    and (issue.pending or issue.continue_requested or _FOLLOWUP.search(question))):
                reply = self.assistant.turn((self.snapshot, session_id), question,
                                            self.chain.indexes[self.chain.strategy], budget)
                issue = Issue(question)
                issue.phase = ("awaiting_detail" if reply.result.reason == "needs_clarification"
                               else "answered" if reply.result.status == "answered" else "active")
                self._issues[session_id] = issue
                turn = ConversationTurn(session_id, question, question, reply, issue.view())
                history.append(turn)
                return turn
            if self.assistant is not None:
                self.assistant.reset((self.snapshot, session_id))
            explicit_switch = bool(re.search(r"^(?:另外|换个问题|还有个问题|新问题|another question)", question, re.IGNORECASE))
            fields = ([self.profile.fields[k] for k in issue.topic.needs]
                      if issue and issue.topic and self.profile else [])
            if issue and issue.pending and issue.pending not in fields:
                fields.append(issue.pending)
            supplied = {f.id: value for f in fields if (value := f.extract(question)) is not None}
            fragment = not _QUESTION.search(question) and len(question) <= 120
            if (issue and issue.pending and issue.pending.id == "subject" and not issue.pending.values
                    and fragment and not _FOLLOWUP.search(question)):
                supplied["subject"] = question
            different_topic = bool(topic and issue and issue.topic and topic.id != issue.topic.id)
            continuing = bool(issue and issue.phase != "resolved" and not explicit_switch and not different_topic and (
                (issue.pending and (fragment or supplied))
                or (supplied and (fragment or re.search(r"不对|改成|更正|应该是", question)))
                or (issue.continue_requested and fragment)
                or (_FOLLOWUP.search(question) and not (topic and issue.topic and topic.id != issue.topic.id))
            ))
            if not continuing:
                issue = Issue(question, topic=topic)
                self._issues[session_id] = issue
                if topic and self.profile:
                    fields = [self.profile.fields[k] for k in topic.needs]
                    supplied = {f.id: value for f in fields if (value := f.extract(question)) is not None}
                else:
                    fields = []
                    supplied = {}
            issue.fields.update({f.id: f for f in fields})
            issue.details.update(supplied)
            was_pending = issue.pending is not None
            current_followup = bool(continuing and not was_pending and not supplied
                                    and _QUESTION.search(question))
            if continuing and not supplied and not current_followup:
                issue.supplements = (issue.supplements + [question])[-8:]
            issue.continue_requested = False
            if continuing and issue.pending and issue.pending.id not in issue.details:
                return self._clarify(session_id, question, history, issue)
            issue.pending = None
            for field in fields:
                if field.id not in issue.details:
                    issue.pending = field
                    return self._clarify(session_id, question, history, issue)
            followup = bool(_FOLLOWUP.search(question))
            previous = next(
                (
                    turn.resolved_query
                    for turn in reversed(history)
                    if turn.resolved_query and not _FOLLOWUP.search(turn.question)
                ),
                None,
            )
            if continuing and (issue.details or issue.supplements or current_followup):
                resolved = self._resolved(issue)
                if current_followup:
                    resolved += f"；追问：{question}"
                response = self._invoke(session_id, history, resolved, budget)
            elif followup and previous is None:
                response = SupportResponse(
                    AnswerResult(1, "abstained", None, (), "missing_context"),
                    "请说明您咨询的商品或服务。",
                    (),
                    0,
                    0,
                )
                resolved = None
                issue.pending = ClarificationField("subject", "咨询对象", "请说明您咨询的商品或服务。", {}, {})
                issue.fields["subject"] = issue.pending
            else:
                pending = history[-1] if history else None
                if (
                    not followup
                    and not _QUESTION.search(question)
                    and pending is not None
                    and pending.response.result.reason == "missing_context"
                ):
                    resolved = f"{question}；追问：{pending.question}"
                else:
                    resolved = f"{previous}；追问：{question}" if followup else question
                if issue.details:
                    resolved = self._resolved(issue)
                response = self._invoke(session_id, history, resolved, budget)
            reference = issue.topic.conclusion if issue.topic else None
            if issue.topic and self.profile:
                for route in issue.topic.conclusions:
                    if all(issue.details.get(key) == self.profile.fields[key].values[value][0]
                           for key, value in route["when"].items()):
                        reference = route["evidence"]
            if reference and response.result.status != "error":
                response = self._conclusion(reference, response)
            choice = (response.clarification or source_choice(response.sources)) if not issue.topic else None
            if choice and not issue.details:
                issue.pending = choice
                issue.fields[choice.id] = choice
                return self._clarify(session_id, question, history, issue, response.retrieval_passes,
                                     response.generations)
            if choice and issue.details:
                response = SupportResponse(AnswerResult(1, "abstained", None, (), "no_further_evidence"),
                                           "已记录你的补充。现有资料尚不足以给出进一步的处理结论。", (),
                                           response.retrieval_passes, response.generations)
            issue.phase = "awaiting_detail" if issue.pending else (
                "answered" if response.result.status == "answered" else "active")
            turn = ConversationTurn(session_id, question, resolved, response, issue.view())
            history.append(turn)
            return turn

    def _resolved(self, issue):
        goal = issue.goal.rstrip("？?！!。")
        for key, value in issue.details.items():
            for aliases in issue.fields[key].values.values():
                for alias in sorted(aliases, key=len, reverse=True):
                    pattern = re.escape(alias)
                    if alias.isascii():
                        pattern = r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])"
                    goal = re.sub(pattern, lambda _, replacement=value: replacement, goal, flags=re.IGNORECASE)
        details = list(issue.details.values()) + issue.supplements[-2:]
        return goal + "；用户提供的信息：" + "，".join(details) if details else goal

    def _invoke(self, session_id, history, resolved, budget):
        request = QueryRequest(1, f"{session_id}:{len(history) + 1}", resolved,
                               "conventional", self.snapshot, self.config_id,
                               budget if budget is not None else self.default_budget)
        return self.chain.invoke(request)

    def _conclusion(self, reference, response):
        if not response.generations or response.result.reason in {"documented_policy_gap", "no_live_inventory"}:
            return response
        for hit in response.evidence:
            chunk = hit.chunk
            if (chunk.document == reference["document"]
                    and chunk.start <= reference["start"] < reference["end"] <= chunk.end
                    and chunk.text[reference["start"] - chunk.start:reference["end"] - chunk.start] == reference["quote"]):
                quote = reference["quote"]
                citation = Citation(quote, chunk.id, reference["start"], reference["end"])
                source = Source(chunk.document, chunk.text, quote, reference["start"], reference["end"])
                return SupportResponse(AnswerResult(1, "answered", quote, (citation,), "profile_source_conclusion"),
                                       quote, (source,), response.retrieval_passes, response.generations,
                                       response.gate, evidence=response.evidence)
        return SupportResponse(AnswerResult(1, "abstained", None, (), "required_evidence_not_retrieved"),
                               "已记录你的补充，当前检索资料不足以给出该处理结论。", (),
                               response.retrieval_passes, response.generations, response.gate)

    def _clarify(self, session_id, question, history, issue, retrievals=0, generations=0):
        issue.phase = "awaiting_detail"
        pending = issue.pending
        message = "当前问题：" + issue.goal[:180] + "\n" + pending.question
        if issue.details:
            message = "已记录：" + "、".join(issue.details.values()) + "。" + message
        reason = "missing_context" if pending.id == "subject" and not pending.values else "needs_clarification"
        response = SupportResponse(AnswerResult(1, "abstained", None, (), reason),
                                   message, (), retrievals, generations)
        turn = ConversationTurn(session_id, question, self._resolved(issue) if issue.details else issue.goal,
                                response, issue.view())
        history.append(turn)
        return turn

    def state(self, session_id):
        with self._lock:
            issue = self._issues.get(session_id)
            return issue.view() if issue else empty_view()

    def feedback(self, session_id, action):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be nonempty text")
        if action not in ("resolved", "continue", "new_topic"):
            raise ValueError("unknown task action")
        with self._lock:
            issue = self._issues.get(session_id)
            if self.assistant is not None and action in {"new_topic", "resolved"}:
                self.assistant.reset((self.snapshot, session_id))
            if action == "new_topic":
                self._issues.pop(session_id, None)
                self._sessions.pop(session_id, None)
            elif issue:
                issue.phase = "resolved" if action == "resolved" else (
                    "awaiting_detail" if issue.pending else "active")
                issue.continue_requested = action == "continue"
                if action == "resolved":
                    issue.pending = None
                    self._sessions.pop(session_id, None)
            return self.state(session_id)

    def reset(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be nonempty text")
        with self._lock:
            self._sessions.pop(session_id, None)
            self._issues.pop(session_id, None)
            if self.assistant is not None:
                self.assistant.reset((self.snapshot, session_id))

    def history(self, session_id: str) -> tuple[ConversationTurn, ...]:
        with self._lock:
            return tuple(self._sessions.get(session_id, ()))
