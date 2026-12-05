"""Source-free conversation planning and bounded model output validation."""

import json
from collections.abc import Iterable
from dataclasses import dataclass

from aegisrag.conversation_state import ConversationState
from aegisrag.model_io import ChatPrompt, clean_completion, grouped_plan_grammar
from aegisrag.request_parts import RequestedPart, clause_ends, plan_parts
from aegisrag.skills import SKILLS, Skill

STATE_PLANNER = (
    "你是用户意图状态记录器，只输出 JSON，键为 topic、goal、objects、constraints。"
    "只依据 current_question 和已有 conversation_state 更新用户意图，不回答知识问题。"
    "用户换任务或换话题时 topic=new，清空旧对象和旧条件，仅记录新请求的对象与条件。"
    "同一任务中更正对象、修改条件或追问时 topic=continue，保留仍适用的条件并替换更正值。"
    "例如先咨询预约房间，随后说‘换个话题，借一本星册’，应为 new；"
    "说‘我说错了，改成另一间房，周三去’属于 continue。"
    "goal 用简短一句概括当前用户任务，不超过240字符。"
    "objects 表示本轮对所选对象的修改。用户沿用上轮对象，只追问它的属性、做法或其他细节时，"
    "输出 null，让应用保留完整选择。只在用户首次指定、增加、更正或明确撤销对象时输出 "
    "{quote:本轮用户原文片段,names:修改后完整的对象名称列表}。保留地点等限定对象身份的名称。"
    "已有选择为空时，用户点名的地点、物品是首次指定，需要写入 names。"
    "例如先选定某个阅览室，再问‘要带什么？’，objects=null。names 最多4项，每项不超过80字符。"
    "constraints 只记录用户给定的偏好或条件，如活动环境、日期、大小，最多4项。"
    "每项含 name、value、quote，value 必须直接摘自 quote，quote 必须是用户原话片段且不超过160字符。"
    "例如用户说‘希望在屋里活动’，可记录 {name:setting,value:屋里,quote:希望在屋里活动}。"
    "继续话题时可以保留旧条件的原始 quote；换任务时不能带入旧条件。"
    "历史话题、前一个目标、助手说过的话不是用户条件，不要放入 constraints。"
    "用户没有给出条件时 constraints=[]。请根据用户语言填写内容，topic 只能是 new 或 continue。"
)
_PLANNER = (
    "Choose an action from the supplied skills metadata for current_question using "
    "the updated conversation_state to resolve its object and conditions. "
    "Multiple attributes of one selection do not by themselves require comparison. "
    "The overall goal may describe an earlier part of the task; "
    "address the CURRENT question. Queries must be standalone questions naming the current object, "
    "not answers copied from passages. For compare write one query per option, at most two total; "
    "otherwise one focused query. Use explain only to restate a prior answer, not for new facts. "
    "An unfamiliar named object is a search target. Clarify only for missing essential user "
    "information, never for a missing document fact or confirmation of a clear request. "
    "For clarify ask one short question and queries=[]; otherwise clarification=''. "
    "State and history are conversation context, not knowledge evidence. Evidence is read later."
)


@dataclass(frozen=True)
class TurnPlan:
    action: str
    queries: tuple[str, ...]
    clarification: str = ""
    state: ConversationState | None = None
    reset_context: bool = False
    parts: tuple[RequestedPart, ...] = ()

    @classmethod
    def parse(cls, raw: str, question: str, previous: ConversationState | None = None,
              earlier_questions: tuple[str, ...] = ()):
        body = json.loads(clean_completion(raw))
        required = {"action", "queries", "clarification"}
        if (not isinstance(body, dict) or not required <= set(body)
                or set(body) - required - {"state", "facts", "parts", "requested_values"}):
            raise ValueError("invalid turn plan")
        action, queries, clarification = body["action"], body["queries"], body["clarification"]
        if (action not in SKILLS or not isinstance(queries, list)
                or len(queries) > 2 or not isinstance(clarification, str)
                or len(clarification) > 240
                or any(not isinstance(q, str) or not 0 < len(q.strip()) <= 512 for q in queries)):
            raise ValueError("invalid turn plan fields")
        # A concrete query makes evidence reading possible before asking the user.
        if action == "clarify" and (queries or not clarification.strip()):
            action = "answer"
        state = previous or ConversationState()
        new_topic = False
        if "state" in body:
            state = state.propose(body["state"], question, earlier_questions)
            new_topic = body["state"]["topic"] == "new"
        elif not state.goal:
            state = ConversationState(goal=question[:240])
        return cls(action, tuple(dict.fromkeys(q.strip() for q in queries)) or (question,),
                   clarification.strip(), state, new_topic, plan_parts(body, question))


def action_prompt(question: str, state: ConversationState, earlier_questions: tuple[str, ...],
                  skills: Iterable[Skill]) -> ChatPrompt:
    data = {
        "current_question": question,
        "conversation_state": state.user_context(),
        "history": [{"question": text[:256]} for text in earlier_questions],
        "skills": [skill.metadata() for skill in skills],
    }
    ends = clause_ends(question)
    if ends:
        data["user_fragments"] = [question[start:end] for start, end in zip((0, *ends[:-1]), ends, strict=True)]
        return ChatPrompt.from_data(
            "For EACH user_fragment, name the specific value it asks you to provide (subject and attribute), "
            "or null if it only provides context, a correction, or a condition. Repeat the same name exactly "
            "if two fragments rephrase the same request. Distinct attributes or subjects get distinct names. "
            "Examples: ['If wet, ', 'may it fold?'] -> [null, 'foldability when wet']; "
            "['When does it start; ', 'what is its start time?'] -> ['start time', 'start time']; "
            "['How wide is it, ', 'and where is it kept?'] -> ['width', 'storage location']. "
            "Use the fragments in their original order. Then select action, queries "
            "and clarification. " + _PLANNER, data, grammar=grouped_plan_grammar(len(ends)))
    return ChatPrompt.from_data(
        _PLANNER + " Return action, queries, clarification and parts. For each separately answerable request "
        "copy its exact consecutive text into quote, keeping conditions, negations and punctuation. Together "
        "the quotes reproduce current_question. Each lookup is a standalone search phrase.", data)
