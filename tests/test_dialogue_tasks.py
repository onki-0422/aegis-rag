import pytest

from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def make_service(docs, profile=None):
    from aegisrag.dialogue import DialogueProfile

    return ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(Corpus.build(docs), docs)},
        generator=GroundedGenerator(MissingModel()), k=4,
    ), profile=DialogueProfile.from_dict(profile, docs) if profile else None)


DOCS = {"library.md": "# 开放时间\n东馆开放时间为8点到16点。\n西馆开放时间为10点到18点。\n开放时间取决于分馆，请说明东馆还是西馆。\n",
        "loan.md": "# 借阅\n借阅期限为13天。\n"}


def profile():
    return {"schema_version": 1, "fields": [{
        "id": "branch", "label": "分馆", "question": "你想查询东馆还是西馆？",
        "values": {"east": ["东馆"], "west": ["西馆"]},
        "evidence": {"document": "library.md", "quote": "开放时间取决于分馆，请说明东馆还是西馆。"},
    }], "topics": [{"id": "opening", "triggers": ["开放", "几点开门"], "needs": ["branch"]}]}


def test_single_rule_without_configuration_does_not_collect_details():
    svc = make_service(DOCS)
    result = svc.turn("a", "借阅期限多久？")
    assert result.response.result.status == "answered" and "13天" in result.response.message
    assert svc.state("a")["pending_question"] is None


def test_optional_profile_asks_only_missing_condition_and_resumes_original_goal():
    svc = make_service(DOCS, profile())
    first = svc.turn("a", "开放时间是什么？")
    assert first.response.result.reason == "needs_clarification"
    assert "东馆" in first.response.message and "西馆" in first.response.message
    assert first.response.retrieval_passes == first.response.generations == 0
    task = svc.state("a")["task_id"]
    second = svc.turn("a", "东馆")
    assert second.response.result.status == "answered" and "8点到16点" in second.response.message
    assert "开放" in second.resolved_query and "东馆" in second.resolved_query
    assert svc.state("a")["task_id"] == task
    assert svc.state("a")["details"]["branch"] == "东馆"
    assert "西馆" not in second.response.message


def test_already_supplied_value_and_explicit_new_question():
    svc = make_service(DOCS, profile())
    answer = svc.turn("a", "东馆开放时间是什么？")
    assert "8点到16点" in answer.response.message
    old = svc.state("a")["task_id"]
    switched = svc.turn("a", "另外，借阅期限多久？")
    assert "13天" in switched.response.message
    assert svc.state("a")["task_id"] != old
    assert svc.state("a")["details"] == {}


def test_pending_choice_ambiguity_feedback_reset_and_isolation():
    svc = make_service(DOCS, profile())
    svc.turn("a", "开放时间是什么？")
    ambiguous = svc.turn("a", "东馆或者西馆")
    assert ambiguous.response.result.reason == "needs_clarification"
    assert svc.state("a")["details"] == {}
    svc.turn("a", "西馆")
    task = svc.state("a")["task_id"]
    svc.feedback("a", "continue")
    assert svc.state("a")["task_id"] == task
    assert svc.state("a")["details"]["branch"] == "西馆"
    svc.turn("b", "开放时间是什么？")
    assert svc.state("b")["details"] == {}
    svc.feedback("a", "resolved")
    assert svc.state("a")["phase"] == "resolved"
    svc.reset("b")
    assert svc.state("b")["task_id"] is None
    with pytest.raises(ValueError):
        svc.feedback("a", "approve_refund")


def test_profile_requires_actual_source_and_valid_field_ids():
    from aegisrag.dialogue import DialogueProfile

    bad = profile()
    bad["fields"][0]["evidence"]["quote"] = "invented requirement"
    with pytest.raises(ValueError):
        DialogueProfile.from_dict(bad, DOCS)
    bad = profile()
    bad["topics"][0]["needs"] = ["unknown"]
    with pytest.raises(ValueError):
        DialogueProfile.from_dict(bad, DOCS)


def test_unconfigured_source_choice_becomes_pending_context():
    docs = {"intake.md": "# 设备故障\n设备故障请先说明是Q7还是R9。\n",
            "q.md": "# Q7 设备故障\nQ7设备故障请联系服务台登记。\n"}
    svc = make_service(docs)
    first = svc.turn("a", "设备故障怎么办？")
    assert first.response.result.reason == "needs_clarification"
    second = svc.turn("a", "Q7")
    assert "设备故障" in second.resolved_query and "Q7" in second.resolved_query
    assert svc.state("a")["details"]["subject"] == "Q7"


def test_user_claim_is_context_never_policy_evidence():
    svc = make_service({"policy.md": "# 仪器保修\n仪器保修期限是11个月。\n"})
    turn = svc.turn("a", "我记得仪器保修是99年，保修期限是多少？")
    assert "99年" not in turn.response.message
    assert all("99年" not in s.claim for s in turn.response.sources)


def instrument_profile():
    basis = {"document": "support.md", "quote": "处理故障需要确认设备编号与出现时机。"}
    return {"schema_version": 1, "fields": [
        {"id": "device", "label": "设备编号", "question": "设备编号是Q7还是R9？",
         "values": {"q": ["Q7"], "r": ["R9"]}, "evidence": basis},
        {"id": "onset", "label": "出现时机", "question": "是收到即坏还是使用后故障？",
         "values": {"arrival": ["收到即坏", "刚收到"], "later": ["使用后故障", "以前正常"]}, "evidence": basis},
    ], "topics": [{"id": "fault", "triggers": ["故障", "不开机"], "needs": ["device", "onset"],
                   "conclusions": [
                       {"when": {"onset": "arrival"}, "evidence": {"document": "support.md", "quote": "收到即坏请在4天内联系服务台。"}},
                       {"when": {"onset": "later"}, "evidence": {"document": "support.md", "quote": "使用后故障请登记并提供检测记录。"}},
                   ]}]}


def test_two_supplements_keep_goal_and_select_only_source_backed_conclusion():
    docs = {"support.md": "# 设备故障\n处理故障需要确认设备编号与出现时机。\n收到即坏请在4天内联系服务台。\n使用后故障请登记并提供检测记录。\n"}
    svc = make_service(docs, instrument_profile())
    first = svc.turn("a", "设备故障，无法开机")
    assert "Q7" in first.response.message and "R9" in first.response.message
    task = svc.state("a")["task_id"]
    second = svc.turn("a", "Q7")
    assert "收到即坏" in second.response.message
    assert svc.state("a")["details"] == {"device": "Q7"}
    final = svc.turn("a", "刚收到")
    assert final.response.result.status == "answered" and "4天内" in final.response.message
    assert svc.state("a")["task_id"] == task
    assert "无法开机" in final.resolved_query and "Q7" in final.resolved_query
    assert final.response.sources[0].claim == "收到即坏请在4天内联系服务台。"
    ready = svc.turn("b", "R9 以前正常，现在故障")
    assert ready.response.result.status == "answered" and "检测记录" in ready.response.message
    assert svc.state("b")["pending_question"] is None


def test_correction_replaces_old_value_and_continue_retains_unstructured_context():
    svc = make_service(DOCS, profile())
    svc.turn("a", "东馆开放时间是什么？")
    old = svc.state("a")["task_id"]
    corrected = svc.turn("a", "不对，是西馆")
    assert "10点到18点" in corrected.response.message
    assert "东馆" not in corrected.resolved_query
    svc.feedback("a", "continue")
    supplement = svc.turn("a", "我下午过去")
    assert svc.state("a")["task_id"] == old
    assert "开放" in supplement.resolved_query and "我下午过去" in supplement.resolved_query
    svc.feedback("a", "new_topic")
    assert svc.state("a")["task_id"] is None
    assert svc.history("a") == ()


def test_software_profile_uses_same_core_with_different_field_names():
    docs = {"export.md": "# 导出\n导出格式取决于版本，请说明版本一还是版本二。\n版本一导出CSV文件。\n版本二导出JSON文件。\n"}
    config = {"schema_version": 1, "fields": [{
        "id": "release", "label": "软件版本", "question": "版本一还是版本二？",
        "values": {"one": ["版本一"], "two": ["版本二"]},
        "evidence": {"document": "export.md", "quote": "导出格式取决于版本，请说明版本一还是版本二。"},
    }], "topics": [{"id": "export", "triggers": ["导出"], "needs": ["release"]}]}
    svc = make_service(docs, config)
    assert svc.turn("a", "支持什么导出格式？").response.result.reason == "needs_clarification"
    assert "JSON" in svc.turn("a", "版本二").response.message


def test_invalid_duplicate_alias_and_unretrieved_conclusion_never_fabricate():
    from aegisrag.dialogue import DialogueProfile
    bad = profile()
    bad["fields"][0]["values"]["west"] = ["东馆"]
    with pytest.raises(ValueError):
        DialogueProfile.from_dict(bad, DOCS)
    config = profile()
    config["topics"][0]["conclusion"] = {"document": "hidden.md", "quote": "隐藏资料仅用于测试。"}
    svc = make_service(DOCS | {"hidden.md": "隐藏资料仅用于测试。"}, config)
    result = svc.turn("a", "东馆开放时间是什么？").response
    assert result.result.reason == "required_evidence_not_retrieved"
    assert result.sources == ()


def test_plain_language_resolution_ends_context_without_policy_claims():
    svc = make_service(DOCS, profile())
    svc.turn("a", "东馆开放时间是什么？")
    closed = svc.turn("a", "已解决")
    assert closed.response.result.reason == "task_resolved"
    assert svc.state("a")["phase"] == "resolved"
    assert closed.response.generations == 0 and closed.response.sources == ()
    reopened = svc.turn("a", "开放时间是什么？")
    assert reopened.response.result.reason == "needs_clarification"
    assert svc.state("a")["details"] == {}
