import pytest

from aegisrag.contracts import AnswerResult
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


@pytest.mark.parametrize("question", ["保修几年呀？", "想了解一下保修时间", "请问仪器保修多久？"])
def test_conversational_question_matches_an_informative_keyword(question):
    docs = {"device.md": "# 仪器保修服务\n保修期限为11个月，从签收日期计算。\n"}
    index = EvidenceIndex(Corpus.build(docs), docs)
    result = GroundedGenerator(MissingModel()).answer(question, index.search(question, 4))
    assert result.status == "answered" and "11个月" in result.answer


def test_known_subject_does_not_support_an_unknown_detail():
    docs = {"device.md": "# 仪器售后\n仪器的保修期限为11个月。\n"}
    index = EvidenceIndex(Corpus.build(docs), docs)
    q = "请问仪器维修中心街道地址在哪里呀？"
    assert GroundedGenerator(MissingModel()).answer(q, index.search(q, 4)).status == "abstained"


def test_explicit_question_particle_does_not_require_previous_context():
    from aegisrag.conversation import ConversationService
    from aegisrag.support import SupportChain

    docs = {"device.md": "# 仪器售后\n仪器保修期限为11个月。\n"}
    service = ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(Corpus.build(docs), docs)},
        generator=GroundedGenerator(MissingModel()),
    ))
    result = service.turn("new", "仪器保修多久呢？").response
    assert result.result.status == "answered" and "11个月" in result.message


@pytest.mark.parametrize("q", ["大概多久能寄送呀？", "另外，多久能寄送？"])
def test_modal_filler_cannot_prefer_a_negative_different_action(q):
    docs = {"delivery.md": "# 寄送\n寄送预计需要4天。\n",
            "cancel.md": "# 撤回\n不能寄送后的订单撤回。\n"}
    index = EvidenceIndex(Corpus.build(docs), docs)
    result = GroundedGenerator(MissingModel()).answer(q, index.search(q, 4))
    assert result.status == "answered" and "4天" in result.answer


def test_conversational_action_request_uses_its_topic_keyword():
    docs = {"device.md": "# 设备维护\n维护请先登记并确认服务地址。\n"}
    index = EvidenceIndex(Corpus.build(docs), docs)
    q = "我想维护要怎么做？"
    assert GroundedGenerator(MissingModel()).answer(q, index.search(q, 4)).status == "answered"
