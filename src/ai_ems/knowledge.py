"""Validated records for the local fault knowledge base."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class KnowledgeRecord(BaseModel):
    """故障规则与历史案例共有的来源、适用产品和审批信息。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    fault_code: Text
    product_family: Text
    source_ref: Text
    approval_status: Literal["approved", "draft", "demo"]
    synthetic: bool

    @model_validator(mode="after")
    def check_approval(self):
        if self.synthetic and self.approval_status != "demo":
            raise ValueError("synthetic records must have demo status")
        if not self.synthetic and self.approval_status == "demo":
            raise ValueError("demo records must be synthetic")
        return self


class CauseEvidence(BaseModel):
    """一项候选原因的证据要求和判读说明。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    cause: Text
    required_data: Annotated[list[Text], Field(min_length=1)]
    supporting_observations: Annotated[list[Text], Field(min_length=1)]
    limits: Annotated[list[Text], Field(min_length=1)]


class FaultRule(KnowledgeRecord):
    rule_id: Text
    fault_name: Text
    # 固件范围支持单个版本、多个版本或显式通配符 *。
    firmware_scope: Text | Annotated[list[Text], Field(min_length=1)]
    version: Text
    applicable_scope: Text
    possible_causes: Annotated[list[Text], Field(min_length=1)]
    # 这里存需要核对的测点或摘要字段名，采样值由本次诊断提供。
    required_data: list[Text]
    checks: Annotated[list[Text], Field(min_length=1)]
    # 旧规则可以只有排查清单。新规则提供证据要求时应覆盖所有候选原因。
    cause_evidence: list[CauseEvidence] = Field(default_factory=list)
    unconfirmed_when: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_cause_evidence(self):
        if self.cause_evidence:
            names = [entry.cause for entry in self.cause_evidence]
            if len(set(names)) != len(names) or set(names) != set(self.possible_causes):
                raise ValueError("cause_evidence must cover each possible cause exactly once")
            if not self.unconfirmed_when:
                raise ValueError("cause_evidence requires unconfirmed_when conditions")
        return self


class FaultCase(KnowledgeRecord):
    case_id: Text
    firmware_version: Text
    asset_context: dict[str, JsonValue]
    symptoms: Text
    observations: dict[str, JsonValue]
    # 根因来自该历史事件的事后复核，可以为空。
    confirmed_root_cause: Text | None = None
    resolution: Text
