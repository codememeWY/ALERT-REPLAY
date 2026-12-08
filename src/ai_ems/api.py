"""供上位机提交告警和本地采样引用的诊断接口。"""

import os
from pathlib import Path
import sqlite3
import tomllib

from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from ai_ems.diagnosis import diagnose
from ai_ems.providers.llamapi import LlamaPiClient
from ai_ems.storage import KnowledgeStore

app = FastAPI(title="BMS 告警诊断")


class SupplementalEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=300)
    observed_at: AwareDatetime
    value: JsonValue


class AlarmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fault_code: str = Field(min_length=1)
    product_family: str = Field(min_length=1)
    firmware_version: str = Field(min_length=1)
    cluster_id: str = Field(min_length=1)
    alarm_at: AwareDatetime
    samples: str | None = None
    temperature_samples: str | None = None
    temperature_point: str | None = None
    neighbor_points: list[str] = Field(default_factory=list)
    supplemental_evidence: dict[str, SupplementalEvidence] = Field(default_factory=dict)
    before_s: int = Field(default=300, ge=0)
    after_s: int = Field(default=180, ge=0)


def sample_path(root: Path, reference: str | None) -> Path | None:
    if reference is None:
        return None
    # 请求只引用服务端采样目录内的 CSV。
    relative = Path(reference)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or path.suffix.lower() != ".csv":
        raise ValueError("采样引用须为采样目录内的 CSV 相对路径")
    if not path.is_file():
        raise ValueError("采样文件不存在")
    return path


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/diagnose")
def diagnose_alarm(request: AlarmRequest) -> dict:
    root = Path(os.environ.get("AI_EMS_SAMPLE_ROOT", "data/samples/telemetry")).resolve()
    store = KnowledgeStore(Path(os.environ.get("AI_EMS_DB", "data/runtime/demo.sqlite3")))
    config_path = os.environ.get("AI_EMS_CONFIG")
    client = None
    try:
        if config_path:
            with Path(config_path).open("rb") as stream:
                client = LlamaPiClient(**tomllib.load(stream)["llamapi"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="模型服务配置无法读取") from exc
    if not store.path.is_file():
        raise HTTPException(status_code=503, detail="知识库尚未准备")
    try:
        return diagnose(
            store, request.fault_code, request.product_family, request.firmware_version,
            cluster_id=request.cluster_id, alarm_at=request.alarm_at,
            samples=sample_path(root, request.samples),
            temperature_samples=sample_path(root, request.temperature_samples),
            temperature_point=request.temperature_point, neighbor_points=request.neighbor_points,
            before_s=request.before_s, after_s=request.after_s,
            demo=os.environ.get("AI_EMS_DEMO", "1") == "1", client=client,
            reranker_model=os.environ.get("AI_EMS_RERANKER_MODEL"), explain=client is not None,
            supplemental_evidence={
                key: value.model_dump(mode="json")
                for key, value in request.supplemental_evidence.items() if value.value is not None
            },
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="知识库查询失败") from exc
