from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from ai_ems.api import app
from ai_ems.knowledge import FaultRule
from ai_ems.ranking import cause_id, rank_causes
from ai_ems.storage import KnowledgeStore
from scripts.ingest import read_records

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_http_diagnosis_and_validated_ranking(tmp_path, monkeypatch):
    path = tmp_path / "demo.sqlite3"
    store = KnowledgeStore(path)
    store.initialize()
    rule, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    store.import_records([rule])
    monkeypatch.setenv("AI_EMS_DB", str(path))
    monkeypatch.delenv("AI_EMS_CONFIG", raising=False)
    monkeypatch.setenv("AI_EMS_DEMO", "1")
    with TestClient(app) as http:
        response = http.post("/v1/diagnose", json={
            "fault_code": "CELL_OVERTEMP", "product_family": "DEMO", "firmware_version": "DEMO-1",
            "cluster_id": "C1", "alarm_at": "2026-11-01T10:00:00Z",
            "supplemental_evidence": {"measurement_chain_check": {
                "source": "模拟复核工单", "observed_at": "2026-11-01T10:01:00Z",
                "value": "线束异常",
            }},
        })
    assert response.status_code == 200
    report = response.json()
    assert report["status"] == "INSUFFICIENT_DATA"
    assert report["evidence"][0]["id"] == "E1"
    model = Mock()
    identifier = cause_id(rule.rule_id, rule.version, rule.possible_causes[0])
    model.chat.return_value = (
        '{"ranked_causes":[{"cause_id":"' + identifier
        + '","evidence_ids":["E1"],"reason":"复核提示采样链异常"}]}'
    )
    assert rank_causes(model, report)[0]["status"] == "UNCONFIRMED"
    model.chat.return_value = model.chat.return_value.replace("E1", "E999")
    with pytest.raises(ValueError, match="无效"):
        rank_causes(model, report)
