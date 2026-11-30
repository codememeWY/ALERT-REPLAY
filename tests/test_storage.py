from pathlib import Path

import pytest

from ai_ems.knowledge import FaultCase, FaultRule
from ai_ems.storage import KnowledgeStore
from scripts.ingest import read_records

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_import_rule_and_case(tmp_path):
    store = KnowledgeStore(tmp_path / "demo.sqlite3")
    store.initialize()
    rule, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    cases = read_records(SAMPLES / "cases" / "cases.json", FaultCase, demo=True)
    assert store.import_records([rule, *cases]) == 1 + len(cases)
    assert store.import_records([rule, *cases]) == 0
    assert store.find_rules("CELL_OVERTEMP", "DEMO", "DEMO-1", demo=True) == [rule]
    assert store.find_rules("CELL_OVERTEMP", "OTHER", "DEMO-1", demo=True) == []
    assert store.find_rules("CELL_OVERTEMP", "DEMO", "DEMO-2", demo=True) == []
    assert store.find_rules("CELL_OVERTEMP", "DEMO", "DEMO-1") == []
    # 同一故障码可以关联不同结果的案例，包括根因尚未确认的案例。
    for case in cases:
        assert store.get_case(case.case_id, demo=True) == case
        assert store.get_case(case.case_id) is None
    assert any(case.confirmed_root_cause is None for case in cases)


def test_import_requires_explicit_demo_mode():
    with pytest.raises(ValueError, match=r"rules\.json record 1: synthetic must match import mode"):
        read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=False)


def test_rule_evidence_and_legacy_compatibility():
    from pydantic import ValidationError

    rule, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    assert {entry.cause for entry in rule.cause_evidence} == set(rule.possible_causes)
    assert rule.unconfirmed_when

    body = rule.model_dump()
    body["cause_evidence"].pop()
    with pytest.raises(ValidationError, match="cover each possible cause"):
        FaultRule.model_validate(body)

    del body["cause_evidence"]
    del body["unconfirmed_when"]
    assert FaultRule.model_validate(body).cause_evidence == []


def test_jsonl_import_preserves_existing_format(tmp_path):
    expected, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    legacy = tmp_path / "rules.jsonl"
    legacy.write_text(expected.model_dump_json() + "\n", encoding="utf-8")
    assert read_records(legacy, FaultRule, demo=True) == [expected]
    with legacy.open("a", encoding="utf-8") as stream:
        stream.write("{invalid}\n")
    with pytest.raises(ValueError, match=r"rules\.jsonl:2:"):
        read_records(legacy, FaultRule, demo=True)
