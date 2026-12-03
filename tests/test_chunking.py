from pathlib import Path

from ai_ems.chunking import chunk_record, chunk_text
from ai_ems.knowledge import FaultCase, FaultRule
from scripts.ingest import read_records

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_records_keep_evidence_and_applicability():
    rule, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    case, *_ = read_records(SAMPLES / "cases" / "cases.json", FaultCase, demo=True)
    rule_chunk = chunk_record(rule)
    assert rule_chunk.firmware_versions == ("DEMO-1",)
    assert rule_chunk.synthetic and rule_chunk.rule_version == rule.version
    assert rule_chunk.source_ref == rule.source_ref
    assert FaultRule.model_validate_json(rule_chunk.text) == rule
    assert FaultCase.model_validate_json(chunk_record(case).text) == case


def test_markdown_respects_headings_and_text_limit():
    text = "# 温度故障\n## 单点过温\n核对采样链。保留待确认。\n## 冷却\n核对冷却状态。"
    chunks = chunk_text(text, "manual.md", markdown=True, max_chars=7)
    assert [chunk.text for chunk in chunks] == ["核对采样链。", "保留待确认。", "核对冷却状态。"]
    assert [chunk.heading_path for chunk in chunks] == [
        ("温度故障", "单点过温"), ("温度故障", "单点过温"), ("温度故障", "冷却")
    ]
    assert all(chunk.source_ref == "manual.md" for chunk in chunks)


def test_plain_text_falls_back_to_character_limit():
    chunks = chunk_text("abcdefgh", "notes.txt", max_chars=3)
    assert [chunk.text for chunk in chunks] == ["abc", "def", "gh"]
