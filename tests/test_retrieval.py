from pathlib import Path

import pytest

from ai_ems.knowledge import FaultCase
from ai_ems.retrieval import search_knowledge
from ai_ems.storage import KnowledgeStore
from scripts.ingest import read_records

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_search_returns_ranked_original_records(tmp_path):
    path = tmp_path / "knowledge.sqlite3"
    store = KnowledgeStore(path)
    store.initialize()
    cases = read_records(SAMPLES / "cases" / "cases.json", FaultCase, demo=True)
    store.import_records(cases)
    store.embed_records(
        "test-model", lambda text: [4, 0] if cases[1].symptoms in text else [0, 3], demo=True
    )
    hits = search_knowledge(path, "test-model", [2, 0], top_k=1, demo=True)
    assert len(hits) == 1
    assert hits[0]["score"] == pytest.approx(1)
    assert hits[0]["record"] == cases[1].model_dump()
    assert search_knowledge(path, "test-model", [2, 0]) == []
    assert search_knowledge(path, "other-model", [2, 0], demo=True) == []
    with pytest.raises(ValueError, match="维度"):
        search_knowledge(path, "test-model", [1, 0, 0], demo=True)


def test_diagnosis_reranks_only_applicable_cases(tmp_path):
    from unittest.mock import Mock

    from ai_ems.diagnosis import diagnose, parse_timestamp
    from ai_ems.knowledge import FaultRule
    from ai_ems.providers.llamapi import LlamaPiError

    db_path = tmp_path / "demo.sqlite3"
    store = KnowledgeStore(db_path)
    store.initialize()
    rule, = read_records(SAMPLES / "rules" / "rules.json", FaultRule, demo=True)
    cases = read_records(SAMPLES / "cases" / "cases.json", FaultCase, demo=True)
    unrelated = cases[0].model_copy(update={"case_id": "OTHER", "firmware_version": "OTHER"})
    store.import_records([rule, *cases[:2], unrelated])
    store.embed_records("test-model", lambda _: [1, 0], demo=True)

    samples = tmp_path / "temperature.csv"
    samples.write_text(
        "timestamp,asset_id,point_id,value,unit,quality\n"
        "2026-11-01T09:59:59Z,C1,T03,30,degC,good\n"
        "2026-11-01T10:00:00Z,C1,T03,45,degC,good\n",
        encoding="utf-8",
    )
    client = Mock(embedding_model="test-model")
    client.embed.return_value = [1, 0]
    client.rerank.return_value = [(1, 0.9), (0, 0.1)]
    options = dict(
        cluster_id="C1", alarm_at=parse_timestamp("2026-11-01T10:00:00Z"),
        temperature_samples=samples, temperature_point="T03", client=client,
        reranker_model="rerank-model", demo=True,
    )
    report = diagnose(store, "CELL_OVERTEMP", "DEMO", "DEMO-1", **options)
    assert report["status"] == "INSUFFICIENT_DATA"
    assert report["history"]["method"] == "faiss+reranker"
    assert len(report["history"]["cases"]) == 2
    assert report["history"]["cases"][0]["rerank_score"] == 0.9
    documents = client.rerank.call_args.args[2]
    assert set(documents) == {f"{case.fault_code}\n{case.symptoms}" for case in cases[:2]}

    client.rerank.side_effect = LlamaPiError("timeout")
    report = diagnose(store, "CELL_OVERTEMP", "DEMO", "DEMO-1", **options)
    assert report["history"]["method"] == "faiss"
    assert report["warnings"]
