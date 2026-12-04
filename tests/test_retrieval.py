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
        "test-model", lambda text: [4, 0] if "CASE-DEMO-002" in text else [0, 3], demo=True
    )
    hits = search_knowledge(path, "test-model", [2, 0], top_k=1, demo=True)
    assert len(hits) == 1
    assert hits[0]["score"] == pytest.approx(1)
    assert hits[0]["record"] == cases[1].model_dump()
    assert search_knowledge(path, "test-model", [2, 0]) == []
    assert search_knowledge(path, "other-model", [2, 0], demo=True) == []
    with pytest.raises(ValueError, match="维度"):
        search_knowledge(path, "test-model", [1, 0, 0], demo=True)
