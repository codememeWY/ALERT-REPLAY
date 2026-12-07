"""从 SQLite 中的知识向量构建 FAISS 索引并召回原文。"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import faiss
import numpy as np


def search_knowledge(
    database: Path, model_id: str, query_vector: list[float], *, top_k: int = 3, demo: bool = False,
    case_scope: tuple[str, str, str] | None = None,
) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    query = np.asarray([query_vector], dtype=np.float32)
    if not query.size or not np.isfinite(query).all() or not np.any(query):
        raise ValueError("查询向量为空或无效")

    # 同一条 SQL 读取向量和正文，确保它们来自同一 SQLite 快照。
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'knowledge_vectors'"
        ).fetchone():
            return []
        scope = case_scope or (None, None, None)
        rows = db.execute("""
            SELECT v.kind, v.record_id, v.dimension, v.embedding, s.body
            FROM knowledge_vectors AS v JOIN vector_sources AS s
            USING (kind, record_id, version, synthetic)
            WHERE v.model_id = ? AND v.synthetic = ?
              AND json_extract(s.body, '$.approval_status') = ?
              AND (? IS NULL OR (v.kind = 'case'
                AND json_extract(s.body, '$.fault_code') = ?
                AND json_extract(s.body, '$.product_family') = ?
                AND json_extract(s.body, '$.firmware_version') = ?))
            ORDER BY v.kind, v.record_id, v.version
        """, (model_id, demo, "demo" if demo else "approved", scope[0], *scope)).fetchall()
    if not rows:
        return []

    dimension = query.shape[1]
    if any(row[2] != dimension for row in rows):
        raise ValueError(f"数据库中的向量维度与查询向量的 {dimension} 维不一致")
    vectors = np.stack([np.frombuffer(row[3], dtype="<f4") for row in rows]).astype(np.float32)
    if not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all():
        raise ValueError("数据库包含无效知识向量，请重新生成")
    # 单位向量的内积就是余弦相似度。
    faiss.normalize_L2(vectors)
    faiss.normalize_L2(query)
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    scores, positions = index.search(query, min(top_k, len(rows)))

    results = []
    for score, position in zip(scores[0], positions[0]):
        kind, record_id, _, _, body = rows[position]
        record = json.loads(body)
        results.append({
            "kind": kind,
            "record_id": record_id,
            "score": float(score),
            "source_ref": record["source_ref"],
            "record": record,
        })
    return results
