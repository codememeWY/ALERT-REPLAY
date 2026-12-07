"""SQLite persistence for fault rules and past cases."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import struct

from ai_ems.chunking import case_search_text, chunk_record
from ai_ems.knowledge import FaultCase, FaultRule


class KnowledgeStore:
    def __init__(self, path: Path):
        self.path = path

    def _connect(self):
        return sqlite3.connect(self.path)

    def initialize(self) -> None:
        # 用独立键区分演示与真实条目，并保留同一规则的不同版本。
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS fault_rules (
                    rule_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    fault_code TEXT NOT NULL,
                    product_family TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    synthetic INTEGER NOT NULL CHECK (synthetic IN (0, 1)),
                    body TEXT NOT NULL,
                    PRIMARY KEY (synthetic, rule_id, version)
                );
                CREATE INDEX IF NOT EXISTS rule_lookup
                    ON fault_rules (fault_code, product_family, synthetic, approval_status);
                CREATE TABLE IF NOT EXISTS fault_cases (
                    case_id TEXT NOT NULL,
                    synthetic INTEGER NOT NULL CHECK (synthetic IN (0, 1)),
                    body TEXT NOT NULL,
                    PRIMARY KEY (synthetic, case_id)
                );
            """)

            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_vectors (
                    kind TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    synthetic INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    dimension INTEGER NOT NULL CHECK (dimension > 0),
                    embedding BLOB NOT NULL CHECK (length(embedding) = 4 * dimension),
                    PRIMARY KEY (kind, synthetic, record_id, version, model_id)
                );
                CREATE VIEW IF NOT EXISTS vector_sources AS
                    SELECT 'rule' AS kind, rule_id AS record_id, version, synthetic, body
                    FROM fault_rules
                    UNION ALL
                    SELECT 'case', case_id, '', synthetic, body FROM fault_cases;
            """)
            # SQLite 触发器也覆盖 inspect_db.py 直接执行的删除。
            for kind, table, id_column, version in (
                ("rule", "fault_rules", "rule_id", "OLD.version"),
                ("case", "fault_cases", "case_id", "''"),
            ):
                for operation, event in (("update", "UPDATE OF body"), ("delete", "DELETE")):
                    db.execute(f"""
                        CREATE TRIGGER IF NOT EXISTS invalidate_{kind}_vector_{operation}
                        AFTER {event} ON {table}
                        BEGIN
                            DELETE FROM knowledge_vectors
                            WHERE kind = '{kind}' AND record_id = OLD.{id_column}
                              AND version = {version} AND synthetic = OLD.synthetic;
                        END
                    """)

    def embed_records(self, model_id: str, embed, *, demo: bool = False) -> int:
        """为缺失或文本变化的向量生成持久化数据。"""
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT s.kind, s.record_id, s.version, s.synthetic, s.body, v.content_hash
                FROM vector_sources AS s
                LEFT JOIN knowledge_vectors AS v
                ON v.kind = s.kind AND v.record_id = s.record_id AND v.version = s.version
                AND v.synthetic = s.synthetic AND v.model_id = ?
                WHERE s.synthetic = ? AND json_extract(s.body, '$.approval_status') = ?
            """, (model_id, demo, "demo" if demo else "approved")).fetchall()

        pending = []
        for kind, record_id, version, synthetic, body, saved_hash in rows:
            schema = FaultRule if kind == "rule" else FaultCase
            record = schema.model_validate_json(body)
            text = case_search_text(record) if isinstance(record, FaultCase) else chunk_record(record).text
            digest = sha256(text.encode("utf-8")).hexdigest()
            if digest == saved_hash:
                continue
            vector = embed(text)
            binary = struct.pack(f"<{len(vector)}f", *vector)
            pending.append(((kind, record_id, version, synthetic), body, digest, len(vector), binary))

        # 模型调用结束后才开启写事务。计算期间被编辑或删除的条目不写回。
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for key, body, digest, dimension, binary in pending:
                db.execute("""
                    INSERT INTO knowledge_vectors
                        (kind, record_id, version, synthetic, model_id, content_hash, dimension, embedding)
                    SELECT kind, record_id, version, synthetic, ?, ?, ?, ?
                    FROM vector_sources
                    WHERE kind = ? AND record_id = ? AND version = ? AND synthetic = ? AND body = ?
                    ON CONFLICT (kind, synthetic, record_id, version, model_id) DO UPDATE SET
                        content_hash = excluded.content_hash, dimension = excluded.dimension,
                        embedding = excluded.embedding
                    WHERE knowledge_vectors.content_hash <> excluded.content_hash
                """, (model_id, digest, dimension, binary, *key, body))
            return db.total_changes

    def import_records(self, records: list[FaultRule | FaultCase]) -> int:
        """Apply the batch atomically and count rows inserted or changed."""
        # 整批使用一个事务，正文相同的记录保留原样。
        with closing(self._connect()) as db, db:
            changed = 0
            for record in records:
                body = record.model_dump_json()
                if isinstance(record, FaultRule):
                    cursor = db.execute("""
                        INSERT INTO fault_rules VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (synthetic, rule_id, version) DO UPDATE SET
                            fault_code = excluded.fault_code,
                            product_family = excluded.product_family,
                            approval_status = excluded.approval_status,
                            body = excluded.body
                        WHERE fault_rules.body <> excluded.body
                    """, (record.rule_id, record.version, record.fault_code,
                          record.product_family, record.approval_status, record.synthetic, body))
                else:
                    cursor = db.execute("""
                        INSERT INTO fault_cases VALUES (?, ?, ?)
                        ON CONFLICT (synthetic, case_id) DO UPDATE SET body = excluded.body
                        WHERE fault_cases.body <> excluded.body
                    """, (record.case_id, record.synthetic, body))
                changed += cursor.rowcount
            return changed

    def find_rules(
        self, fault_code: str, product_family: str, firmware_version: str, *, demo: bool = False
    ) -> list[FaultRule]:
        """Return rules for the given firmware or an explicit all-version scope."""
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT body FROM fault_rules
                WHERE fault_code = ? AND product_family = ?
                  AND synthetic = ? AND approval_status = ?
                ORDER BY rule_id, version
            """, (fault_code, product_family, demo, "demo" if demo else "approved"))
            rules = [FaultRule.model_validate_json(row[0]) for row in rows]

        # 先按故障码、产品和审批状态查候选，再检查固件适用范围。
        matches = []
        for rule in rules:
            scope = rule.firmware_scope
            versions = [scope] if isinstance(scope, str) else scope
            if firmware_version in versions or "*" in versions:
                matches.append(rule)
        return matches

    def get_case(self, case_id: str, *, demo: bool = False) -> FaultCase | None:
        with closing(self._connect()) as db:
            row = db.execute("""
                SELECT body FROM fault_cases
                WHERE case_id = ? AND synthetic = ?
            """, (case_id, demo)).fetchone()
        if row is None:
            return None
        case = FaultCase.model_validate_json(row[0])
        if case.approval_status == ("demo" if demo else "approved"):
            return case
        return None
