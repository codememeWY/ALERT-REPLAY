"""SQLite persistence for fault rules and past cases."""

from contextlib import closing
from pathlib import Path
import sqlite3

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

    def import_records(self, records: list[FaultRule | FaultCase]) -> int:
        """Apply the batch atomically and count rows inserted or changed."""
        # 整批使用一个事务，正文相同的记录保留原样。
        with closing(self._connect()) as db, db:
            for record in records:
                body = record.model_dump_json()
                if isinstance(record, FaultRule):
                    db.execute("""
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
                    db.execute("""
                        INSERT INTO fault_cases VALUES (?, ?, ?)
                        ON CONFLICT (synthetic, case_id) DO UPDATE SET body = excluded.body
                        WHERE fault_cases.body <> excluded.body
                    """, (record.case_id, record.synthetic, body))
            return db.total_changes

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
