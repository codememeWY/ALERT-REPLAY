"""Import validated JSONL rules or cases into the SQLite knowledge base."""

import argparse
from pathlib import Path
import sqlite3
import sys

from pydantic import ValidationError

from ai_ems.knowledge import FaultCase, FaultRule
from ai_ems.storage import KnowledgeStore


def read_records(path: Path, schema, *, demo: bool):
    # 先验证整个文件并保留错误行号，验证通过后再统一写数据库。
    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = schema.model_validate_json(line)
                # 演示条目必须通过 --demo 显式导入。
                if record.synthetic != demo:
                    raise ValueError("synthetic must match import mode (--demo)")
            except (ValidationError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("rules", "cases"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    try:
        schema = FaultRule if args.kind == "rules" else FaultCase
        records = read_records(args.input, schema, demo=args.demo)
        args.db.parent.mkdir(parents=True, exist_ok=True)
        store = KnowledgeStore(args.db)
        store.initialize()
        changed = store.import_records(records)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    print(f"Validated {len(records)} records, changed {changed} SQLite rows in {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
