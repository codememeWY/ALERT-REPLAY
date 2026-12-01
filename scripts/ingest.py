"""Import validated JSON or JSONL rules or cases into the SQLite knowledge base."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from ai_ems.knowledge import FaultCase, FaultRule
from ai_ems.storage import KnowledgeStore


def reject_non_json_number(value: str):
    raise ValueError(f"invalid JSON number: {value}")


def iter_entries(path: Path):
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            try:
                entries = json.load(stream, parse_constant=reject_non_json_number)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if not isinstance(entries, list):
                raise ValueError(f"{path}: expected a JSON array")
            for number, entry in enumerate(entries, 1):
                yield f"{path} record {number}", entry
        elif path.suffix.lower() == ".jsonl":
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                location = f"{path}:{number}"
                try:
                    entry = json.loads(line, parse_constant=reject_non_json_number)
                except ValueError as exc:
                    raise ValueError(f"{location}: {exc}") from exc
                yield location, entry
        else:
            raise ValueError(f"{path}: expected a .json or .jsonl file")


def read_records(path: Path, schema, *, demo: bool):
    # 先校验全部条目，再交给 SQLite 一次性写入。
    records = []
    for location, entry in iter_entries(path):
        try:
            record = schema.model_validate(entry)
            # 演示条目必须通过 --demo 显式导入。
            if record.synthetic != demo:
                raise ValueError("synthetic must match import mode (--demo)")
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
        records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def batch_sources(directory: Path):
    if not directory.is_dir():
        raise ValueError(f"{directory}: expected a knowledge directory")
    # 只扫描知识子目录，采样 CSV 由告警回放流程处理。
    for name, schema in (("rules", FaultRule), ("cases", FaultCase)):
        for path in sorted((directory / name).rglob("*")):
            if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}:
                yield path, schema


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("rules", "cases", "all"))
    parser.add_argument("input", type=Path, help="JSON/JSONL file, or parent of rules/ and cases/ for all")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    try:
        if args.kind == "all":
            sources = list(batch_sources(args.input))
            if not sources:
                raise ValueError(f"{args.input}: no JSON or JSONL files in rules/ or cases/")
        else:
            schema = FaultRule if args.kind == "rules" else FaultCase
            sources = [(args.input, schema)]

        # 所有文件校验通过后，才创建数据库并在一个事务中写入。
        records = []
        for path, schema in sources:
            records.extend(read_records(path, schema, demo=args.demo))
        args.db.parent.mkdir(parents=True, exist_ok=True)
        store = KnowledgeStore(args.db)
        store.initialize()
        changed = store.import_records(records)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    print(f"Validated {len(records)} records from {len(sources)} file(s), "
          f"changed {changed} SQLite rows in {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
