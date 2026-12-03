"""查看或删除故障知识库中的规则和案例。"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data/runtime/demo.sqlite3"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 文件路径")
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="列出记录编号")
    list_parser.add_argument("kind", choices=("all", "rules", "cases"), default="all", nargs="?")
    show_parser = commands.add_parser("show", help="按编号查看完整 JSON")
    show_parser.add_argument("kind", choices=("rules", "cases"))
    show_parser.add_argument("record_id")
    delete_parser = commands.add_parser("delete", help="按编号删除一条记录")
    delete_parser.add_argument("kind", choices=("rules", "cases"))
    delete_parser.add_argument("record_id")
    delete_parser.add_argument("--version", help="规则版本，删除规则时必填")
    delete_parser.add_argument("--scope", required=True, choices=("demo", "real"))
    delete_parser.add_argument("--yes", action="store_true", required=True, help="确认删除")
    args = parser.parse_args()
    if args.command == "delete":
        if args.kind == "rules" and not args.version:
            delete_parser.error("删除规则时必须指定 --version")
        if args.kind == "cases" and args.version is not None:
            delete_parser.error("历史案例无需指定 --version")

    try:
        # 查询以只读方式打开，删除以读写方式打开。两种模式都要求数据库已存在。
        mode = "rw" if args.command == "delete" else "ro"
        uri = args.db.resolve().as_uri() + f"?mode={mode}"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            if args.command == "list":
                if args.kind in ("all", "rules"):
                    rows = db.execute(
                        "SELECT rule_id, version, synthetic FROM fault_rules "
                        "ORDER BY rule_id, version, synthetic"
                    ).fetchall()
                    print(f"故障排查规则：{len(rows)} 条")
                    for rule_id, version, synthetic in rows:
                        print(f"  {rule_id}  版本 {version}  {'演示' if synthetic else '真实'}")
                if args.kind in ("all", "cases"):
                    rows = db.execute(
                        "SELECT case_id, synthetic FROM fault_cases ORDER BY case_id, synthetic"
                    ).fetchall()
                    print(f"历史故障案例：{len(rows)} 条")
                    for case_id, synthetic in rows:
                        print(f"  {case_id}  {'演示' if synthetic else '真实'}")
                if args.kind == "all" and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'knowledge_vectors'"
                ).fetchone():
                    for model_id, dimension, count in db.execute("""
                        SELECT model_id, dimension, COUNT(*) FROM knowledge_vectors
                        GROUP BY model_id, dimension ORDER BY model_id, dimension
                    """):
                        print(f"知识向量：{count} 条，{dimension} 维，模型 {model_id}")
                return 0

            if args.command == "delete":
                # 用完整主键锁定唯一记录，同编号的其他版本和数据范围不受影响。
                synthetic = args.scope == "demo"
                with db:
                    if args.kind == "rules":
                        cursor = db.execute(
                            "DELETE FROM fault_rules WHERE rule_id = ? AND version = ? AND synthetic = ?",
                            (args.record_id, args.version, synthetic),
                        )
                    else:
                        cursor = db.execute(
                            "DELETE FROM fault_cases WHERE case_id = ? AND synthetic = ?",
                            (args.record_id, synthetic),
                        )
                if cursor.rowcount != 1:
                    print(f"未找到要删除的记录 {args.record_id}", file=sys.stderr)
                    return 1
                print(f"已删除 {args.record_id}（{args.scope}）")
                return 0

            # 同一编号可能有多个规则版本，全部展示以便核对。
            query = (
                "SELECT body FROM fault_rules WHERE rule_id = ? ORDER BY version, synthetic"
                if args.kind == "rules"
                else "SELECT body FROM fault_cases WHERE case_id = ? ORDER BY synthetic"
            )
            records = [json.loads(body) for (body,) in db.execute(query, (args.record_id,))]
            if not records:
                print(f"未找到记录 {args.record_id}", file=sys.stderr)
                return 1
            print(json.dumps(records[0] if len(records) == 1 else records, ensure_ascii=False, indent=2))
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"操作失败（{args.db}）：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
