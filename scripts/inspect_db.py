"""查看故障知识库中的规则和案例。"""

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
    args = parser.parse_args()

    try:
        # 只读模式在文件不存在时会报错，避免误建一份空数据库。
        uri = args.db.resolve().as_uri() + "?mode=ro"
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
        print(f"查看失败（{args.db}）：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
