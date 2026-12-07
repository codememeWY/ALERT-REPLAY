"""根据故障码和告警窗口采样查询规则、汇总证据。"""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from ai_ems.diagnosis import diagnose, parse_timestamp
from ai_ems.storage import KnowledgeStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fault_code")
    parser.add_argument("--product", required=True)
    parser.add_argument("--firmware", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--alarm-at", required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--cluster-column", default="cluster_id")
    parser.add_argument("--quality-column", default="quality")
    parser.add_argument("--voltage-column", action="append", help="指定电压列，可多次传入")
    parser.add_argument("--before-s", type=int, default=300)
    parser.add_argument("--after-s", type=int, default=180)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    try:
        result = diagnose(
            KnowledgeStore(args.db), args.fault_code, args.product, args.firmware,
            cluster_id=args.cluster, alarm_at=parse_timestamp(args.alarm_at),
            samples=args.samples, before_s=args.before_s, after_s=args.after_s, demo=args.demo,
            timestamp_column=args.timestamp_column, cluster_column=args.cluster_column,
            quality_column=args.quality_column, voltage_columns=args.voltage_column,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"诊断失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
