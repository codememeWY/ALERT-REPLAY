"""将 SQLite 中的规则和案例向量化，并写回同一个数据库。"""

import argparse
from pathlib import Path
import sqlite3
import sys
import tomllib

from ai_ems.providers.llamapi import LlamaPiClient, LlamaPiError
from ai_ems.storage import KnowledgeStore

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.toml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    try:
        if not args.db.is_file():
            raise ValueError(f"数据库不存在 {args.db}")
        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        client = LlamaPiClient(**config["llamapi"])
        store = KnowledgeStore(args.db)
        store.initialize()
        changed = store.embed_records(client.embedding_model, client.embed, demo=args.demo)
    except (OSError, KeyError, ValueError, sqlite3.Error, LlamaPiError) as exc:
        print(f"向量入库失败：{exc}", file=sys.stderr)
        return 1
    print(f"已写入 {changed} 条向量，模型 {client.embedding_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
