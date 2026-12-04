"""将故障描述向量化，并用 FAISS 检索 SQLite 知识库。"""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import tomllib

from ai_ems.providers.llamapi import LlamaPiClient, LlamaPiError
from ai_ems.retrieval import search_knowledge

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.toml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="故障描述")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if not args.query.strip() or args.top_k < 1:
        parser.error("查询不能为空，且 --top-k 必须大于 0")
    try:
        with args.config.open("rb") as stream:
            client = LlamaPiClient(**tomllib.load(stream)["llamapi"])
        if client.embedding_model not in client.list_models():
            raise LlamaPiError(f"模型未加载 {client.embedding_model}")
        hits = search_knowledge(
            args.db, client.embedding_model, client.embed(args.query),
            top_k=args.top_k, demo=args.demo,
        )
    except (OSError, KeyError, ValueError, sqlite3.Error, RuntimeError) as exc:
        print(f"检索失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(hits, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
