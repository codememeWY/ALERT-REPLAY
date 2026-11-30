"""Probe the installed LlamaPi models with synthetic input."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import tomllib

from ai_ems.providers.llamapi import LlamaPiClient, LlamaPiError

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.toml"
FAULT = "模拟数据：3号温度测点突然升高，相邻测点正常，缺少历史趋势。"
MESSAGES = [
    {"role": "system", "content": "仅根据提供的资料列出待确认原因、缺失项和引用。"},
    {
        "role": "user",
        "content": FAULT + " 模拟规则 RULE-DEMO-001：单点温升需区分真实局部过热和采样异常。",
    },
]


def ensure_models(client: LlamaPiClient, load_config: dict) -> None:
    # 实际加载状态以 LlamaPi 返回的实例列表为准，配置只描述如何加载。
    models = client.list_models()
    print("Available models:", ", ".join(models) or "(none)", flush=True)
    required = (client.embedding_model, client.chat_model)
    for model_id in dict.fromkeys(required):
        if model_id in models:
            continue
        spec = load_config.get(model_id)
        if not spec:
            raise LlamaPiError(f"No [model_load] entry for {model_id}")
        print(f"Loading {model_id}...", flush=True)
        try:
            subprocess.run(
                ["llamapi", "load", spec["model"], "--platform", spec["platform"]],
                check=True,
                timeout=180,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as exc:
            raise LlamaPiError(f"Failed to load {model_id}: exit code {exc.returncode}") from exc
        except subprocess.TimeoutExpired as exc:
            raise LlamaPiError(f"Loading {model_id} timed out") from exc
        # CLI 成功后再确认 API 已能看到本次需要的实例 ID。
        models = client.list_models()
        if model_id not in models:
            raise LlamaPiError(f"{model_id} is still missing after load")

    missing = set(required).difference(models)
    if missing:
        raise LlamaPiError("Required model IDs missing: " + ", ".join(sorted(missing)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    try:
        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        client = LlamaPiClient(**config["llamapi"])
        ensure_models(client, config.get("model_load", {}))

        # 第一轮记录实际向量维度，后续各轮用同一维度校验。
        dimension = None
        for number in range(1, args.rounds + 1):
            before = perf_counter()
            vector = client.embed(FAULT)
            embedding_ms = (perf_counter() - before) * 1000
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                raise LlamaPiError("Embedding dimension changed between requests")
            print(f"Round {number}: embedding {dimension} dims, {embedding_ms:.0f} ms", flush=True)
            # 这里给 Qwen 的规则来自模拟消息，向量检索将在业务流程中接入。
            before = perf_counter()
            reply = client.chat(MESSAGES)
            chat_ms = (perf_counter() - before) * 1000
            print(f"Round {number}: chat {chat_ms:.0f} ms\n{reply}", flush=True)
    except (OSError, ValueError, KeyError, TypeError, LlamaPiError) as exc:
        print(f"Probe failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
