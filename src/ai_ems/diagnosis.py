"""按故障码和本次采样生成可核对的诊断报告。"""

import csv
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re

from ai_ems.chunking import case_search_text
from ai_ems.knowledge import FaultCase
from ai_ems.providers.llamapi import LlamaPiClient, LlamaPiError
from ai_ems.ranking import cause_id, rank_causes
from ai_ems.retrieval import search_knowledge
from ai_ems.storage import KnowledgeStore


def parse_timestamp(text: str) -> datetime:
    timestamp = datetime.fromisoformat(text)
    if timestamp.utcoffset() is None:
        raise ValueError("时间戳必须包含时区")
    return timestamp


def summarize_voltage(
    path: Path, cluster_id: str, alarm_at: datetime, before_s: int, after_s: int,
    *, timestamp_column: str = "timestamp", cluster_column: str = "cluster_id",
    quality_column: str = "quality", voltage_columns: list[str] | None = None,
) -> dict:
    start = alarm_at - timedelta(seconds=before_s)
    end = alarm_at + timedelta(seconds=after_s)
    seen = set()
    usable = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        # 默认从表头发现 V01、V02 等通道，其他命名通过显式映射接入。
        channels = voltage_columns if voltage_columns is not None else [
            name for name in headers if re.fullmatch(r"V[0-9]+", name)
        ]
        required = [timestamp_column, cluster_column, quality_column, *channels]
        if not channels:
            raise ValueError("找不到电压列，请通过 --voltage-column 指定")
        if len(set(required)) != len(required) or any(headers.count(name) != 1 for name in required):
            raise ValueError("采样 CSV 的列映射包含缺失或重复列")
        for row in reader:
            if row[cluster_column] != cluster_id:
                continue
            try:
                timestamp = parse_timestamp(row[timestamp_column])
                if not start <= timestamp <= end:
                    continue
                if timestamp in seen:
                    raise ValueError("发现重复采样时间")
                seen.add(timestamp)
                if row[quality_column] != "good":
                    continue
                values = [float(row[channel]) for channel in channels]
                if not all(map(math.isfinite, values)):
                    raise ValueError("电压包含非有限数值")
                usable.append((timestamp, values))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc

    summary = {
        "source": str(path),
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "voltage_channel_count": len(channels),
        "frame_count": len(seen),
        "valid_frames": len(usable),
        "excluded_frames": len(seen) - len(usable),
    }
    if usable:
        # 最大压差来自同一秒的整簇读数，不跨时间拼接最高和最低电压。
        timestamp, values = max(usable, key=lambda frame: max(frame[1]) - min(frame[1]))
        summary["max_spread"] = {
            "volts": round(max(values) - min(values), 6),
            "timestamp": timestamp.isoformat(),
            "highest_channel": channels[values.index(max(values))],
            "lowest_channel": channels[values.index(min(values))],
        }
    return summary



def summarize_temperature(path: Path, cluster: str, point: str, neighbors: list[str],
                          start: datetime, end: datetime) -> dict:
    """读取显式映射的温度测点，保留采样质量和可观察的变化。"""
    readings: dict[str, dict[datetime, tuple[float, str]]] = {
        name: {} for name in [point, *neighbors]
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"timestamp", "asset_id", "point_id", "value", "unit", "quality"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError("温度 CSV 缺少 timestamp、asset_id、point_id、value、unit 或 quality")
        for row in reader:
            name = row["point_id"]
            if row["asset_id"] != cluster or name not in readings:
                continue
            try:
                stamp = parse_timestamp(row["timestamp"])
                if not start <= stamp <= end:
                    continue
                if stamp in readings[name]:
                    raise ValueError("温度测点存在重复时间戳")
                value = float(row["value"]) if row["quality"] == "good" else 0.0
                if row["unit"] != "degC" or not math.isfinite(value):
                    raise ValueError("温度单位须为 degC，且有效读数须为有限数值")
                readings[name][stamp] = (value, row["quality"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc

    trends = {}
    latest = {}
    quality = {}
    for name, samples in readings.items():
        valid = [(stamp, value) for stamp, (value, status) in sorted(samples.items())
                 if status == "good"]
        abnormal_times = [stamp.isoformat() for stamp, (_, status) in sorted(samples.items())
                          if status != "good"]
        if samples:
            quality[name] = {"total": len(samples), "valid": len(valid),
                             "excluded_timestamps": abnormal_times}
        if valid:
            latest[name] = {"timestamp": valid[-1][0].isoformat(), "value": valid[-1][1]}
        if len(valid) >= 2:
            peak_time, peak = max(valid, key=lambda sample: sample[1])
            jumps = [(right[1] - left[1], (right[0] - left[0]).total_seconds())
                     for left, right in zip(valid, valid[1:])]
            rise, rise_span = max(jumps)
            fall, fall_span = min(jumps)
            trends[name] = {
                "largest_rise_c": round(max(0, rise), 6), "rise_span_s": rise_span,
                "largest_fall_c": round(max(0, -fall), 6), "fall_span_s": fall_span,
                "first_at": valid[0][0].isoformat(), "last_at": valid[-1][0].isoformat(),
                "first_c": valid[0][1], "last_c": valid[-1][1],
                "peak_c": peak, "peak_at": peak_time.isoformat(),
                "min_c": min(value for _, value in valid), "valid_samples": len(valid),
            }
    observations = {}
    if point in latest:
        observations["cell_temperature_c"] = latest[point]
    if point in trends:
        observations["temperature_trend"] = trends[point]
    if neighbors and all(name in latest for name in neighbors):
        observations["neighbor_temperatures_c"] = {name: latest[name] for name in neighbors}
    if neighbors and all(name in trends for name in neighbors):
        observations["neighbor_temperature_trends"] = {name: trends[name] for name in neighbors}
    if point in quality:
        observations["sample_quality"] = quality
    return observations

def diagnose(
    store: KnowledgeStore, fault_code: str, product_family: str, firmware_version: str,
    *, cluster_id: str, alarm_at: datetime, samples: Path | None = None,
    before_s: int = 300, after_s: int = 180, demo: bool = False,
    timestamp_column: str = "timestamp", cluster_column: str = "cluster_id",
    quality_column: str = "quality", voltage_columns: list[str] | None = None,
    temperature_samples: Path | None = None, temperature_point: str | None = None,
    neighbor_points: list[str] | None = None, client: LlamaPiClient | None = None,
    reranker_model: str | None = None, explain: bool = False,
    supplemental_evidence: dict | None = None,
) -> dict:
    if alarm_at.utcoffset() is None or min(before_s, after_s) < 0:
        raise ValueError("告警时间须带时区，窗口秒数须为非负数")
    if not store.path.is_file():
        raise ValueError(f"数据库不存在 {store.path}")
    rules = store.find_rules(fault_code, product_family, firmware_version, demo=demo)
    observations = {}
    if samples is not None:
        voltage = summarize_voltage(
            samples, cluster_id, alarm_at, before_s, after_s,
            timestamp_column=timestamp_column, cluster_column=cluster_column,
            quality_column=quality_column, voltage_columns=voltage_columns,
        )
        if voltage["valid_frames"]:
            observations["voltage_frames"] = voltage

    if temperature_samples is not None:
        if not temperature_point:
            raise ValueError("提供温度文件时必须指定告警温度测点")
        observations.update(summarize_temperature(
            temperature_samples, cluster_id, temperature_point, neighbor_points or [],
            alarm_at - timedelta(seconds=before_s), alarm_at + timedelta(seconds=after_s),
        ))

    if supplemental_evidence:
        required = {field for rule in rules for field in rule.required_data}
        required.update(field for rule in rules for entry in rule.cause_evidence
                        for field in entry.required_data)
        computed = {"voltage_frames", "cell_temperature_c", "temperature_trend", "sample_quality",
                    "neighbor_temperatures_c", "neighbor_temperature_trends"}
        reserved = supplemental_evidence.keys() & computed
        if reserved:
            raise ValueError("这些字段须通过采样提供：" + ", ".join(sorted(reserved)))
        unknown = supplemental_evidence.keys() - required
        if rules and unknown:
            raise ValueError("证据字段不在适用规则中：" + ", ".join(sorted(unknown)))
        # 优先使用程序从采样算出的观测，外部证据可补充电流、冷却或复核记录。
        for field, evidence in supplemental_evidence.items():
            if field in required:
                observations.setdefault(field, evidence)

    evidence_ids = {key: f"E{index}" for index, key in enumerate(sorted(observations), 1)}
    # 证据按字段名匹配。电压质量只适用于电压帧，不能填充温度质量。
    candidates = []
    missing = set()
    for rule in rules:
        missing.update(set(rule.required_data) - observations.keys())
        evidence = {entry.cause: entry for entry in rule.cause_evidence}
        for cause in rule.possible_causes:
            entry = evidence.get(cause)
            needed = entry.required_data if entry else rule.required_data
            missing_for_cause = sorted(set(needed) - observations.keys())
            missing.update(missing_for_cause)
            candidates.append({
                "cause_id": cause_id(rule.rule_id, rule.version, cause),
                "cause": cause,
                "rule_id": rule.rule_id,
                "rule_version": rule.version,
                "evidence_ids": [evidence_ids[key] for key in needed if key in evidence_ids],
                "limits": entry.limits if entry else [],
                "status": "UNCONFIRMED",
                "missing_data": missing_for_cause,
                "supporting_observations_to_check": entry.supporting_observations if entry else [],
            })
    report = {
        "fault_code": fault_code,
        "cluster_id": cluster_id,
        "alarm_at": alarm_at.isoformat(),
        "status": ("NO_KNOWLEDGE" if not rules else
                   "INSUFFICIENT_DATA" if missing else "UNCONFIRMED"),
        "observations": observations,
        "evidence": [{"id": identifier, "field": field, "value": observations[field]}
                     for field, identifier in evidence_ids.items()],
        "ranked_causes": [],
        "sampling_summary": voltage if samples is not None else None,
        "missing_data": sorted(missing),
        "suspected_causes": candidates,
        "rules": [rule.model_dump() for rule in rules],
    }

    report["history"] = {"method": "skipped", "cases": []}
    report["warnings"] = []
    # 仅用规则要求且实际观测到的证据召回案例。
    relevant = {key: value for key, value in observations.items()
                if any(key in rule.required_data or any(key in entry.required_data
                       for entry in rule.cause_evidence) for rule in rules)}
    if client is not None and relevant:
        query = fault_code + " " + rules[0].fault_name
        trend = relevant.get("temperature_trend")
        if trend:
            query += (
                f"。告警测点从{trend['first_c']}℃变化到{trend['last_c']}℃，"
                f"最高{trend['peak_c']}℃，"
                f"最大升温{trend['largest_rise_c']}℃（间隔{trend['rise_span_s']:g}秒），"
                f"最大回落{trend['largest_fall_c']}℃（间隔{trend['fall_span_s']:g}秒）"
            )
        for name, neighbor in relevant.get("neighbor_temperature_trends", {}).items():
            query += f"。相邻测点{name}温度范围{neighbor['min_c']}至{neighbor['peak_c']}℃"
        quality = relevant.get("sample_quality", {}).get(temperature_point, {})
        if quality.get("excluded_timestamps"):
            query += f"。告警测点有{len(quality['excluded_timestamps'])}个无效或质量未知的读数"
        extra = {key: value for key, value in relevant.items()
                 if key not in {"temperature_trend", "sample_quality", "cell_temperature_c",
                                "neighbor_temperature_trends", "neighbor_temperatures_c"}}
        if extra or not trend:
            query += "。" + json.dumps(extra if trend else relevant, ensure_ascii=False)
        try:
            hits = search_knowledge(
                store.path, client.embedding_model, client.embed(query),
                top_k=10 if reranker_model else 3, demo=demo,
                case_scope=(fault_code, product_family, firmware_version),
            )
            method = "faiss"
            if reranker_model and len(hits) > 1:
                documents = [case_search_text(FaultCase.model_validate(hit["record"])) for hit in hits]
                try:
                    ranking = client.rerank(reranker_model, query, documents)
                    hits = [{**hits[index], "rerank_score": score} for index, score in ranking]
                    method = "faiss+reranker"
                except LlamaPiError as exc:
                    report["warnings"].append(f"重排失败，使用 FAISS 顺序：{exc}")
            report["history"] = {"method": method, "cases": hits[:3]}
        except LlamaPiError as exc:
            report["warnings"].append(f"历史案例检索失败：{exc}")
    if client is not None and explain and rules:
        try:
            report["ranked_causes"] = rank_causes(client, report)
        except (LlamaPiError, ValueError) as exc:
            report["warnings"].append(f"模型排序失败，保留证据报告：{exc}")
    return report
