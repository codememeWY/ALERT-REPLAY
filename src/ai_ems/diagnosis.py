"""按故障码和本次采样生成可核对的诊断报告。"""

import csv
from datetime import datetime, timedelta
import math
from pathlib import Path

from ai_ems.storage import KnowledgeStore


def parse_timestamp(text: str) -> datetime:
    timestamp = datetime.fromisoformat(text)
    if timestamp.utcoffset() is None:
        raise ValueError("时间戳必须包含时区")
    return timestamp


def summarize_voltage(
    path: Path, cluster_id: str, alarm_at: datetime, before_s: int, after_s: int
) -> dict:
    start = alarm_at - timedelta(seconds=before_s)
    end = alarm_at + timedelta(seconds=after_s)
    channels = [f"V{number:02d}" for number in range(1, 31)]
    seen = set()
    usable = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp", "cluster_id", "quality", *channels}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("采样 CSV 缺少时间戳、簇编号、质量或电压列")
        for row in reader:
            if row["cluster_id"] != cluster_id:
                continue
            try:
                timestamp = parse_timestamp(row["timestamp"])
                if not start <= timestamp <= end:
                    continue
                if timestamp in seen:
                    raise ValueError("发现重复采样时间")
                seen.add(timestamp)
                if row["quality"] != "good":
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


def diagnose(
    store: KnowledgeStore, fault_code: str, product_family: str, firmware_version: str,
    *, cluster_id: str, alarm_at: datetime, samples: Path | None = None,
    before_s: int = 300, after_s: int = 180, demo: bool = False,
) -> dict:
    if alarm_at.utcoffset() is None or min(before_s, after_s) < 0:
        raise ValueError("告警时间须带时区，窗口秒数须为非负数")
    if not store.path.is_file():
        raise ValueError(f"数据库不存在 {store.path}")
    rules = store.find_rules(fault_code, product_family, firmware_version, demo=demo)
    observations = {}
    if samples is not None:
        voltage = summarize_voltage(samples, cluster_id, alarm_at, before_s, after_s)
        if voltage["valid_frames"]:
            observations["voltage_frames"] = voltage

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
                "cause": cause,
                "rule_id": rule.rule_id,
                "status": "UNCONFIRMED",
                "missing_data": missing_for_cause,
                "supporting_observations_to_check": entry.supporting_observations if entry else [],
            })
    return {
        "fault_code": fault_code,
        "cluster_id": cluster_id,
        "alarm_at": alarm_at.isoformat(),
        "status": ("NO_KNOWLEDGE" if not rules else
                   "INSUFFICIENT_DATA" if missing else "UNCONFIRMED"),
        "observations": observations,
        "sampling_summary": voltage if samples is not None else None,
        "missing_data": sorted(missing),
        "suspected_causes": candidates,
        "rules": [rule.model_dump() for rule in rules],
    }
