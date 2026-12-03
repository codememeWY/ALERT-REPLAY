"""生成供检索使用的文本片段及其来源信息。"""

from dataclasses import dataclass
import re

from ai_ems.knowledge import FaultCase, FaultRule

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Chunk:
    text: str
    source_ref: str
    kind: str
    heading_path: tuple[str, ...] = ()
    record_id: str | None = None
    fault_code: str | None = None
    product_family: str | None = None
    firmware_versions: tuple[str, ...] = ()
    rule_version: str | None = None
    synthetic: bool | None = None
    approval_status: str | None = None


def chunk_record(record: FaultRule | FaultCase) -> Chunk:
    """一条结构化记录保留为一块，完整保留证据要求及判读限制。"""
    if isinstance(record, FaultRule):
        kind, record_id = "rule", record.rule_id
        scope = record.firmware_scope
        versions = (scope,) if isinstance(scope, str) else tuple(scope)
        rule_version = record.version
    else:
        kind, record_id = "case", record.case_id
        versions = (record.firmware_version,)
        rule_version = None

    return Chunk(
        text=record.model_dump_json(indent=2),
        source_ref=record.source_ref,
        kind=kind,
        record_id=record_id,
        fault_code=record.fault_code,
        product_family=record.product_family,
        firmware_versions=versions,
        rule_version=rule_version,
        synthetic=record.synthetic,
        approval_status=record.approval_status,
    )


def chunk_text(
    text: str, source_ref: str, *, markdown: bool = False, max_chars: int = 800
) -> list[Chunk]:
    """先按 Markdown 标题分节，再按段落和句子切分超长正文。"""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    headings: list[tuple[int, str]] = []
    lines: list[str] = []
    chunks: list[Chunk] = []
    fence = ""

    def flush_section() -> None:
        heading_path = tuple(title for _, title in headings)
        body = "\n".join(lines).strip()
        # 标题路径随每个片段返回，检索时可以一并传给模型。
        while len(body) > max_chars:
            window = body[:max_chars]
            boundary = window.rfind("\n\n")
            if boundary <= 0:
                boundary = max(window.rfind(mark) for mark in "。！？.!?\n") + 1
            end = boundary if boundary > 0 else max_chars
            chunks.append(Chunk(body[:end].rstrip(), source_ref, "document", heading_path))
            body = body[end:].lstrip()
        if body:
            chunks.append(Chunk(body, source_ref, "document", heading_path))
        lines.clear()

    for line in text.splitlines():
        marker = FENCE.match(line) if markdown else None
        heading = HEADING.match(line) if markdown and not fence else None
        if marker:
            ticks, remainder = marker.groups()
            if not fence:
                fence = ticks
            elif ticks.startswith(fence) and not remainder.strip():
                fence = ""
        if heading:
            flush_section()
            marks, title = heading.groups()
            level = len(marks)
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))
        else:
            lines.append(line)
    flush_section()
    return chunks
