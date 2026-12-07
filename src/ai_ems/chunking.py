"""生成供检索使用的文本片段及其来源信息。

当前策略
- 规则和案例按业务记录切分，一条记录生成一块。
- Markdown 先按标题分节，再优先在段落和句尾切分超长正文。
- 纯文本使用同样的正文切分逻辑，必要时按字符上限断开。

待接入的策略与解析入口
- 固定长度滑窗：按设定长度切分，相邻片段保留可配置的重叠内容。
- 表格切片：按业务记录聚合行，保留列名、工作表名及行号。
- 语义切片：根据相邻段落的主题变化选择切分点。
- 父子切片：为子片段记录父节关联，供检索命中后回取完整小节。
- Word、Excel 和 PDF 需要先解析正文、标题、表格或页码，再应用相应策略。
"""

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


def case_search_text(case: FaultCase) -> str:
    """检索使用现场现象，事后复核与根因在命中后从原文取回。"""
    return f"{case.fault_code}\n{case.symptoms}"
