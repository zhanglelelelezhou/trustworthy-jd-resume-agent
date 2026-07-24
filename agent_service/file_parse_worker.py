from __future__ import annotations

import io
import json
import posixpath
import re
import socket
import struct
import sys
import zipfile
from xml.etree import ElementTree

import fitz


class WorkerRejection(Exception):
    def __init__(self, code: str, message: str, *, security: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.security = security


def _disable_network() -> None:
    def blocked(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("network disabled in file parser")

    socket.socket = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket.getaddrinfo = blocked  # type: ignore[assignment]


def _bounded_text_result(
    *,
    document_format: str,
    blocks: list[dict[str, str]],
    limits: dict[str, int | float | str],
    page_count: int | None = None,
) -> dict[str, object]:
    full_text = "\n".join(block["text"] for block in blocks if block["text"].strip()).strip()
    if not full_text:
        raise WorkerRejection(
            "file_no_extractable_text",
            "文件没有可确认的文字层，请改用粘贴文本或重新导出。",
        )
    max_characters = int(limits["max_characters"])
    if len(full_text) > max_characters:
        raise WorkerRejection(
            "file_text_limit_exceeded",
            "提取文字超过资源上限。",
            security=True,
        )
    return {
        "ok": True,
        "document_format": document_format,
        "full_text": full_text,
        "blocks": blocks,
        "warnings": [],
        "page_count": page_count,
    }


def _parse_plain(data: bytes, document_format: str, limits: dict[str, object]) -> dict[str, object]:
    if b"\x00" in data:
        raise WorkerRejection("plain_text_binary_content", "文本文件包含二进制空字节。", security=True)
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise WorkerRejection(
            "plain_text_not_utf8",
            "TXT 和 Markdown 必须使用 UTF-8 编码。",
        ) from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [
        {"locator": f"第 {line_number} 行", "text": line.strip()}
        for line_number, line in enumerate(text.split("\n"), start=1)
        if line.strip()
    ]
    return _bounded_text_result(
        document_format=document_format,
        blocks=blocks,
        limits=limits,  # type: ignore[arg-type]
    )


def _safe_zip_name(name: str) -> bool:
    if "\\" in name or "\x00" in name or name.startswith(("/", "\\")):
        return False
    normalized = posixpath.normpath(name)
    return normalized != ".." and not normalized.startswith("../") and ":" not in normalized


def _parse_docx(data: bytes, limits: dict[str, object]) -> dict[str, object]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise WorkerRejection("docx_container_invalid", "DOCX 容器结构无效。", security=True) from exc
    with archive:
        entries = archive.infolist()
        if len(entries) > int(limits["max_docx_entries"]):
            raise WorkerRejection("docx_entry_limit_exceeded", "DOCX 条目数量超过上限。", security=True)
        total_uncompressed = 0
        for entry in entries:
            if not _safe_zip_name(entry.filename):
                raise WorkerRejection("docx_path_traversal", "DOCX 包含不安全路径。", security=True)
            if entry.flag_bits & 0x1:
                raise WorkerRejection("docx_encrypted_entry", "不支持加密 DOCX 条目。", security=True)
            total_uncompressed += entry.file_size
            if total_uncompressed > int(limits["max_docx_uncompressed_bytes"]):
                raise WorkerRejection("docx_uncompressed_limit_exceeded", "DOCX 解压总量超过上限。", security=True)
            if entry.file_size > 0:
                ratio = entry.file_size / max(1, entry.compress_size)
                if ratio > float(limits["max_docx_compression_ratio"]):
                    raise WorkerRejection("docx_compression_ratio_exceeded", "DOCX 压缩倍率异常。", security=True)

        names = {entry.filename for entry in entries}
        required = {"[Content_Types].xml", "word/document.xml"}
        if not required.issubset(names):
            raise WorkerRejection("docx_required_part_missing", "文件不是可识别的 DOCX 正文容器。", security=True)
        lowered_names = {name.casefold() for name in names}
        if any(
            marker in name
            for name in lowered_names
            for marker in ("vbaproject.bin", "word/embeddings/", "word/activex/", "oleobject")
        ):
            raise WorkerRejection("docx_active_or_embedded_content", "DOCX 包含宏、OLE 或嵌入对象。", security=True)

        content_types = archive.read("[Content_Types].xml")
        if b"macroEnabled" in content_types or b"vbaProject" in content_types:
            raise WorkerRejection("docx_macro_content", "不支持含宏的 Word 文档。", security=True)

        for relation_name in sorted(name for name in names if name.endswith(".rels")):
            relation_xml = archive.read(relation_name)
            if b"<!DOCTYPE" in relation_xml or b"<!ENTITY" in relation_xml:
                raise WorkerRejection("docx_xml_entity", "DOCX 关系包含不允许的 XML 实体。", security=True)
            try:
                relation_root = ElementTree.fromstring(relation_xml)
            except ElementTree.ParseError as exc:
                raise WorkerRejection("docx_relationship_invalid", "DOCX 关系结构损坏。", security=True) from exc
            for relation in relation_root.iter():
                target_mode = relation.attrib.get("TargetMode", "")
                target = relation.attrib.get("Target", "")
                if target_mode.casefold() == "external":
                    raise WorkerRejection("docx_external_relationship", "DOCX 包含外部关系。", security=True)
                if target and (not _safe_zip_name(target) or target.startswith(("http:", "https:", "file:"))):
                    raise WorkerRejection("docx_unsafe_relationship", "DOCX 关系目标不安全。", security=True)

        document_xml = archive.read("word/document.xml")
        if b"<!DOCTYPE" in document_xml or b"<!ENTITY" in document_xml:
            raise WorkerRejection("docx_xml_entity", "DOCX 正文包含不允许的 XML 实体。", security=True)
        try:
            root = ElementTree.fromstring(document_xml)
        except ElementTree.ParseError as exc:
            raise WorkerRejection("docx_document_xml_invalid", "DOCX 正文 XML 损坏。", security=True) from exc

        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        blocks: list[dict[str, str]] = []
        paragraph_number = 0
        for paragraph in root.iter(f"{namespace}p"):
            pieces: list[str] = []
            for node in paragraph.iter():
                if node.tag == f"{namespace}t" and node.text:
                    pieces.append(node.text)
                elif node.tag == f"{namespace}tab":
                    pieces.append("\t")
                elif node.tag in {f"{namespace}br", f"{namespace}cr"}:
                    pieces.append("\n")
            text = "".join(pieces).strip()
            if text:
                paragraph_number += 1
                blocks.append({"locator": f"第 {paragraph_number} 段", "text": text})
        return _bounded_text_result(
            document_format="docx",
            blocks=blocks,
            limits=limits,  # type: ignore[arg-type]
        )


_PDF_ACTIVE_TOKEN = re.compile(
    rb"/(?:JavaScript|JS|OpenAction|AA|Launch|EmbeddedFile|EmbeddedFiles|RichMedia|XFA|SubmitForm|GoToR|URI)\b"
)


def _parse_pdf(data: bytes, limits: dict[str, object]) -> dict[str, object]:
    if _PDF_ACTIVE_TOKEN.search(data):
        raise WorkerRejection("pdf_active_or_external_content", "PDF 包含活动内容、附件或外部动作。", security=True)
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise WorkerRejection("pdf_structure_invalid", "PDF 结构无效或解析器拒绝该文件。", security=True) from exc
    with document:
        if document.needs_pass:
            raise WorkerRejection("pdf_encrypted", "不支持加密 PDF。", security=True)
        if document.page_count < 1 or document.page_count > int(limits["max_pdf_pages"]):
            raise WorkerRejection("pdf_page_limit_exceeded", "PDF 页数超过上限。", security=True)
        if getattr(document, "embfile_count", lambda: 0)() > 0:
            raise WorkerRejection("pdf_embedded_file", "PDF 包含嵌入附件。", security=True)
        blocks: list[dict[str, str]] = []
        total_characters = 0
        for index, page in enumerate(document, start=1):
            for link in page.get_links():
                if link.get("kind") in {fitz.LINK_URI, fitz.LINK_LAUNCH, fitz.LINK_GOTOR}:
                    raise WorkerRejection("pdf_external_link", "PDF 包含外部链接或启动动作。", security=True)
            text = page.get_text("text", sort=True).strip()
            total_characters += len(text)
            if total_characters > int(limits["max_characters"]):
                raise WorkerRejection("file_text_limit_exceeded", "提取文字超过资源上限。", security=True)
            if text:
                blocks.append({"locator": f"第 {index} 页", "text": text})
        return _bounded_text_result(
            document_format="pdf",
            blocks=blocks,
            limits=limits,  # type: ignore[arg-type]
            page_count=document.page_count,
        )


def _read_request() -> tuple[dict[str, object], bytes]:
    header_length_bytes = sys.stdin.buffer.read(4)
    if len(header_length_bytes) != 4:
        raise WorkerRejection("worker_protocol_invalid", "隔离解析协议无效。", security=True)
    header_length = struct.unpack(">I", header_length_bytes)[0]
    if header_length < 2 or header_length > 64_000:
        raise WorkerRejection("worker_header_limit", "隔离解析请求头超限。", security=True)
    header = json.loads(sys.stdin.buffer.read(header_length).decode("utf-8"))
    data = sys.stdin.buffer.read(int(header["limits"]["max_file_bytes"]) + 1)
    if len(data) > int(header["limits"]["max_file_bytes"]):
        raise WorkerRejection("file_size_limit_exceeded", "文件超过大小上限。", security=True)
    return header, data


def main() -> None:
    _disable_network()
    try:
        header, data = _read_request()
        document_format = str(header["document_format"])
        limits = header["limits"]
        if document_format in {"txt", "markdown"}:
            result = _parse_plain(data, document_format, limits)  # type: ignore[arg-type]
        elif document_format == "docx":
            result = _parse_docx(data, limits)  # type: ignore[arg-type]
        elif document_format == "pdf":
            result = _parse_pdf(data, limits)  # type: ignore[arg-type]
        else:
            raise WorkerRejection("file_format_unsupported", "隔离解析器不支持该格式。")
    except WorkerRejection as exc:
        result = {
            "ok": False,
            "error": {"code": exc.code, "message": exc.message, "security": exc.security},
        }
    except Exception:
        result = {
            "ok": False,
            "error": {
                "code": "file_parse_failed",
                "message": "隔离解析任务失败，未产生可用文字。",
                "security": False,
            },
        }
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(encoded)


if __name__ == "__main__":
    main()
