from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .domain import (
    BusinessStage,
    SecurityEvent,
    SecurityEventResolution,
    SecurityEventSourceRef,
    SecurityRiskLevel,
    StrictModel,
)
from .errors import FileIngestionError


class FileParseLimits(StrictModel):
    policy_version: str = "file-parse-policy-v1"
    max_file_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    max_characters: int = Field(default=200_000, gt=0)
    max_pdf_pages: int = Field(default=40, gt=0)
    max_docx_entries: int = Field(default=2_000, gt=0)
    max_docx_uncompressed_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_docx_compression_ratio: float = Field(default=100, gt=1)
    worker_timeout_seconds: float = Field(default=8, gt=0)
    worker_memory_bytes: int = Field(default=384 * 1024 * 1024, gt=64 * 1024 * 1024)
    max_worker_output_bytes: int = Field(default=2 * 1024 * 1024, gt=0)


class ParsedTextBlock(StrictModel):
    locator: str = Field(min_length=1)
    text: str = Field(min_length=1)


class FileImportPreview(StrictModel):
    import_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    original_file_name: str = Field(min_length=1)
    document_format: Literal["txt", "markdown", "pdf", "docx"]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parse_policy_version: str = Field(min_length=1)
    full_text: str = Field(min_length=1)
    blocks: list[ParsedTextBlock] = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)
    character_count: int = Field(gt=0)
    page_count: int | None = Field(default=None, gt=0)
    parsed_at: datetime
    confirmed: bool = False
    confirmed_at: datetime | None = None

    @model_validator(mode="after")
    def validate_confirmation_and_count(self) -> "FileImportPreview":
        if self.confirmed != (self.confirmed_at is not None):
            raise ValueError("文件确认状态与确认时间不一致。")
        if self.character_count != len(self.full_text):
            raise ValueError("文件字符统计与解析正文不一致。")
        return self


class FileImportResponse(StrictModel):
    preview: FileImportPreview


class ConfirmFileImportRequest(StrictModel):
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class InMemoryFileImportRepository:
    def __init__(self) -> None:
        self._items: dict[str, FileImportPreview] = {}
        self._lock = threading.RLock()

    def save(self, preview: FileImportPreview) -> FileImportPreview:
        with self._lock:
            self._items[preview.import_id] = preview.model_copy(deep=True)
            return preview.model_copy(deep=True)

    def get(self, session_id: str, import_id: str) -> FileImportPreview:
        with self._lock:
            preview = self._items.get(import_id)
            if preview is None or preview.session_id != session_id:
                raise FileIngestionError("file_import_not_found", "文件解析预览不存在或已随服务重启清除。", 404)
            return preview.model_copy(deep=True)

    def confirm(
        self,
        *,
        session_id: str,
        import_id: str,
        content_sha256: str,
    ) -> FileImportPreview:
        with self._lock:
            preview = self._items.get(import_id)
            if preview is None or preview.session_id != session_id:
                raise FileIngestionError("file_import_not_found", "文件解析预览不存在或已随服务重启清除。", 404)
            if preview.content_sha256 != content_sha256:
                raise FileIngestionError("file_import_stale", "文件解析内容已经变化，请重新查看预览。", 409)
            if not preview.confirmed:
                preview = preview.model_copy(
                    update={"confirmed": True, "confirmed_at": datetime.now(timezone.utc)}
                )
                self._items[import_id] = preview.model_copy(deep=True)
            return preview.model_copy(deep=True)

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            import_ids = [
                import_id
                for import_id, preview in self._items.items()
                if preview.session_id == session_id
            ]
            for import_id in import_ids:
                del self._items[import_id]
            return len(import_ids)


def decode_file_name_header(encoded: str) -> str:
    try:
        padding = "=" * (-len(encoded) % 4)
        raw = base64.urlsafe_b64decode((encoded + padding).encode("ascii"))
        return raw.decode("utf-8", errors="strict")
    except (ValueError, UnicodeDecodeError) as exc:
        raise FileIngestionError("file_name_header_invalid", "文件名标头不是有效的 UTF-8 Base64URL。") from exc


class _WindowsJobGuard:
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _BASIC_LIMITS(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _EXTENDED_LIMITS(ctypes.Structure):
        pass

    _EXTENDED_LIMITS._fields_ = [
        ("BasicLimitInformation", _BASIC_LIMITS),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]

    def __init__(self, process: subprocess.Popen[bytes], memory_bytes: int) -> None:
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        self._kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self._kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        limits = self._EXTENDED_LIMITS()
        limits.BasicLimitInformation.LimitFlags = (
            self.JOB_OBJECT_LIMIT_PROCESS_MEMORY | self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        limits.ProcessMemoryLimit = memory_bytes
        if not self._kernel32.SetInformationJobObject(
            self._handle,
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            error = ctypes.get_last_error()
            self.close()
            raise OSError(error, "SetInformationJobObject failed")
        process_handle = ctypes.c_void_p(int(process._handle))  # type: ignore[attr-defined]
        if not self._kernel32.AssignProcessToJobObject(self._handle, process_handle):
            error = ctypes.get_last_error()
            self.close()
            raise OSError(error, "AssignProcessToJobObject failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


class IsolatedFileParser:
    def __init__(self, limits: FileParseLimits) -> None:
        self.limits = limits
        self.worker_path = Path(__file__).with_name("file_parse_worker.py")

    def parse(self, *, document_format: str, data: bytes) -> dict[str, object]:
        header = json.dumps(
            {
                "document_format": document_format,
                "limits": self.limits.model_dump(mode="json"),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        payload = struct.pack(">I", len(header)) + header + data
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        preexec_fn = None
        if os.name != "nt":
            memory_bytes = self.limits.worker_memory_bytes

            def apply_unix_limits() -> None:
                import resource

                resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))

            preexec_fn = apply_unix_limits
        process = subprocess.Popen(
            # -E ignores PYTHON* environment injection while -P keeps the
            # worker/script directory off sys.path.  Unlike -I, this still
            # permits dependencies installed in the current user's site-packages.
            [sys.executable, "-E", "-P", str(self.worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.worker_path.parent),
            creationflags=creationflags,
            preexec_fn=preexec_fn,
        )
        job_guard: _WindowsJobGuard | None = None
        try:
            if os.name == "nt":
                try:
                    job_guard = _WindowsJobGuard(process, self.limits.worker_memory_bytes)
                except OSError as exc:
                    process.kill()
                    process.communicate()
                    raise FileIngestionError(
                        "file_parser_isolation_unavailable",
                        "当前系统无法建立文件解析内存隔离，已关闭文件导入。",
                        503,
                    ) from exc
            try:
                stdout, _stderr = process.communicate(
                    payload,
                    timeout=self.limits.worker_timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.communicate()
                raise FileIngestionError(
                    "file_parse_timeout",
                    "文件解析超过时间上限，任务已终止。",
                    422,
                ) from exc
        finally:
            if job_guard:
                job_guard.close()
        if len(stdout) > self.limits.max_worker_output_bytes:
            raise FileIngestionError(
                "file_parser_output_limit_exceeded",
                "文件解析器输出超过上限。",
            )
        if process.returncode != 0:
            raise FileIngestionError(
                "file_parser_crashed",
                "隔离解析进程异常退出，未产生可用内容。",
            )
        try:
            result = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FileIngestionError(
                "file_parser_contract_invalid",
                "隔离解析器没有返回有效结构。",
                500,
            ) from exc
        if not isinstance(result, dict):
            raise FileIngestionError("file_parser_contract_invalid", "隔离解析器返回类型无效。", 500)
        return result


_ALLOWED_FORMATS: dict[str, Literal["txt", "markdown", "pdf", "docx"]] = {
    ".txt": "txt",
    ".md": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
}
_UNSUPPORTED_OFFICE_EXTENSIONS = {".doc", ".docm", ".dotm", ".rtf"}
_SAFE_FILE_NAME = re.compile(r"^[^\x00-\x1f\\/:*?\"<>|]{1,180}$")


class SafeFileIngestionService:
    def __init__(
        self,
        *,
        limits: FileParseLimits | None = None,
        repository: InMemoryFileImportRepository | None = None,
        parser: IsolatedFileParser | None = None,
        security_event_sink=None,  # type: ignore[no-untyped-def]
    ) -> None:
        self.limits = limits or FileParseLimits()
        self.repository = repository or InMemoryFileImportRepository()
        self.parser = parser or IsolatedFileParser(self.limits)
        self.security_event_sink = security_event_sink

    def parse(self, *, session_id: str, original_file_name: str, data: bytes) -> FileImportPreview:
        self._validate_file_name(original_file_name)
        if not data:
            raise FileIngestionError("file_empty", "上传文件为空。")
        if len(data) > self.limits.max_file_bytes:
            self._reject(
                session_id=session_id,
                data=data[: self.limits.max_file_bytes],
                code="file_size_limit_exceeded",
                message="文件超过大小上限。",
                security=True,
                status_code=413,
            )
        extension = Path(original_file_name).suffix.casefold()
        if extension in _UNSUPPORTED_OFFICE_EXTENSIONS:
            raise FileIngestionError("file_format_unsupported", "不支持旧版 DOC、宏文档或 RTF，请改用 DOCX、PDF 或粘贴文本。")
        document_format = _ALLOWED_FORMATS.get(extension)
        if document_format is None:
            raise FileIngestionError("file_format_unsupported", "当前只支持 TXT、Markdown、文字层 PDF 和 DOCX。")
        self._validate_magic(document_format, data, session_id)
        try:
            result = self.parser.parse(document_format=document_format, data=data)
        except FileIngestionError as exc:
            self._record_failure_if_security(
                session_id=session_id,
                data=data,
                code=exc.code,
                security=exc.code in {
                    "file_parse_timeout",
                    "file_parser_output_limit_exceeded",
                    "file_parser_crashed",
                    "file_parser_isolation_unavailable",
                },
            )
            raise
        if not result.get("ok"):
            error = result.get("error")
            if not isinstance(error, dict):
                raise FileIngestionError("file_parser_contract_invalid", "隔离解析器错误结构无效。", 500)
            code = str(error.get("code", "file_parse_failed"))
            message = str(error.get("message", "文件解析失败。"))
            security = bool(error.get("security", False))
            self._record_failure_if_security(
                session_id=session_id,
                data=data,
                code=code,
                security=security,
            )
            raise FileIngestionError(code, message)
        try:
            blocks = [ParsedTextBlock.model_validate(item) for item in result["blocks"]]  # type: ignore[index]
            full_text = str(result["full_text"])
            actual_format = str(result["document_format"])
            if actual_format != document_format:
                raise ValueError("format mismatch")
            preview = FileImportPreview(
                import_id=str(uuid.uuid4()),
                session_id=session_id,
                original_file_name=original_file_name,
                document_format=document_format,
                content_sha256=hashlib.sha256(data).hexdigest(),
                parse_policy_version=self.limits.policy_version,
                full_text=full_text,
                blocks=blocks,
                warnings=[str(item) for item in result.get("warnings", [])],
                character_count=len(full_text),
                page_count=result.get("page_count"),
                parsed_at=datetime.now(timezone.utc),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FileIngestionError(
                "file_parser_contract_invalid",
                "隔离解析结果没有通过服务端结构校验。",
                500,
            ) from exc
        return self.repository.save(preview)

    def confirm(
        self,
        *,
        session_id: str,
        import_id: str,
        content_sha256: str,
    ) -> FileImportPreview:
        return self.repository.confirm(
            session_id=session_id,
            import_id=import_id,
            content_sha256=content_sha256,
        )

    def delete_session(self, session_id: str) -> int:
        return self.repository.delete_session(session_id)

    @staticmethod
    def _validate_file_name(file_name: str) -> None:
        if not _SAFE_FILE_NAME.fullmatch(file_name) or file_name in {".", ".."}:
            raise FileIngestionError(
                "file_name_invalid",
                "文件名包含路径、控制字符或不安全字符。",
            )

    def _validate_magic(self, document_format: str, data: bytes, session_id: str) -> None:
        is_pdf = data.startswith(b"%PDF-")
        is_zip = data.startswith(b"PK\x03\x04")
        mismatch = (
            (document_format == "pdf" and not is_pdf)
            or (document_format == "docx" and not is_zip)
            or (document_format in {"txt", "markdown"} and (is_pdf or is_zip))
        )
        if mismatch:
            self._reject(
                session_id=session_id,
                data=data,
                code="file_format_mismatch",
                message="扩展名与文件真实格式不一致。",
                security=True,
            )

    def _reject(
        self,
        *,
        session_id: str,
        data: bytes,
        code: str,
        message: str,
        security: bool,
        status_code: int = 422,
    ) -> None:
        self._record_failure_if_security(
            session_id=session_id,
            data=data,
            code=code,
            security=security,
        )
        raise FileIngestionError(code, message, status_code)

    def _record_failure_if_security(
        self,
        *,
        session_id: str,
        data: bytes,
        code: str,
        security: bool,
    ) -> None:
        if not security or self.security_event_sink is None:
            return
        digest = hashlib.sha256(data).hexdigest()
        event = SecurityEvent(
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            created_at=datetime.now(timezone.utc),
            stage=BusinessStage.MATERIALS,
            tool="safe_file_ingestion",
            risk_level=SecurityRiskLevel.LEVEL_3,
            category="unsafe_file_input",
            summary_code=code,
            source_refs=[
                SecurityEventSourceRef(
                    material_id="uploaded_file",
                    start=0,
                    end=1,
                    locator=f"上传对象 {digest[:12]}",
                    content_sha256=digest,
                )
            ],
            impact_scope=[f"upload:{digest[:12]}"],
            quarantined_object_refs=[f"upload:{digest[:12]}"],
            blocked=True,
            user_notified=True,
            resolution=SecurityEventResolution.BLOCKED,
        )
        try:
            self.security_event_sink(event)
        except Exception as exc:
            raise FileIngestionError(
                "security_audit_failed",
                "不安全文件事件无法写入结构化审计，文件导入已阻断。",
                500,
            ) from exc
