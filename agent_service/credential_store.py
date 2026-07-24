from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import secrets
import threading
from typing import Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .errors import PersistenceError


_TARGET_PATTERN = re.compile(r"^[A-Za-z0-9._:/-]{1,300}$")
_PROVIDER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_WORKSPACE_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


class CredentialStore(Protocol):
    def get(self, target: str) -> bytes | None: ...

    def put(self, target: str, secret: bytes) -> None: ...

    def delete(self, target: str) -> bool: ...


class InMemoryCredentialStore:
    """Deterministic test double; never used as a production fallback."""

    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}
        self._lock = threading.RLock()

    def get(self, target: str) -> bytes | None:
        with self._lock:
            value = self._items.get(target)
            return bytes(value) if value is not None else None

    def put(self, target: str, secret: bytes) -> None:
        _validate_credential(target, secret)
        with self._lock:
            self._items[target] = bytes(secret)

    def delete(self, target: str) -> bool:
        with self._lock:
            return self._items.pop(target, None) is not None


class UnavailableCredentialStore:
    def get(self, _target: str) -> bytes | None:
        self._raise()

    def put(self, _target: str, _secret: bytes) -> None:
        self._raise()

    def delete(self, _target: str) -> bool:
        self._raise()

    @staticmethod
    def _raise() -> None:
        raise PersistenceError(
            "credential_store_unavailable",
            "当前操作系统没有可用的安全凭据库，已禁用本地保存。",
            503,
        )


def _validate_credential(target: str, secret: bytes) -> None:
    if not _TARGET_PATTERN.fullmatch(target):
        raise PersistenceError("credential_target_invalid", "凭据用途标识无效。", 500)
    if not secret or len(secret) > 2_560:
        raise PersistenceError("credential_secret_invalid", "凭据长度不符合安全存储限制。", 500)


if os.name == "nt":
    from ctypes import wintypes

    class _CREDENTIALW(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]


class WindowsCredentialStore:
    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2
    ERROR_NOT_FOUND = 1168

    def __init__(self) -> None:
        if os.name != "nt":
            raise PersistenceError(
                "credential_store_unavailable",
                "Windows Credential Manager 只可在 Windows 使用。",
                503,
            )
        self._advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
        self._advapi32.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), ctypes.c_uint32]
        self._advapi32.CredWriteW.restype = ctypes.c_int
        self._advapi32.CredReadW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
        ]
        self._advapi32.CredReadW.restype = ctypes.c_int
        self._advapi32.CredDeleteW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self._advapi32.CredDeleteW.restype = ctypes.c_int
        self._advapi32.CredFree.argtypes = [ctypes.c_void_p]
        self._advapi32.CredFree.restype = None
        self._lock = threading.RLock()

    def get(self, target: str) -> bytes | None:
        _validate_credential(target, b"lookup")
        with self._lock:
            pointer = ctypes.POINTER(_CREDENTIALW)()
            if not self._advapi32.CredReadW(
                target,
                self.CRED_TYPE_GENERIC,
                0,
                ctypes.byref(pointer),
            ):
                error = ctypes.get_last_error()
                if error == self.ERROR_NOT_FOUND:
                    return None
                raise PersistenceError(
                    "credential_read_failed",
                    "操作系统凭据库读取失败，项目没有被解密。",
                    503,
                )
            try:
                size = int(pointer.contents.CredentialBlobSize)
                if size < 1 or size > 2_560:
                    raise PersistenceError(
                        "credential_blob_invalid",
                        "操作系统凭据条目结构无效。",
                        500,
                    )
                return ctypes.string_at(pointer.contents.CredentialBlob, size)
            finally:
                if pointer:
                    size = int(pointer.contents.CredentialBlobSize)
                    if pointer.contents.CredentialBlob and 0 < size <= 2_560:
                        ctypes.memset(pointer.contents.CredentialBlob, 0, size)
                    self._advapi32.CredFree(pointer)

    def put(self, target: str, secret: bytes) -> None:
        _validate_credential(target, secret)
        with self._lock:
            blob = (ctypes.c_ubyte * len(secret)).from_buffer_copy(secret)
            credential = _CREDENTIALW()
            credential.Flags = 0
            credential.Type = self.CRED_TYPE_GENERIC
            credential.TargetName = target
            credential.Comment = "JD Resume Agent protected application secret"
            credential.CredentialBlobSize = len(secret)
            credential.CredentialBlob = ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte))
            credential.Persist = self.CRED_PERSIST_LOCAL_MACHINE
            credential.UserName = "JD Resume Agent"
            try:
                if not self._advapi32.CredWriteW(ctypes.byref(credential), 0):
                    raise PersistenceError(
                        "credential_write_failed",
                        "操作系统凭据库写入失败，已禁用本地保存。",
                        503,
                    )
            finally:
                ctypes.memset(blob, 0, len(secret))

    def delete(self, target: str) -> bool:
        _validate_credential(target, b"delete")
        with self._lock:
            if self._advapi32.CredDeleteW(target, self.CRED_TYPE_GENERIC, 0):
                return True
            error = ctypes.get_last_error()
            if error == self.ERROR_NOT_FOUND:
                return False
            raise PersistenceError(
                "credential_delete_failed",
                "操作系统凭据销毁失败，项目删除已停止。",
                503,
            )


def create_platform_credential_store() -> CredentialStore:
    if os.name == "nt":
        return WindowsCredentialStore()
    return UnavailableCredentialStore()


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: object) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid base64 value")
    padding = "=" * (-len(value) % 4)
    return base64.b64decode(value + padding, altchars=b"-_", validate=True)


class CredentialVault:
    NAMESPACE = "JDResumeAgent/v1"
    MASTER_TARGET = f"{NAMESPACE}/master-key"
    MASTER_KEY_BYTES = 32
    WRAPPED_KEY_VERSION = 1

    def __init__(self, store: CredentialStore | None = None) -> None:
        self.store = store or create_platform_credential_store()
        self._lock = threading.RLock()

    def get_or_create_master_key(self) -> bytes:
        with self._lock:
            existing = self.store.get(self.MASTER_TARGET)
            if existing is not None:
                if len(existing) != self.MASTER_KEY_BYTES:
                    raise PersistenceError(
                        "master_key_invalid",
                        "操作系统凭据库中的应用主密钥结构无效。",
                        503,
                    )
                return existing
            generated = secrets.token_bytes(self.MASTER_KEY_BYTES)
            self.store.put(self.MASTER_TARGET, generated)
            verified = self.store.get(self.MASTER_TARGET)
            if verified != generated:
                self.store.delete(self.MASTER_TARGET)
                raise PersistenceError(
                    "master_key_verification_failed",
                    "应用主密钥写入后无法验证，已禁用本地保存。",
                    503,
                )
            return generated

    def get_master_key(self) -> bytes:
        existing = self.store.get(self.MASTER_TARGET)
        if existing is None:
            raise PersistenceError(
                "master_key_missing",
                "操作系统凭据库中的应用主密钥已经丢失，不能恢复已保存项目。",
                409,
            )
        if len(existing) != self.MASTER_KEY_BYTES:
            raise PersistenceError(
                "master_key_invalid",
                "操作系统凭据库中的应用主密钥结构无效。",
                503,
            )
        return existing

    def create_project_key(self, project_id: str) -> bytes:
        normalized_project_id = self._normalize_project_id(project_id)
        target = self._project_target(normalized_project_id)
        with self._lock:
            if self.store.get(target) is not None:
                raise PersistenceError("project_key_exists", "项目密钥引用已存在。", 409)
            master_key = self.get_or_create_master_key()
            data_key = AESGCM.generate_key(bit_length=256)
            nonce = secrets.token_bytes(12)
            aad = self._project_key_aad(normalized_project_id)
            ciphertext = AESGCM(master_key).encrypt(nonce, data_key, aad)
            envelope = json.dumps(
                {
                    "version": self.WRAPPED_KEY_VERSION,
                    "algorithm": "AES-256-GCM",
                    "nonce": _b64encode(nonce),
                    "ciphertext": _b64encode(ciphertext),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            self.store.put(target, envelope)
            try:
                if self.get_project_key(normalized_project_id) != data_key:
                    raise PersistenceError(
                        "project_key_verification_failed",
                        "项目数据密钥写入后无法验证。",
                        503,
                    )
            except Exception:
                self.store.delete(target)
                raise
            return data_key

    def get_project_key(self, project_id: str) -> bytes:
        normalized_project_id = self._normalize_project_id(project_id)
        envelope_bytes = self.store.get(self._project_target(normalized_project_id))
        if envelope_bytes is None:
            raise PersistenceError(
                "project_key_missing",
                "项目数据密钥已经丢失或被删除，不能创建明文恢复副本。",
                409,
            )
        try:
            envelope = json.loads(envelope_bytes.decode("utf-8"))
            if set(envelope) != {"version", "algorithm", "nonce", "ciphertext"}:
                raise ValueError("unexpected envelope fields")
            if envelope["version"] != self.WRAPPED_KEY_VERSION:
                raise PersistenceError(
                    "project_key_version_unsupported",
                    "项目密钥版本不兼容，需要人工恢复。",
                    409,
                )
            if envelope["algorithm"] != "AES-256-GCM":
                raise ValueError("unexpected algorithm")
            nonce = _b64decode(envelope["nonce"])
            ciphertext = _b64decode(envelope["ciphertext"])
            if len(nonce) != 12:
                raise ValueError("invalid nonce")
            master_key = self.get_master_key()
            data_key = AESGCM(master_key).decrypt(
                nonce,
                ciphertext,
                self._project_key_aad(normalized_project_id),
            )
            if len(data_key) != 32:
                raise ValueError("invalid data key")
            return data_key
        except PersistenceError:
            raise
        except (InvalidTag, UnicodeDecodeError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PersistenceError(
                "project_key_authentication_failed",
                "项目数据密钥无法通过完整性认证，需要人工恢复。",
                409,
            ) from exc

    def has_project_key(self, project_id: str) -> bool:
        return self.store.get(self._project_target(self._normalize_project_id(project_id))) is not None

    def delete_project_key(self, project_id: str) -> bool:
        return self.store.delete(self._project_target(self._normalize_project_id(project_id)))

    def put_provider_api_key(self, provider: str, api_key: str) -> None:
        normalized = self._provider(provider)
        encoded = api_key.strip().encode("utf-8")
        if len(encoded) < 8 or len(encoded) > 2_048:
            raise PersistenceError("provider_key_invalid", "模型 API Key 长度无效。", 422)
        self.store.put(f"{self.NAMESPACE}/provider/{normalized}/api-key", encoded)

    def get_provider_api_key(self, provider: str) -> bytes:
        normalized = self._provider(provider)
        value = self.store.get(f"{self.NAMESPACE}/provider/{normalized}/api-key")
        if value is None:
            raise PersistenceError("provider_key_missing", "模型 API Key 尚未配置。", 404)
        return value

    def provider_api_key_configured(self, provider: str) -> bool:
        normalized = self._provider(provider)
        return self.store.get(f"{self.NAMESPACE}/provider/{normalized}/api-key") is not None

    def delete_provider_api_key(self, provider: str) -> bool:
        normalized = self._provider(provider)
        return self.store.delete(f"{self.NAMESPACE}/provider/{normalized}/api-key")

    def put_provider_workspace_id(self, provider: str, workspace_id: str) -> None:
        normalized_provider = self._provider(provider)
        normalized_workspace = workspace_id.strip().casefold()
        if not _WORKSPACE_PATTERN.fullmatch(normalized_workspace):
            raise PersistenceError("provider_workspace_invalid", "Provider Workspace ID 格式无效。", 422)
        self.store.put(
            f"{self.NAMESPACE}/provider/{normalized_provider}/workspace-id",
            normalized_workspace.encode("ascii"),
        )

    def get_provider_workspace_id(self, provider: str) -> str:
        normalized = self._provider(provider)
        value = self.store.get(f"{self.NAMESPACE}/provider/{normalized}/workspace-id")
        if value is None:
            raise PersistenceError("provider_workspace_missing", "Provider Workspace ID 尚未配置。", 404)
        try:
            workspace_id = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise PersistenceError("provider_workspace_invalid", "Provider Workspace ID 格式无效。", 409) from exc
        if not _WORKSPACE_PATTERN.fullmatch(workspace_id):
            raise PersistenceError("provider_workspace_invalid", "Provider Workspace ID 格式无效。", 409)
        return workspace_id

    def provider_workspace_id_configured(self, provider: str) -> bool:
        normalized = self._provider(provider)
        return self.store.get(f"{self.NAMESPACE}/provider/{normalized}/workspace-id") is not None

    def delete_provider_workspace_id(self, provider: str) -> bool:
        normalized = self._provider(provider)
        return self.store.delete(f"{self.NAMESPACE}/provider/{normalized}/workspace-id")

    @classmethod
    def _project_target(cls, project_id: str) -> str:
        normalized = cls._normalize_project_id(project_id)
        return f"{cls.NAMESPACE}/project/{normalized}/wrapped-key"

    @staticmethod
    def _normalize_project_id(project_id: str) -> str:
        try:
            import uuid

            return str(uuid.UUID(project_id))
        except (ValueError, AttributeError, TypeError) as exc:
            raise PersistenceError("project_id_invalid", "项目标识无效。", 422) from exc

    @classmethod
    def _project_key_aad(cls, project_id: str) -> bytes:
        normalized = cls._normalize_project_id(project_id)
        return f"{cls.NAMESPACE}|project-key|{normalized}|v{cls.WRAPPED_KEY_VERSION}".encode("ascii")

    @staticmethod
    def _provider(provider: str) -> str:
        normalized = provider.casefold().strip()
        if not _PROVIDER_PATTERN.fullmatch(normalized):
            raise PersistenceError("provider_id_invalid", "模型提供方标识无效。", 422)
        return normalized
