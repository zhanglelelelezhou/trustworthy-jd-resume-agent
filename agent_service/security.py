from __future__ import annotations

import hmac
import ipaddress
import secrets
from dataclasses import dataclass, field

from fastapi import Request

from .errors import AgentServiceError


SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


@dataclass(frozen=True)
class LocalSecuritySettings:
    bind_host: str = "127.0.0.1"
    bind_port: int = 8000
    allowed_origins: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "http://127.0.0.1:5173",
                "http://localhost:5173",
            }
        )
    )
    allowed_hosts: frozenset[str] = field(
        default_factory=lambda: frozenset({"127.0.0.1", "localhost", "[::1]"})
    )
    allowed_ports: frozenset[int] = field(default_factory=lambda: frozenset({8000}))

    def __post_init__(self) -> None:
        if not ipaddress.ip_address(self.bind_host).is_loopback:
            raise ValueError("本地 Agent 服务只能绑定回环地址。")
        if self.bind_port not in self.allowed_ports:
            raise ValueError("监听端口必须包含在允许的 Host 端口中。")


class LaunchSessionSecurity:
    def __init__(self) -> None:
        self.session_token = secrets.token_urlsafe(32)
        self.csrf_token = secrets.token_urlsafe(32)

    def verify_request(self, request: Request) -> None:
        supplied_session = request.headers.get("x-agent-session", "")
        supplied_csrf = request.headers.get("x-csrf-token", "")
        if not hmac.compare_digest(supplied_session, self.session_token):
            raise AgentServiceError("unauthorized", "本地 Agent 启动会话无效。", 401)
        if request.method not in SAFE_METHODS and not hmac.compare_digest(supplied_csrf, self.csrf_token):
            raise AgentServiceError("csrf_rejected", "本地 Agent CSRF 校验失败。", 403)


def normalized_authority(request: Request) -> tuple[str, int]:
    raw = request.headers.get("host", "").strip().casefold()
    if not raw or any(token in raw for token in ("/", "\\", "@", ",", " ")):
        raise ValueError("Host 格式无效。")
    if raw.startswith("["):
        if "]" not in raw:
            raise ValueError("Host 格式无效。")
        closing = raw.index("]")
        host = raw[: closing + 1]
        remainder = raw[closing + 1 :]
        if not remainder.startswith(":"):
            raise ValueError("Host 必须包含允许的本地端口。")
        port_text = remainder[1:]
    else:
        if raw.count(":") != 1:
            raise ValueError("Host 必须包含允许的本地端口。")
        host, port_text = raw.rsplit(":", 1)
    if not port_text.isdigit():
        raise ValueError("Host 端口无效。")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError("Host 端口无效。")
    return host, port


def is_loopback_client(request: Request) -> bool:
    if request.client is None:
        return False
    try:
        address = ipaddress.ip_address(request.client.host.split("%", 1)[0])
    except ValueError:
        return False
    return address.is_loopback
