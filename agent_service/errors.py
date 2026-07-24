class AgentServiceError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class GateViolation(AgentServiceError):
    def __init__(self, message: str) -> None:
        super().__init__("gate_violation", message, 422)


class StaleStateError(AgentServiceError):
    def __init__(self, message: str = "共享状态版本已经变化，当前写入已被拒绝。") -> None:
        super().__init__("stale_state", message, 409)


class OutboundGatewayError(AgentServiceError):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(code, message, status_code)


class ProviderInvocationError(AgentServiceError):
    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(code, message, 503 if retryable else 502)
        self.retryable = retryable


class FileIngestionError(AgentServiceError):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(code, message, status_code)


class PersistenceError(AgentServiceError):
    def __init__(self, code: str, message: str, status_code: int = 409) -> None:
        super().__init__(code, message, status_code)
