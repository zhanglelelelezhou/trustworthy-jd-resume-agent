from __future__ import annotations

import uvicorn

from .security import LocalSecuritySettings


def main() -> None:
    settings = LocalSecuritySettings()
    uvicorn.run(
        "agent_service.api:app",
        host=settings.bind_host,
        port=settings.bind_port,
        reload=False,
        access_log=False,
        server_header=False,
    )


if __name__ == "__main__":
    main()
