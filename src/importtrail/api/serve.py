"""Run the ImportTrail FastAPI server with safe, env-configurable defaults."""

import os

import uvicorn


def _int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def main(*, port: int | None = None) -> None:
    """Start the FastAPI server; defaults to loopback 127.0.0.1:8000."""
    host = os.environ.get("IMPORTTRAIL_HOST", "127.0.0.1").strip() or "127.0.0.1"
    if port is None:
        resolved_port = _int_env("IMPORTTRAIL_PORT", 8000, minimum=1, maximum=65535)
    elif 1 <= port <= 65535:
        resolved_port = port
    else:
        raise ValueError("port must be between 1 and 65535")
    workers = _int_env("IMPORTTRAIL_WORKERS", 1, minimum=1, maximum=16)
    if workers > 1:
        raise ValueError(
            "IMPORTTRAIL_WORKERS > 1 is unsupported because rate limiting and "
            "snapshot active-reader locks are in-memory per process; use 1 worker"
        )
    uvicorn.run("importtrail.api.app:app", host=host, port=resolved_port)


if __name__ == "__main__":
    main()
