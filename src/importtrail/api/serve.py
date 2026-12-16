"""Run the development backend on the loopback interface only."""

import uvicorn


def main() -> None:
    """Start the local FastAPI server at 127.0.0.1:8000."""
    uvicorn.run("importtrail.api.app:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
