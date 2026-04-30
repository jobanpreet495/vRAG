"""
main.py — Application entry point.

Run:
    python main.py
    # or
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload
"""
import uvicorn
from api.app import app  # noqa: F401 — re-export for uvicorn string ref
from settings import get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.port,
        reload=False,
        log_level="warning",   # uvicorn's own logs — structlog handles app logs
        access_log=False,
    )