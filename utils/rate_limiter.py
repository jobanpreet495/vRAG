"""
utils/rate_limiter.py — Async sliding-window rate limiter, per patient_id.
Thread-safe via asyncio.Lock.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Dict, List

from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window = window_seconds
        self._timestamps: Dict[str, List[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def is_allowed(self, patient_id: str) -> bool:
        async with self._lock:
            now = time.monotonic()
            cutoff = now - self.window
            ts = [t for t in self._timestamps[patient_id] if t > cutoff]
            self._timestamps[patient_id] = ts
            if len(ts) >= self.max_requests:
                log.warning(
                    "rate_limit.exceeded",
                    patient_id=patient_id,
                    count=len(ts),
                    window=self.window,
                )
                return False
            self._timestamps[patient_id].append(now)
            return True


_limiter: SlidingWindowRateLimiter | None = None


def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _limiter
    if _limiter is None:
        s = get_settings()
        _limiter = SlidingWindowRateLimiter(
            max_requests=s.rate_limit_requests,
            window_seconds=s.rate_limit_window,
        )
    return _limiter