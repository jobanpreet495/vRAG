"""
utils/redis_client.py — Async Redis wrapper with retry and graceful degradation.
All methods return safe defaults on failure; callers never need try/except.
"""
from __future__ import annotations

import json
from typing import Any, List, Optional

import redis.asyncio as aioredis
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)

_RETRY = dict(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=10),
    stop=stop_after_attempt(3),
    reraise=False,
)


class RedisClient:
    """
    Thin async wrapper around redis.asyncio.Redis.
    - Connection failure → self._client = None, all ops return safe defaults
    - Per-operation retry with exponential backoff
    - Convenience JSON helpers
    """

    def __init__(self) -> None:
        self._client: Optional[aioredis.Redis] = None

    @property
    def available(self) -> bool:
        return self._client is not None

    async def connect(self) -> None:
        settings = get_settings()
        try:
            client = aioredis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                password=settings.redis_password or None,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            await client.ping()
            self._client = client
            log.info("redis.connected", host=settings.redis_host, port=settings.redis_port)
        except Exception as exc:
            log.warning(
                "redis.unavailable",
                reason=str(exc),
                note="App will run without history/caching.",
            )
            self._client = None

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()

    # ── Low-level ops ─────────────────────────────────────────

    async def get(self, key: str) -> Optional[str]:
        if not self._client:
            return None
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    return await self._client.get(key)
        except Exception as exc:
            log.error("redis.get.failed", key=key, error=str(exc))
        return None

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        if not self._client:
            return False
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    await self._client.set(key, value, ex=ex)
                    return True
        except Exception as exc:
            log.error("redis.set.failed", key=key, error=str(exc))
        return False

    async def delete(self, key: str) -> bool:
        if not self._client:
            return False
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    await self._client.delete(key)
                    return True
        except Exception as exc:
            log.error("redis.delete.failed", key=key, error=str(exc))
        return False

    async def rpush(self, key: str, value: str) -> bool:
        if not self._client:
            return False
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    await self._client.rpush(key, value)
                    return True
        except Exception as exc:
            log.error("redis.rpush.failed", key=key, error=str(exc))
        return False

    async def expire(self, key: str, seconds: int) -> bool:
        if not self._client:
            return False
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    await self._client.expire(key, seconds)
                    return True
        except Exception as exc:
            log.error("redis.expire.failed", key=key, error=str(exc))
        return False

    async def lrange(self, key: str, start: int, end: int) -> List[str]:
        if not self._client:
            return []
        try:
            async for attempt in AsyncRetrying(**_RETRY):
                with attempt:
                    result = await self._client.lrange(key, start, end)
                    return result or []
        except Exception as exc:
            log.error("redis.lrange.failed", key=key, error=str(exc))
        return []

    async def flushdb(self) -> bool:
        if not self._client:
            return False
        try:
            await self._client.flushdb()
            return True
        except Exception as exc:
            log.error("redis.flushdb.failed", error=str(exc))
        return False

    async def ping(self) -> bool:
        if not self._client:
            return False
        try:
            await self._client.ping()
            return True
        except Exception:
            return False

    # ── JSON helpers ──────────────────────────────────────────

    async def get_json(self, key: str) -> Optional[Any]:
        raw = await self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            log.warning("redis.json.decode_error", key=key, error=str(exc))
            return None

    async def set_json(self, key: str, value: Any, ex: Optional[int] = None) -> bool:
        try:
            return await self.set(key, json.dumps(value), ex=ex)
        except Exception as exc:
            log.error("redis.json.encode_error", key=key, error=str(exc))
            return False

    async def rpush_json(self, key: str, value: Any) -> bool:
        try:
            return await self.rpush(key, json.dumps(value))
        except Exception as exc:
            log.error("redis.rpush_json.error", key=key, error=str(exc))
            return False

    async def lrange_json(self, key: str, start: int, end: int) -> List[Any]:
        raw_list = await self.lrange(key, start, end)
        result = []
        for item in raw_list:
            try:
                result.append(json.loads(item))
            except json.JSONDecodeError:
                log.warning("redis.lrange_json.bad_entry", key=key)
        return result


# Singleton
_redis_client: Optional[RedisClient] = None


def get_redis() -> RedisClient:
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient()
    return _redis_client