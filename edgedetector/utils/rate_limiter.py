"""Async rate limiter for API calls."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict


class RateLimiter:
    """Token-bucket rate limiter per platform."""

    def __init__(self) -> None:
        self._limits: dict[str, float] = {}
        self._last_call: dict[str, float] = defaultdict(float)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def configure(self, platform: str, calls_per_second: float) -> None:
        self._limits[platform] = 1.0 / calls_per_second if calls_per_second > 0 else 0

    async def acquire(self, platform: str) -> None:
        min_interval = self._limits.get(platform, 0.2)
        async with self._locks[platform]:
            now = time.monotonic()
            elapsed = now - self._last_call[platform]
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
            self._last_call[platform] = time.monotonic()


# Global rate limiter instance
rate_limiter = RateLimiter()
