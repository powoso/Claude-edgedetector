"""Base class for market monitors."""

from __future__ import annotations

import abc
import logging
from datetime import datetime
from typing import Optional

import httpx

from edgedetector.models.markets import Market, MarketSnapshot, Platform
from edgedetector.utils.rate_limiter import rate_limiter

logger = logging.getLogger(__name__)


class BaseMonitor(abc.ABC):
    """Abstract base class for all platform monitors."""

    platform: Platform
    base_url: str

    def __init__(self, config: dict) -> None:
        self.config = config
        self.enabled = config.get("enabled", True)
        rate_limit = config.get("rate_limit_per_second", 2)
        rate_limiter.configure(self.platform.value, rate_limit)
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=30.0,
                headers=self._build_headers(),
            )
        return self._client

    def _build_headers(self) -> dict[str, str]:
        """Override in subclasses that need auth headers."""
        return {"Accept": "application/json"}

    async def _request(self, method: str, path: str, **kwargs) -> dict | list:
        """Make a rate-limited HTTP request."""
        await rate_limiter.acquire(self.platform.value)
        client = await self._get_client()
        try:
            resp = await client.request(method, path, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"[{self.platform.value}] HTTP {e.response.status_code} on {path}")
            raise
        except httpx.RequestError as e:
            logger.error(f"[{self.platform.value}] Request error on {path}: {e}")
            raise

    @abc.abstractmethod
    async def fetch_active_markets(self, limit: int = 100, cursor: str = "") -> list[Market]:
        """Fetch currently active markets from the platform."""
        ...

    @abc.abstractmethod
    async def fetch_market_detail(self, market_id: str) -> Market:
        """Fetch detailed info for a single market."""
        ...

    def snapshot(self, market: Market) -> MarketSnapshot:
        """Create a snapshot from current market state."""
        return MarketSnapshot(
            platform=market.platform,
            platform_id=market.platform_id,
            timestamp=datetime.utcnow(),
            yes_price=market.yes_price,
            no_price=market.no_price,
            volume_24h=market.volume_24h,
            liquidity=market.liquidity,
            num_traders=market.num_traders,
        )

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
