"""Polymarket API monitor.

Polymarket uses two APIs:
- Gamma API (gamma-api.polymarket.com): market metadata, events, search
- CLOB API (clob.polymarket.com): order book, prices, trades
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import httpx

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.models.markets import Market, Platform
from edgedetector.utils.rate_limiter import rate_limiter

logger = logging.getLogger(__name__)


class PolymarketMonitor(BaseMonitor):
    platform = Platform.POLYMARKET

    def __init__(self, config: dict) -> None:
        self.base_url = config.get("gamma_url", "https://gamma-api.polymarket.com")
        self.clob_url = config.get("base_url", "https://clob.polymarket.com")
        super().__init__(config)
        self._clob_client: Optional[httpx.AsyncClient] = None

    async def _get_clob_client(self) -> httpx.AsyncClient:
        if self._clob_client is None or self._clob_client.is_closed:
            self._clob_client = httpx.AsyncClient(
                base_url=self.clob_url,
                timeout=30.0,
                headers={"Accept": "application/json"},
            )
        return self._clob_client

    async def fetch_active_markets(self, limit: int = 100, cursor: str = "") -> list[Market]:
        """Fetch active markets from Polymarket Gamma API."""
        params = {
            "limit": min(limit, 100),
            "active": "true",
            "closed": "false",
            "order": "volume24hr",
            "ascending": "false",
        }
        if cursor:
            params["offset"] = cursor

        data = await self._request("GET", "/markets", params=params)

        markets = []
        for item in data if isinstance(data, list) else []:
            market = self._parse_gamma_market(item)
            if market:
                markets.append(market)

        return markets

    async def fetch_market_detail(self, market_id: str) -> Market:
        """Fetch a single market by its condition_id or slug."""
        data = await self._request("GET", f"/markets/{market_id}")
        market = self._parse_gamma_market(data)
        if not market:
            raise ValueError(f"Could not parse market {market_id}")
        return market

    async def fetch_clob_prices(self, token_id: str) -> dict:
        """Fetch order book / price data from CLOB API."""
        await rate_limiter.acquire(self.platform.value)
        client = await self._get_clob_client()
        resp = await client.get("/price", params={"token_id": token_id})
        resp.raise_for_status()
        return resp.json()

    async def fetch_clob_orderbook(self, token_id: str) -> dict:
        """Fetch order book depth for slippage estimation."""
        await rate_limiter.acquire(self.platform.value)
        client = await self._get_clob_client()
        resp = await client.get("/book", params={"token_id": token_id})
        resp.raise_for_status()
        return resp.json()

    def _parse_gamma_market(self, data: dict) -> Optional[Market]:
        """Parse a Gamma API market response into our Market model."""
        try:
            yes_price = float(data.get("outcomePrices", "[0.5,0.5]").strip("[]").split(",")[0])
            no_price = 1.0 - yes_price

            close_date = None
            if data.get("endDate"):
                try:
                    close_date = datetime.fromisoformat(
                        data["endDate"].replace("Z", "+00:00")
                    )
                except (ValueError, TypeError):
                    pass

            created_at = None
            if data.get("createdAt"):
                try:
                    created_at = datetime.fromisoformat(
                        data["createdAt"].replace("Z", "+00:00")
                    )
                except (ValueError, TypeError):
                    pass

            volume_24h = float(data.get("volume24hr", 0) or 0)
            total_volume = float(data.get("volume", 0) or 0)
            liquidity = float(data.get("liquidity", 0) or 0)

            return Market(
                platform=Platform.POLYMARKET,
                platform_id=str(data.get("conditionId", data.get("id", ""))),
                title=data.get("question", data.get("title", "")),
                description=data.get("description", ""),
                category=data.get("groupItemTitle", ""),
                url=f"https://polymarket.com/event/{data.get('slug', '')}",
                yes_price=max(0.0, min(1.0, yes_price)),
                no_price=max(0.0, min(1.0, no_price)),
                volume_24h=volume_24h,
                total_volume=total_volume,
                liquidity=liquidity,
                num_traders=int(data.get("numTraders", 0) or 0),
                created_at=created_at,
                close_date=close_date,
                resolved=bool(data.get("resolved", False)),
                resolution=data.get("resolution") == "Yes" if data.get("resolved") else None,
                tags=data.get("tags", []) or [],
            )
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Failed to parse Polymarket market: {e}")
            return None

    async def close(self) -> None:
        await super().close()
        if self._clob_client and not self._clob_client.is_closed:
            await self._clob_client.aclose()
