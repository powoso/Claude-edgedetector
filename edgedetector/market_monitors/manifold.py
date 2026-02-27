"""Manifold Markets API monitor.

Manifold uses play money but has well-calibrated predictions due to
large, active forecaster base. Useful as an additional signal source.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.models.markets import Market, Platform

logger = logging.getLogger(__name__)


class ManifoldMonitor(BaseMonitor):
    platform = Platform.MANIFOLD

    def __init__(self, config: dict) -> None:
        self.base_url = config.get("base_url", "https://api.manifold.markets/v0")
        super().__init__(config)

    async def fetch_active_markets(self, limit: int = 100, cursor: str = "") -> list[Market]:
        """Fetch active binary markets from Manifold."""
        params = {
            "limit": min(limit, 1000),
            "sort": "liquidity",
            "filter": "open",
            "contractType": "BINARY",
        }
        if cursor:
            params["before"] = cursor

        data = await self._request("GET", "/search-markets", params=params)

        markets = []
        items = data if isinstance(data, list) else data.get("data", [])
        for item in items:
            market = self._parse_market(item)
            if market:
                markets.append(market)

        return markets

    async def fetch_market_detail(self, market_id: str) -> Market:
        """Fetch a single market by slug or ID."""
        data = await self._request("GET", f"/market/{market_id}")
        market = self._parse_market(data)
        if not market:
            raise ValueError(f"Could not parse Manifold market {market_id}")
        return market

    def _parse_market(self, data: dict) -> Optional[Market]:
        """Parse Manifold market response."""
        try:
            # Only handle binary markets
            if data.get("outcomeType") != "BINARY":
                return None

            yes_price = float(data.get("probability", 0.5))

            close_date = None
            if data.get("closeTime"):
                try:
                    close_date = datetime.fromtimestamp(data["closeTime"] / 1000.0)
                except (ValueError, TypeError, OSError):
                    pass

            created_at = None
            if data.get("createdTime"):
                try:
                    created_at = datetime.fromtimestamp(data["createdTime"] / 1000.0)
                except (ValueError, TypeError, OSError):
                    pass

            total_volume = float(data.get("volume", 0) or 0)
            volume_24h = float(data.get("volume24Hours", 0) or 0)
            liquidity = float(data.get("totalLiquidity", 0) or 0)

            resolved = data.get("isResolved", False)
            resolution = None
            if resolved:
                res = data.get("resolution")
                resolution = res == "YES"

            slug = data.get("slug", "")
            market_id = data.get("id", "")

            return Market(
                platform=Platform.MANIFOLD,
                platform_id=market_id,
                title=data.get("question", ""),
                description=data.get("textDescription", data.get("description", ""))[:500],
                category=data.get("groupSlugs", [""])[0] if data.get("groupSlugs") else "",
                url=f"https://manifold.markets/{data.get('creatorUsername', '')}/{slug}",
                yes_price=max(0.01, min(0.99, yes_price)),
                no_price=max(0.01, min(0.99, 1.0 - yes_price)),
                volume_24h=volume_24h,
                total_volume=total_volume,
                liquidity=liquidity,
                num_traders=int(data.get("uniqueBettorCount", 0) or 0),
                created_at=created_at,
                close_date=close_date,
                resolved=resolved,
                resolution=resolution,
                tags=data.get("groupSlugs", []) or [],
            )
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Failed to parse Manifold market: {e}")
            return None
