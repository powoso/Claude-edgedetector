"""Metaculus API monitor.

Metaculus provides community prediction data which serves as a calibrated
reference signal. Unlike betting markets, Metaculus predictions reflect
forecaster consensus without market maker effects.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.models.markets import Market, Platform

logger = logging.getLogger(__name__)


class MetaculusMonitor(BaseMonitor):
    platform = Platform.METACULUS

    def __init__(self, config: dict) -> None:
        self.base_url = config.get("base_url", "https://www.metaculus.com/api2")
        super().__init__(config)

    async def fetch_active_markets(self, limit: int = 100, cursor: str = "") -> list[Market]:
        """Fetch active binary questions from Metaculus."""
        params = {
            "limit": min(limit, 100),
            "status": "open",
            "type": "forecast",
            "forecast_type": "binary",
            "order_by": "-activity",
        }
        if cursor:
            params["offset"] = cursor

        data = await self._request("GET", "/questions/", params=params)

        markets = []
        for item in data.get("results", []):
            market = self._parse_question(item)
            if market:
                markets.append(market)

        return markets

    async def fetch_market_detail(self, market_id: str) -> Market:
        """Fetch a single question."""
        data = await self._request("GET", f"/questions/{market_id}/")
        market = self._parse_question(data)
        if not market:
            raise ValueError(f"Could not parse Metaculus question {market_id}")
        return market

    def _parse_question(self, data: dict) -> Optional[Market]:
        """Parse Metaculus question into our Market model."""
        try:
            # Metaculus community prediction
            community_prediction = None
            forecasts = data.get("question", {})
            if isinstance(forecasts, dict):
                agg = forecasts.get("aggregations", {})
                recency = agg.get("recency_weighted", {})
                if recency and recency.get("latest"):
                    centers = recency["latest"].get("centers", [])
                    if centers:
                        community_prediction = centers[0]

            if community_prediction is None:
                # Fallback: try older API format
                community_prediction = data.get("community_prediction", {})
                if isinstance(community_prediction, dict):
                    community_prediction = community_prediction.get("full", {}).get("q2")
                if community_prediction is None:
                    return None

            yes_price = float(community_prediction)
            if yes_price < 0.0 or yes_price > 1.0:
                return None

            close_date = None
            resolve_time = data.get("scheduled_resolve_time") or data.get("resolve_time")
            if resolve_time:
                try:
                    close_date = datetime.fromisoformat(resolve_time.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass

            created_at = None
            if data.get("created_time"):
                try:
                    created_at = datetime.fromisoformat(
                        data["created_time"].replace("Z", "+00:00")
                    )
                except (ValueError, TypeError):
                    pass

            forecaster_count = int(data.get("number_of_forecasters", 0) or 0)
            question_id = str(data.get("id", ""))

            resolution = data.get("resolution")
            resolved = resolution is not None and resolution != -1

            return Market(
                platform=Platform.METACULUS,
                platform_id=question_id,
                title=data.get("title", ""),
                description=data.get("description", "")[:500],
                category=data.get("group", {}).get("name", "") if isinstance(data.get("group"), dict) else "",
                url=f"https://www.metaculus.com/questions/{question_id}/",
                yes_price=max(0.01, min(0.99, yes_price)),
                no_price=max(0.01, min(0.99, 1.0 - yes_price)),
                volume_24h=0.0,  # Metaculus has no volume
                total_volume=0.0,
                liquidity=0.0,
                num_traders=forecaster_count,
                created_at=created_at,
                close_date=close_date,
                resolved=resolved,
                resolution=resolution == 1.0 if resolved else None,
                tags=data.get("tags", []) or [],
            )
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Failed to parse Metaculus question: {e}")
            return None
