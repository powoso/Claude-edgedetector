"""Kalshi API monitor.

Kalshi uses a REST API with HMAC authentication for trading endpoints.
Public market data is available without authentication.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from datetime import datetime
from typing import Optional

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.models.markets import Market, Platform

logger = logging.getLogger(__name__)


class KalshiMonitor(BaseMonitor):
    platform = Platform.KALSHI

    def __init__(self, config: dict) -> None:
        self.base_url = config.get("base_url", "https://api.elections.kalshi.com/trade-api/v2")
        self.api_key = config.get("api_key", "")
        self.api_secret = config.get("api_secret", "")
        super().__init__(config)

    def _build_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        # Kalshi HMAC signing for authenticated endpoints
        if self.api_key and self.api_secret:
            timestamp = str(int(time.time() * 1000))
            headers["KALSHI-ACCESS-KEY"] = self.api_key
            headers["KALSHI-ACCESS-TIMESTAMP"] = timestamp
        return headers

    def _sign_request(self, timestamp: str, method: str, path: str) -> str:
        """Generate HMAC signature for Kalshi API."""
        message = f"{timestamp}{method.upper()}{path}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            message.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return signature

    async def fetch_active_markets(self, limit: int = 100, cursor: str = "") -> list[Market]:
        """Fetch active markets from Kalshi."""
        params = {
            "limit": min(limit, 200),
            "status": "open",
        }
        if cursor:
            params["cursor"] = cursor

        data = await self._request("GET", "/markets", params=params)

        markets = []
        for item in data.get("markets", []):
            market = self._parse_market(item)
            if market:
                markets.append(market)

        return markets

    async def fetch_market_detail(self, market_id: str) -> Market:
        """Fetch a single market by ticker."""
        data = await self._request("GET", f"/markets/{market_id}")
        market_data = data.get("market", data)
        market = self._parse_market(market_data)
        if not market:
            raise ValueError(f"Could not parse Kalshi market {market_id}")
        return market

    async def fetch_orderbook(self, ticker: str) -> dict:
        """Fetch order book for a market."""
        return await self._request("GET", f"/markets/{ticker}/orderbook")

    async def fetch_event(self, event_ticker: str) -> dict:
        """Fetch event details (a group of related markets)."""
        return await self._request("GET", f"/events/{event_ticker}")

    def _parse_market(self, data: dict) -> Optional[Market]:
        """Parse Kalshi market response."""
        try:
            yes_price = float(data.get("yes_ask", data.get("last_price", 50))) / 100.0
            no_price = 1.0 - yes_price

            # Handle Kalshi's yes_bid/yes_ask
            if "yes_ask" in data and "yes_bid" in data:
                ask = float(data["yes_ask"]) / 100.0
                bid = float(data["yes_bid"]) / 100.0
                yes_price = (ask + bid) / 2.0
                no_price = 1.0 - yes_price

            close_date = None
            if data.get("close_time") or data.get("expiration_time"):
                raw = data.get("close_time") or data.get("expiration_time")
                try:
                    close_date = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass

            volume_24h = float(data.get("volume_24h", data.get("volume", 0)) or 0)
            total_volume = float(data.get("volume", 0) or 0)
            liquidity = float(data.get("open_interest", 0) or 0)

            result = data.get("result", "")
            resolved = result in ("yes", "no")
            resolution = None
            if result == "yes":
                resolution = True
            elif result == "no":
                resolution = False

            ticker = data.get("ticker", "")
            return Market(
                platform=Platform.KALSHI,
                platform_id=ticker,
                title=data.get("title", data.get("subtitle", "")),
                description=data.get("rules_primary", ""),
                category=data.get("category", data.get("event_ticker", "")),
                url=f"https://kalshi.com/markets/{ticker}",
                yes_price=max(0.01, min(0.99, yes_price)),
                no_price=max(0.01, min(0.99, no_price)),
                volume_24h=volume_24h,
                total_volume=total_volume,
                liquidity=liquidity,
                num_traders=int(data.get("number_of_traders", 0) or 0),
                close_date=close_date,
                resolved=resolved,
                resolution=resolution,
                tags=[data.get("category", "")],
            )
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"Failed to parse Kalshi market: {e}")
            return None
