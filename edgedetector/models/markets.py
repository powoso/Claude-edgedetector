"""Market data models."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class Platform(str, enum.Enum):
    POLYMARKET = "polymarket"
    KALSHI = "kalshi"
    METACULUS = "metaculus"
    MANIFOLD = "manifold"


class PricePoint(BaseModel):
    """A single price observation."""

    timestamp: datetime
    yes_price: float = Field(ge=0.0, le=1.0)
    no_price: float = Field(ge=0.0, le=1.0)
    volume_24h: float = 0.0
    liquidity: float = 0.0
    num_traders: int = 0


class Market(BaseModel):
    """Normalized market representation across all platforms."""

    platform: Platform
    platform_id: str
    title: str
    description: str = ""
    category: str = ""
    url: str = ""

    # Current state
    yes_price: float = Field(ge=0.0, le=1.0)
    no_price: float = Field(ge=0.0, le=1.0)
    volume_24h: float = 0.0
    total_volume: float = 0.0
    liquidity: float = 0.0
    num_traders: int = 0

    # Timing
    created_at: Optional[datetime] = None
    close_date: Optional[datetime] = None
    resolved: bool = False
    resolution: Optional[bool] = None  # True=YES, False=NO, None=unresolved

    # Metadata
    tags: list[str] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=datetime.utcnow)

    @property
    def mid_price(self) -> float:
        return (self.yes_price + (1.0 - self.no_price)) / 2.0

    @property
    def spread(self) -> float:
        return abs(self.yes_price - (1.0 - self.no_price))

    @property
    def is_active(self) -> bool:
        if self.resolved:
            return False
        if self.close_date and self.close_date < datetime.utcnow():
            return False
        return True


class MarketSnapshot(BaseModel):
    """Point-in-time snapshot of a market for time-series tracking."""

    platform: Platform
    platform_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    yes_price: float
    no_price: float
    volume_24h: float = 0.0
    liquidity: float = 0.0
    num_traders: int = 0


class CrossPlatformMatch(BaseModel):
    """A matched pair of markets across platforms representing the same question."""

    match_id: str
    question_summary: str
    markets: list[Market]
    price_divergence: float = 0.0  # max price difference across platforms
    best_yes_price: float = 0.0
    best_no_price: float = 0.0
    best_yes_platform: Optional[Platform] = None
    best_no_platform: Optional[Platform] = None
    arbitrage_opportunity: float = 0.0  # positive = free money
    last_updated: datetime = Field(default_factory=datetime.utcnow)

    def compute_arbitrage(self) -> None:
        """Compute cross-platform arbitrage metrics."""
        if len(self.markets) < 2:
            return

        best_yes = min(self.markets, key=lambda m: m.yes_price)
        best_no = min(self.markets, key=lambda m: m.no_price)

        self.best_yes_price = best_yes.yes_price
        self.best_no_price = best_no.no_price
        self.best_yes_platform = best_yes.platform
        self.best_no_platform = best_no.platform

        prices = [m.yes_price for m in self.markets]
        self.price_divergence = max(prices) - min(prices)

        # Arbitrage: if you can buy YES cheap on one platform and NO cheap on another
        # and the total cost < 1.0, that's a guaranteed profit
        self.arbitrage_opportunity = 1.0 - (self.best_yes_price + self.best_no_price)
