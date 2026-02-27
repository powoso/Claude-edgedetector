"""Portfolio and risk management models."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PositionSide(str, enum.Enum):
    YES = "yes"
    NO = "no"


class OrderStatus(str, enum.Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class Position(BaseModel):
    """An open position in a prediction market."""

    position_id: str
    platform: str
    platform_market_id: str
    market_title: str
    domain: str
    side: PositionSide
    entry_price: float
    current_price: float
    quantity: float  # number of contracts
    cost_basis: float  # total cost to enter
    current_value: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    fees_paid: float = 0.0

    # Risk
    kelly_fraction_used: float = 0.0
    correlation_group: str = ""  # group of correlated positions

    opened_at: datetime = Field(default_factory=datetime.utcnow)
    closed_at: Optional[datetime] = None

    @property
    def is_open(self) -> bool:
        return self.closed_at is None

    def update_mark(self, current_price: float) -> None:
        """Update position value at current market price."""
        self.current_price = current_price
        if self.side == PositionSide.YES:
            self.current_value = self.quantity * current_price
        else:
            self.current_value = self.quantity * (1.0 - current_price)
        self.unrealized_pnl = self.current_value - self.cost_basis


class Order(BaseModel):
    """An order to be placed on a platform."""

    order_id: str
    platform: str
    platform_market_id: str
    market_title: str
    side: PositionSide
    price: float
    quantity: float
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_quantity: float = 0.0
    fees: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    filled_at: Optional[datetime] = None
    slippage: float = 0.0  # difference between intended and actual fill

    def compute_slippage(self) -> None:
        if self.fill_price is not None:
            self.slippage = abs(self.fill_price - self.price)


class RiskMetrics(BaseModel):
    """Portfolio-level risk metrics."""

    total_bankroll: float
    deployed_capital: float = 0.0
    available_capital: float = 0.0
    total_positions: int = 0
    total_unrealized_pnl: float = 0.0
    total_realized_pnl: float = 0.0
    total_fees: float = 0.0
    net_pnl: float = 0.0

    # Diversification
    domain_exposure: dict[str, float] = Field(default_factory=dict)
    platform_exposure: dict[str, float] = Field(default_factory=dict)
    directional_exposure: float = 0.0  # net YES - NO exposure
    max_single_position_pct: float = 0.0
    diversification_score: float = 0.0  # 0-1, higher = more diversified

    # Risk limits
    current_drawdown_pct: float = 0.0
    peak_value: float = 0.0
    max_drawdown_pct: float = 0.0
    drawdown_limit_breached: bool = False

    # Correlations
    correlation_group_exposure: dict[str, float] = Field(default_factory=dict)
    max_correlated_exposure_pct: float = 0.0
