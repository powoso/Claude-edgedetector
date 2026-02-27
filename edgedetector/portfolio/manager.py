"""Portfolio & Risk Management.

Kelly criterion with shrinkage, correlation-adjusted position sizing,
drawdown limits, diversification scoring, and capital allocation optimization.
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from typing import Optional

import numpy as np

from edgedetector.models.portfolio import (
    Order,
    OrderStatus,
    Position,
    PositionSide,
    RiskMetrics,
)
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


class PortfolioManager:
    """Manages positions, sizing, and risk across all platforms."""

    def __init__(self) -> None:
        config = get_section("portfolio")
        self.kelly_fraction = config.get("kelly_fraction", 0.5)
        self.correlated_kelly = config.get("correlated_kelly_fraction", 0.25)
        self.max_position_pct = config.get("max_position_pct", 0.10)
        self.max_drawdown_pct = config.get("max_drawdown_pct", 0.20)
        self.total_bankroll = float(config.get("total_bankroll", 10000.0))
        self.min_edge = config.get("min_edge_threshold", 0.02)

        self.positions: dict[str, Position] = {}
        self.closed_positions: list[Position] = []
        self.orders: list[Order] = []

        # Track peak value for drawdown calculation
        self._peak_value = self.total_bankroll

        # Correlation groups: maps group_name -> set of position_ids
        self._correlation_groups: dict[str, set[str]] = defaultdict(set)

    def kelly_size(
        self,
        edge: float,
        odds: float = 1.0,
        is_correlated: bool = False,
    ) -> float:
        """Compute Kelly criterion bet size with shrinkage.

        Args:
            edge: estimated probability advantage (e.g., 0.05 for 5% edge)
            odds: net odds (for binary markets at price p, odds = (1-p)/p for YES)
            is_correlated: if True, use quarter-Kelly for correlated positions

        Returns:
            Fraction of bankroll to bet.
        """
        if edge <= 0 or odds <= 0:
            return 0.0

        # Full Kelly: f* = (p*b - q) / b where p = win prob, q = 1-p, b = odds
        # For edge-based: f* = edge / odds (simplified for binary)
        win_prob = 0.5 + edge / 2.0  # rough conversion
        lose_prob = 1.0 - win_prob
        full_kelly = (win_prob * odds - lose_prob) / odds

        if full_kelly <= 0:
            return 0.0

        # Apply shrinkage
        fraction = self.correlated_kelly if is_correlated else self.kelly_fraction
        sized = full_kelly * fraction

        # Cap at max position
        sized = min(sized, self.max_position_pct)

        return max(0.0, sized)

    def compute_position_size(
        self,
        edge: float,
        market_price: float,
        liquidity: float,
        volume_24h: float,
        domain: str,
        correlation_group: str = "",
    ) -> dict:
        """Full position sizing computation including all constraints.

        Returns dict with kelly_size, dollar_size, constrained_size, and reasoning.
        """
        if abs(edge) < self.min_edge:
            return {
                "kelly_fraction": 0.0,
                "dollar_size": 0.0,
                "constrained_size": 0.0,
                "reason": f"Edge {edge:.4f} below minimum threshold {self.min_edge}",
            }

        # Check drawdown limit
        if self._check_drawdown_breached():
            return {
                "kelly_fraction": 0.0,
                "dollar_size": 0.0,
                "constrained_size": 0.0,
                "reason": "Drawdown limit breached - position reduction mode",
            }

        # Determine if correlated
        is_correlated = bool(
            correlation_group and self._group_has_exposure(correlation_group)
        )

        # Compute odds from market price
        if edge > 0:  # we think YES is underpriced
            odds = (1.0 - market_price) / market_price if market_price > 0 else 1.0
        else:  # we think NO is underpriced
            odds = market_price / (1.0 - market_price) if market_price < 1 else 1.0

        kelly_frac = self.kelly_size(abs(edge), odds, is_correlated)
        dollar_size = kelly_frac * self.total_bankroll

        # Liquidity constraint: don't take more than 10% of available liquidity
        if liquidity > 0:
            liquidity_cap = liquidity * 0.10
            dollar_size = min(dollar_size, liquidity_cap)

        # Volume constraint: don't exceed 5% of 24h volume
        if volume_24h > 0:
            volume_cap = volume_24h * 0.05
            dollar_size = min(dollar_size, volume_cap)

        # Domain concentration limit
        domain_exposure = self._get_domain_exposure(domain)
        domain_cap = self.total_bankroll * 0.30  # max 30% in any one domain
        if domain_exposure + dollar_size > domain_cap:
            dollar_size = max(0, domain_cap - domain_exposure)

        return {
            "kelly_fraction": kelly_frac,
            "dollar_size": dollar_size,
            "constrained_size": dollar_size,
            "is_correlated": is_correlated,
            "correlation_group": correlation_group,
            "reason": "ok",
        }

    def open_position(
        self,
        platform: str,
        platform_market_id: str,
        market_title: str,
        domain: str,
        side: PositionSide,
        entry_price: float,
        quantity: float,
        correlation_group: str = "",
    ) -> Position:
        """Open a new position."""
        position_id = str(uuid.uuid4())
        cost = quantity * (entry_price if side == PositionSide.YES else (1.0 - entry_price))

        pos = Position(
            position_id=position_id,
            platform=platform,
            platform_market_id=platform_market_id,
            market_title=market_title,
            domain=domain,
            side=side,
            entry_price=entry_price,
            current_price=entry_price,
            quantity=quantity,
            cost_basis=cost,
            correlation_group=correlation_group,
        )

        self.positions[position_id] = pos
        if correlation_group:
            self._correlation_groups[correlation_group].add(position_id)

        logger.info(
            f"Opened position {position_id}: {side.value} {quantity:.2f}@{entry_price:.4f} "
            f"on {platform} ({market_title[:50]})"
        )
        return pos

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        fees: float = 0.0,
    ) -> Position:
        """Close an existing position."""
        pos = self.positions.pop(position_id, None)
        if not pos:
            raise ValueError(f"Position {position_id} not found")

        from datetime import datetime

        pos.current_price = exit_price
        if pos.side == PositionSide.YES:
            exit_value = pos.quantity * exit_price
        else:
            exit_value = pos.quantity * (1.0 - exit_price)

        pos.realized_pnl = exit_value - pos.cost_basis - fees
        pos.fees_paid += fees
        pos.closed_at = datetime.utcnow()
        pos.current_value = exit_value

        self.closed_positions.append(pos)

        # Update bankroll
        self.total_bankroll += pos.realized_pnl

        # Remove from correlation group
        if pos.correlation_group:
            self._correlation_groups[pos.correlation_group].discard(position_id)

        logger.info(
            f"Closed position {position_id}: PnL={pos.realized_pnl:+.2f} "
            f"(entry={pos.entry_price:.4f}, exit={exit_price:.4f})"
        )
        return pos

    def update_marks(self, price_updates: dict[str, float]) -> None:
        """Update current market prices for all positions.

        Args:
            price_updates: {platform_market_id: current_yes_price}
        """
        for pos in self.positions.values():
            if pos.platform_market_id in price_updates:
                pos.update_mark(price_updates[pos.platform_market_id])

    def get_risk_metrics(self) -> RiskMetrics:
        """Compute current portfolio risk metrics."""
        deployed = sum(p.cost_basis for p in self.positions.values())
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        realized = sum(p.realized_pnl for p in self.closed_positions)
        fees = (
            sum(p.fees_paid for p in self.positions.values())
            + sum(p.fees_paid for p in self.closed_positions)
        )

        # Domain exposure
        domain_exp: dict[str, float] = defaultdict(float)
        platform_exp: dict[str, float] = defaultdict(float)
        yes_exposure = 0.0
        no_exposure = 0.0

        for pos in self.positions.values():
            domain_exp[pos.domain] += pos.cost_basis
            platform_exp[pos.platform] += pos.cost_basis
            if pos.side == PositionSide.YES:
                yes_exposure += pos.cost_basis
            else:
                no_exposure += pos.cost_basis

        # Diversification score (entropy-based)
        div_score = self._compute_diversification(domain_exp)

        # Drawdown
        current_value = self.total_bankroll + unrealized
        self._peak_value = max(self._peak_value, current_value)
        drawdown = (self._peak_value - current_value) / self._peak_value if self._peak_value > 0 else 0.0

        # Correlation group exposure
        corr_exp: dict[str, float] = {}
        for group, pos_ids in self._correlation_groups.items():
            group_cost = sum(
                self.positions[pid].cost_basis
                for pid in pos_ids
                if pid in self.positions
            )
            corr_exp[group] = group_cost

        max_single = 0.0
        if self.positions and self.total_bankroll > 0:
            max_single = max(
                p.cost_basis / self.total_bankroll for p in self.positions.values()
            )

        max_corr = 0.0
        if corr_exp and self.total_bankroll > 0:
            max_corr = max(corr_exp.values()) / self.total_bankroll

        return RiskMetrics(
            total_bankroll=self.total_bankroll,
            deployed_capital=deployed,
            available_capital=self.total_bankroll - deployed,
            total_positions=len(self.positions),
            total_unrealized_pnl=unrealized,
            total_realized_pnl=realized,
            total_fees=fees,
            net_pnl=realized + unrealized - fees,
            domain_exposure=dict(domain_exp),
            platform_exposure=dict(platform_exp),
            directional_exposure=yes_exposure - no_exposure,
            max_single_position_pct=max_single,
            diversification_score=div_score,
            current_drawdown_pct=drawdown,
            peak_value=self._peak_value,
            max_drawdown_pct=max(drawdown, 0),
            drawdown_limit_breached=drawdown > self.max_drawdown_pct,
            correlation_group_exposure=corr_exp,
            max_correlated_exposure_pct=max_corr,
        )

    def allocate_capital(
        self,
        opportunities: list[dict],
    ) -> list[dict]:
        """Optimally allocate bankroll across +EV opportunities.

        Input dicts should have: edge, market_price, liquidity, volume_24h,
        domain, correlation_group, platform, platform_market_id, market_title

        Returns the same dicts with added allocation fields.
        """
        # Filter to positive edge only
        pos_ev = [o for o in opportunities if abs(o.get("edge", 0)) >= self.min_edge]

        if not pos_ev:
            return []

        # Sort by edge magnitude
        pos_ev.sort(key=lambda o: abs(o["edge"]), reverse=True)

        available = self.total_bankroll - sum(p.cost_basis for p in self.positions.values())
        allocated = []

        for opp in pos_ev:
            if available <= 0:
                break

            sizing = self.compute_position_size(
                edge=opp["edge"],
                market_price=opp["market_price"],
                liquidity=opp.get("liquidity", 0),
                volume_24h=opp.get("volume_24h", 0),
                domain=opp.get("domain", "unknown"),
                correlation_group=opp.get("correlation_group", ""),
            )

            dollar_size = min(sizing["constrained_size"], available)
            if dollar_size <= 0:
                continue

            opp_with_alloc = {
                **opp,
                "allocated_dollars": dollar_size,
                "kelly_fraction": sizing["kelly_fraction"],
                "sizing_reason": sizing["reason"],
            }
            allocated.append(opp_with_alloc)
            available -= dollar_size

        return allocated

    def _check_drawdown_breached(self) -> bool:
        """Check if drawdown limit is breached."""
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        current_value = self.total_bankroll + unrealized
        self._peak_value = max(self._peak_value, current_value)
        if self._peak_value <= 0:
            return False
        drawdown = (self._peak_value - current_value) / self._peak_value
        return drawdown > self.max_drawdown_pct

    def _group_has_exposure(self, group: str) -> bool:
        """Check if we already have exposure to a correlation group."""
        pos_ids = self._correlation_groups.get(group, set())
        return any(pid in self.positions for pid in pos_ids)

    def _get_domain_exposure(self, domain: str) -> float:
        """Get total capital deployed in a domain."""
        return sum(
            p.cost_basis for p in self.positions.values() if p.domain == domain
        )

    def _compute_diversification(self, domain_exposure: dict[str, float]) -> float:
        """Compute diversification score using normalized entropy."""
        if not domain_exposure:
            return 0.0
        total = sum(domain_exposure.values())
        if total <= 0:
            return 0.0
        weights = np.array([v / total for v in domain_exposure.values()])
        weights = weights[weights > 0]
        if len(weights) <= 1:
            return 0.0
        entropy = -np.sum(weights * np.log(weights))
        max_entropy = np.log(len(weights))
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0
