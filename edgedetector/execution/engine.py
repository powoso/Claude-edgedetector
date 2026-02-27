"""Execution Engine.

Order routing, slippage estimation, timing optimization,
and transaction cost tracking.
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Optional

import numpy as np

from edgedetector.models.markets import Market, Platform
from edgedetector.models.portfolio import Order, OrderStatus, PositionSide
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """Handles order routing, slippage estimation, and execution optimization."""

    def __init__(self) -> None:
        config = get_section("execution")
        self.max_slippage = config.get("max_slippage_pct", 0.02)
        self.preferred_platforms = config.get("preferred_platforms", ["polymarket", "kalshi"])
        self.timing_enabled = config.get("timing_optimization", True)

        self.pending_orders: list[Order] = []
        self.executed_orders: list[Order] = []
        self.transaction_log: list[dict] = []

        # Timing statistics
        self._timing_stats: dict[str, dict[int, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )

    def estimate_slippage(
        self,
        order_size_dollars: float,
        liquidity: float,
        volume_24h: float,
        spread: float = 0.01,
    ) -> dict:
        """Estimate slippage for a given order size.

        Uses a simple market impact model:
        slippage = spread/2 + k * (order_size / liquidity)^0.5

        where k is the Kyle's lambda estimate.
        """
        if liquidity <= 0:
            return {
                "estimated_slippage_pct": self.max_slippage,
                "estimated_slippage_dollars": order_size_dollars * self.max_slippage,
                "executable": False,
                "reason": "No liquidity data available",
            }

        # Market impact coefficient (empirical, roughly calibrated for prediction markets)
        k = 0.1

        # Square-root impact model
        size_ratio = order_size_dollars / liquidity
        impact = spread / 2.0 + k * np.sqrt(size_ratio)

        # Volume-based penalty if order is large relative to daily volume
        volume_penalty = 0.0
        if volume_24h > 0 and order_size_dollars > volume_24h * 0.01:
            volume_penalty = 0.005 * (order_size_dollars / volume_24h)

        total_slippage = impact + volume_penalty

        executable = total_slippage <= self.max_slippage

        return {
            "estimated_slippage_pct": float(total_slippage),
            "estimated_slippage_dollars": float(order_size_dollars * total_slippage),
            "market_impact": float(impact),
            "volume_penalty": float(volume_penalty),
            "size_as_pct_of_liquidity": float(size_ratio * 100),
            "executable": executable,
            "reason": "ok" if executable else f"Slippage {total_slippage:.4f} exceeds max {self.max_slippage}",
        }

    def route_order(
        self,
        markets: list[Market],
        side: PositionSide,
        dollar_size: float,
    ) -> dict:
        """Route to the cheapest platform for equivalent contracts.

        Given markets on different platforms for the same question,
        finds the best execution venue.
        """
        if not markets:
            return {"best_platform": None, "reason": "No markets provided"}

        candidates = []
        for market in markets:
            if side == PositionSide.YES:
                price = market.yes_price
            else:
                price = market.no_price

            slippage = self.estimate_slippage(
                dollar_size, market.liquidity, market.volume_24h, market.spread
            )

            # Total cost = price + slippage + estimated fees
            fee_rate = self._get_fee_rate(market.platform)
            total_cost = price + slippage["estimated_slippage_pct"] + fee_rate

            candidates.append({
                "platform": market.platform.value,
                "platform_id": market.platform_id,
                "price": price,
                "slippage": slippage["estimated_slippage_pct"],
                "fee_rate": fee_rate,
                "total_cost": total_cost,
                "liquidity": market.liquidity,
                "executable": slippage["executable"],
            })

        # Sort by total cost (cheapest first), preferring executable orders
        candidates.sort(key=lambda c: (not c["executable"], c["total_cost"]))

        best = candidates[0]
        return {
            "best_platform": best["platform"],
            "best_platform_id": best["platform_id"],
            "best_price": best["price"],
            "total_cost": best["total_cost"],
            "all_candidates": candidates,
        }

    def create_order(
        self,
        platform: str,
        platform_market_id: str,
        market_title: str,
        side: PositionSide,
        price: float,
        quantity: float,
    ) -> Order:
        """Create a new order (does not execute — execution is platform-specific)."""
        order = Order(
            order_id=str(uuid.uuid4()),
            platform=platform,
            platform_market_id=platform_market_id,
            market_title=market_title,
            side=side,
            price=price,
            quantity=quantity,
        )
        self.pending_orders.append(order)
        logger.info(
            f"Created order {order.order_id}: {side.value} {quantity:.2f}@{price:.4f} "
            f"on {platform}"
        )
        return order

    def record_fill(
        self,
        order_id: str,
        fill_price: float,
        fill_quantity: float,
        fees: float = 0.0,
    ) -> Order:
        """Record that an order was filled (called after platform execution)."""
        order = None
        for i, o in enumerate(self.pending_orders):
            if o.order_id == order_id:
                order = self.pending_orders.pop(i)
                break

        if not order:
            raise ValueError(f"Order {order_id} not found in pending orders")

        order.fill_price = fill_price
        order.fill_quantity = fill_quantity
        order.fees = fees
        order.filled_at = datetime.utcnow()
        order.status = OrderStatus.FILLED if fill_quantity >= order.quantity else OrderStatus.PARTIAL
        order.compute_slippage()

        self.executed_orders.append(order)
        self.transaction_log.append({
            "order_id": order.order_id,
            "platform": order.platform,
            "side": order.side.value,
            "intended_price": order.price,
            "fill_price": fill_price,
            "quantity": fill_quantity,
            "fees": fees,
            "slippage": order.slippage,
            "timestamp": order.filled_at.isoformat(),
        })

        logger.info(
            f"Filled order {order_id}: {fill_quantity:.2f}@{fill_price:.4f} "
            f"(slippage={order.slippage:.4f}, fees={fees:.4f})"
        )
        return order

    def get_timing_recommendation(self, platform: str, market_id: str) -> dict:
        """Recommend best time to execute based on historical patterns.

        Markets tend to be most mispriced on weekends, overnight, and
        immediately after major news events.
        """
        now = datetime.utcnow()
        hour = now.hour
        dow = now.weekday()

        # General heuristics (refinable with actual data from _timing_stats)
        score = 0.5  # neutral

        # Weekend premium: markets are thinner
        if dow >= 5:  # Saturday, Sunday
            score += 0.15

        # Overnight in US (UTC 04:00-12:00 = US midnight-8am ET)
        if 4 <= hour <= 12:
            score += 0.10

        # Market open volatility (UTC 13:30-15:00 = US 9:30-11am ET)
        if 13 <= hour <= 15:
            score -= 0.05  # more efficient during active hours

        # Check platform-specific data
        platform_key = f"{platform}:{market_id}"
        if platform_key in self._timing_stats:
            hour_stats = self._timing_stats[platform_key]
            if hour in hour_stats:
                hist_spreads = hour_stats[hour]
                avg_spread = np.mean(hist_spreads) if hist_spreads else 0
                if avg_spread > 0.02:
                    score += 0.10  # historically wider spreads at this time

        return {
            "current_score": float(min(1.0, max(0.0, score))),
            "is_favorable": score >= 0.5,
            "hour_utc": hour,
            "day_of_week": dow,
            "recommendation": (
                "FAVORABLE - thinner markets likely to have wider spreads/mispricing"
                if score >= 0.6
                else "NEUTRAL - normal market conditions"
                if score >= 0.4
                else "UNFAVORABLE - active markets, tighter spreads"
            ),
        }

    def get_transaction_summary(self) -> dict:
        """Summarize all transaction costs."""
        if not self.executed_orders:
            return {
                "total_orders": 0,
                "total_fees": 0.0,
                "total_slippage": 0.0,
                "avg_slippage": 0.0,
            }

        fees = sum(o.fees for o in self.executed_orders)
        slippages = [o.slippage for o in self.executed_orders]

        gross_pnl = 0.0
        for o in self.executed_orders:
            if o.fill_price is not None:
                if o.side == PositionSide.YES:
                    gross_pnl += o.fill_quantity * (1.0 - o.fill_price)  # max payoff - cost
                else:
                    gross_pnl += o.fill_quantity * o.fill_price

        return {
            "total_orders": len(self.executed_orders),
            "total_fees": float(fees),
            "total_slippage_pct": float(np.sum(slippages)),
            "avg_slippage_pct": float(np.mean(slippages)),
            "max_slippage_pct": float(np.max(slippages)),
            "gross_trade_value": float(
                sum(o.fill_quantity * (o.fill_price or o.price) for o in self.executed_orders)
            ),
            "net_after_costs": float(gross_pnl - fees),
            "by_platform": self._costs_by_platform(),
        }

    def _get_fee_rate(self, platform: Platform) -> float:
        """Get estimated fee rate for a platform."""
        fee_rates = {
            Platform.POLYMARKET: 0.0,    # Polymarket currently 0% taker fee
            Platform.KALSHI: 0.01,       # Kalshi charges fees on profits
            Platform.METACULUS: 0.0,     # Not a trading platform
            Platform.MANIFOLD: 0.0,     # Play money
        }
        return fee_rates.get(platform, 0.01)

    def _costs_by_platform(self) -> dict[str, dict]:
        by_platform: dict[str, list[Order]] = defaultdict(list)
        for o in self.executed_orders:
            by_platform[o.platform].append(o)

        result = {}
        for platform, orders in by_platform.items():
            result[platform] = {
                "orders": len(orders),
                "total_fees": sum(o.fees for o in orders),
                "avg_slippage": float(np.mean([o.slippage for o in orders])),
            }
        return result
