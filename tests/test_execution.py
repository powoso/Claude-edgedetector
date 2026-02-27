"""Tests for the Execution Engine."""

from edgedetector.execution.engine import ExecutionEngine
from edgedetector.models.markets import Market, Platform
from edgedetector.models.portfolio import PositionSide


class TestExecutionEngine:
    def test_estimate_slippage(self):
        engine = ExecutionEngine()
        result = engine.estimate_slippage(
            order_size_dollars=100,
            liquidity=50000,
            volume_24h=100000,
        )
        assert result["estimated_slippage_pct"] > 0
        assert result["executable"]

    def test_estimate_slippage_no_liquidity(self):
        engine = ExecutionEngine()
        result = engine.estimate_slippage(
            order_size_dollars=100,
            liquidity=0,
            volume_24h=0,
        )
        assert result["executable"] is False

    def test_route_order(self):
        engine = ExecutionEngine()
        markets = [
            Market(
                platform=Platform.POLYMARKET,
                platform_id="p1",
                title="Test",
                yes_price=0.55,
                no_price=0.45,
                liquidity=50000,
                volume_24h=100000,
            ),
            Market(
                platform=Platform.KALSHI,
                platform_id="k1",
                title="Test",
                yes_price=0.58,
                no_price=0.42,
                liquidity=30000,
                volume_24h=50000,
            ),
        ]
        result = engine.route_order(markets, PositionSide.YES, 100)
        assert result["best_platform"] == "polymarket"  # cheaper YES

    def test_create_and_fill_order(self):
        engine = ExecutionEngine()
        order = engine.create_order(
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test",
            side=PositionSide.YES,
            price=0.55,
            quantity=100,
        )
        assert len(engine.pending_orders) == 1

        filled = engine.record_fill(
            order_id=order.order_id,
            fill_price=0.56,
            fill_quantity=100,
            fees=0.0,
        )
        assert len(engine.pending_orders) == 0
        assert len(engine.executed_orders) == 1
        assert abs(filled.slippage - 0.01) < 1e-9  # |0.56 - 0.55|

    def test_timing_recommendation(self):
        engine = ExecutionEngine()
        rec = engine.get_timing_recommendation("polymarket", "m1")
        assert "current_score" in rec
        assert "recommendation" in rec
        assert 0.0 <= rec["current_score"] <= 1.0

    def test_transaction_summary_empty(self):
        engine = ExecutionEngine()
        summary = engine.get_transaction_summary()
        assert summary["total_orders"] == 0
