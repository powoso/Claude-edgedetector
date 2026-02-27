"""Tests for data models."""

from datetime import datetime, timedelta

from edgedetector.models.markets import CrossPlatformMatch, Market, Platform
from edgedetector.models.predictions import Prediction, PredictionOutcome
from edgedetector.models.portfolio import Order, Position, PositionSide


class TestMarket:
    def test_market_creation(self):
        m = Market(
            platform=Platform.POLYMARKET,
            platform_id="test-123",
            title="Will it rain tomorrow?",
            yes_price=0.65,
            no_price=0.35,
        )
        assert m.platform == Platform.POLYMARKET
        assert m.yes_price == 0.65
        assert m.is_active is True

    def test_market_mid_price(self):
        m = Market(
            platform=Platform.KALSHI,
            platform_id="k-1",
            title="Test",
            yes_price=0.60,
            no_price=0.38,
        )
        # mid = (0.60 + (1 - 0.38)) / 2 = (0.60 + 0.62) / 2 = 0.61
        assert abs(m.mid_price - 0.61) < 0.001

    def test_market_spread(self):
        m = Market(
            platform=Platform.KALSHI,
            platform_id="k-2",
            title="Test",
            yes_price=0.60,
            no_price=0.42,
        )
        # spread = |0.60 - (1 - 0.42)| = |0.60 - 0.58| = 0.02
        assert abs(m.spread - 0.02) < 0.001

    def test_market_resolved(self):
        m = Market(
            platform=Platform.POLYMARKET,
            platform_id="r-1",
            title="Resolved market",
            yes_price=1.0,
            no_price=0.0,
            resolved=True,
            resolution=True,
        )
        assert m.is_active is False

    def test_market_expired(self):
        m = Market(
            platform=Platform.KALSHI,
            platform_id="e-1",
            title="Expired",
            yes_price=0.5,
            no_price=0.5,
            close_date=datetime.utcnow() - timedelta(days=1),
        )
        assert m.is_active is False


class TestCrossPlatformMatch:
    def test_arbitrage_computation(self):
        m1 = Market(
            platform=Platform.POLYMARKET,
            platform_id="p1",
            title="Test question",
            yes_price=0.55,
            no_price=0.45,
        )
        m2 = Market(
            platform=Platform.KALSHI,
            platform_id="k1",
            title="Test question",
            yes_price=0.60,
            no_price=0.42,
        )
        match = CrossPlatformMatch(
            match_id="test",
            question_summary="Test question",
            markets=[m1, m2],
        )
        match.compute_arbitrage()

        assert match.best_yes_price == 0.55  # cheapest YES
        assert match.best_yes_platform == Platform.POLYMARKET
        assert abs(match.price_divergence - 0.05) < 0.001
        # arb = 1.0 - (0.55 + 0.42) = 0.03
        assert abs(match.arbitrage_opportunity - 0.03) < 0.001


class TestPrediction:
    def test_resolve_yes(self):
        p = Prediction(
            prediction_id="p1",
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test",
            domain="politics",
            model_name="test_model",
            predicted_probability=0.70,
            market_price_at_prediction=0.55,
        )
        p.resolve(PredictionOutcome.YES)
        assert p.outcome == PredictionOutcome.YES
        # Brier = (0.70 - 1.0)^2 = 0.09
        assert abs(p.brier_score - 0.09) < 0.001

    def test_resolve_no(self):
        p = Prediction(
            prediction_id="p2",
            platform="kalshi",
            platform_market_id="m2",
            market_title="Test",
            domain="weather",
            model_name="test_model",
            predicted_probability=0.30,
            market_price_at_prediction=0.50,
        )
        p.resolve(PredictionOutcome.NO)
        # Brier = (0.30 - 0.0)^2 = 0.09
        assert abs(p.brier_score - 0.09) < 0.001


class TestPosition:
    def test_update_mark(self):
        pos = Position(
            position_id="pos1",
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test",
            domain="politics",
            side=PositionSide.YES,
            entry_price=0.50,
            current_price=0.50,
            quantity=100.0,
            cost_basis=50.0,
        )
        pos.update_mark(0.60)
        assert pos.current_price == 0.60
        assert pos.current_value == 60.0
        assert pos.unrealized_pnl == 10.0

    def test_update_mark_no_side(self):
        pos = Position(
            position_id="pos2",
            platform="kalshi",
            platform_market_id="m2",
            market_title="Test",
            domain="weather",
            side=PositionSide.NO,
            entry_price=0.40,
            current_price=0.40,
            quantity=100.0,
            cost_basis=60.0,  # 100 * (1 - 0.40)
        )
        pos.update_mark(0.30)
        # NO value = 100 * (1 - 0.30) = 70
        assert pos.current_value == 70.0
        assert pos.unrealized_pnl == 10.0
