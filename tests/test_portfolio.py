"""Tests for the Portfolio Manager."""

from edgedetector.models.portfolio import PositionSide
from edgedetector.portfolio.manager import PortfolioManager


class TestPortfolioManager:
    def _make_manager(self, bankroll=10000.0):
        pm = PortfolioManager()
        pm.total_bankroll = bankroll
        return pm

    def test_kelly_size_positive_edge(self):
        pm = self._make_manager()
        size = pm.kelly_size(edge=0.10, odds=1.0)
        assert size > 0
        assert size <= pm.max_position_pct

    def test_kelly_size_no_edge(self):
        pm = self._make_manager()
        size = pm.kelly_size(edge=0.0, odds=1.0)
        assert size == 0.0

    def test_kelly_size_negative_edge(self):
        pm = self._make_manager()
        size = pm.kelly_size(edge=-0.05, odds=1.0)
        assert size == 0.0

    def test_kelly_correlated_smaller(self):
        pm = self._make_manager()
        normal = pm.kelly_size(edge=0.10, odds=1.0, is_correlated=False)
        correlated = pm.kelly_size(edge=0.10, odds=1.0, is_correlated=True)
        assert correlated <= normal

    def test_compute_position_size(self):
        pm = self._make_manager()
        result = pm.compute_position_size(
            edge=0.05,
            market_price=0.50,
            liquidity=50000,
            volume_24h=100000,
            domain="politics",
        )
        assert result["dollar_size"] > 0
        assert result["reason"] == "ok"

    def test_position_size_below_threshold(self):
        pm = self._make_manager()
        result = pm.compute_position_size(
            edge=0.005,  # below 2% threshold
            market_price=0.50,
            liquidity=50000,
            volume_24h=100000,
            domain="test",
        )
        assert result["dollar_size"] == 0.0

    def test_open_close_position(self):
        pm = self._make_manager()
        pos = pm.open_position(
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test",
            domain="politics",
            side=PositionSide.YES,
            entry_price=0.50,
            quantity=100.0,
        )
        assert pos.position_id in pm.positions
        assert pos.cost_basis == 50.0  # 100 * 0.50

        closed = pm.close_position(pos.position_id, exit_price=0.70, fees=0.50)
        assert pos.position_id not in pm.positions
        assert closed.realized_pnl == 70.0 - 50.0 - 0.50  # 19.5

    def test_risk_metrics(self):
        pm = self._make_manager()
        pm.open_position(
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test 1",
            domain="politics",
            side=PositionSide.YES,
            entry_price=0.50,
            quantity=100.0,
        )
        pm.open_position(
            platform="kalshi",
            platform_market_id="m2",
            market_title="Test 2",
            domain="weather",
            side=PositionSide.NO,
            entry_price=0.30,
            quantity=50.0,
        )

        metrics = pm.get_risk_metrics()
        assert metrics.total_positions == 2
        assert metrics.deployed_capital > 0
        assert "politics" in metrics.domain_exposure
        assert "weather" in metrics.domain_exposure

    def test_capital_allocation(self):
        pm = self._make_manager()
        opps = [
            {
                "edge": 0.08,
                "market_price": 0.50,
                "liquidity": 50000,
                "volume_24h": 100000,
                "domain": "politics",
                "correlation_group": "",
                "platform": "polymarket",
                "platform_market_id": "m1",
                "market_title": "Opp 1",
            },
            {
                "edge": 0.05,
                "market_price": 0.60,
                "liquidity": 30000,
                "volume_24h": 50000,
                "domain": "weather",
                "correlation_group": "",
                "platform": "kalshi",
                "platform_market_id": "m2",
                "market_title": "Opp 2",
            },
        ]
        allocated = pm.allocate_capital(opps)
        assert len(allocated) >= 1
        assert allocated[0]["allocated_dollars"] > 0

    def test_diversification_score(self):
        pm = self._make_manager()
        # Single domain = 0 diversification
        score = pm._compute_diversification({"politics": 1000})
        assert score == 0.0

        # Two equal domains = max diversification for 2
        score = pm._compute_diversification({"politics": 500, "weather": 500})
        assert abs(score - 1.0) < 0.01
