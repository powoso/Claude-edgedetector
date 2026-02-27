"""Tests for the Pattern Recognition Engine."""

from datetime import datetime, timedelta

from edgedetector.models.markets import MarketSnapshot, Platform
from edgedetector.pattern_recognition.engine import PatternEngine


def _make_snapshots(platform_id, n=50, base_price=0.5, volatility=0.02):
    """Generate synthetic market snapshots."""
    import numpy as np

    np.random.seed(42)
    snaps = []
    price = base_price
    now = datetime.utcnow()

    for i in range(n):
        price += np.random.normal(0, volatility)
        price = max(0.01, min(0.99, price))
        snaps.append(MarketSnapshot(
            platform=Platform.POLYMARKET,
            platform_id=platform_id,
            timestamp=now - timedelta(hours=n - i),
            yes_price=price,
            no_price=1.0 - price,
            volume_24h=1000 + np.random.uniform(0, 500),
            liquidity=5000,
        ))
    return snaps


class TestPatternEngine:
    def test_ingest_snapshots(self):
        engine = PatternEngine()
        snaps = _make_snapshots("m1", n=20)
        engine.ingest_snapshots(snaps)
        assert "polymarket:m1" in engine.series
        assert len(engine.series["polymarket:m1"]) == 20

    def test_detect_stale_markets(self):
        engine = PatternEngine()
        # Create snapshots with no price movement
        now = datetime.utcnow()
        snaps = [
            MarketSnapshot(
                platform=Platform.POLYMARKET,
                platform_id="stale1",
                timestamp=now - timedelta(hours=i),
                yes_price=0.50,
                no_price=0.50,
                volume_24h=100,
            )
            for i in range(30)
        ]
        engine.ingest_snapshots(snaps)
        stale = engine.detect_stale_markets(stale_threshold_hours=24.0)
        assert len(stale) >= 1
        assert stale[0]["platform_id"] == "stale1"

    def test_volume_weighted_edge(self):
        engine = PatternEngine()
        opps = [
            {"edge": 0.10, "liquidity": 100, "volume_24h": 50, "market_key": "illiquid"},
            {"edge": 0.03, "liquidity": 100000, "volume_24h": 500000, "market_key": "liquid"},
        ]
        scored = engine.compute_volume_weighted_edge(opps)
        assert len(scored) == 2
        # The liquid market with small edge should have higher adjusted EV
        assert scored[0]["adjusted_ev"] >= scored[1]["adjusted_ev"]

    def test_detect_correlations_insufficient_data(self):
        engine = PatternEngine()
        snaps = _make_snapshots("m1", n=5)
        engine.ingest_snapshots(snaps)
        corrs = engine.detect_correlations(min_observations=10)
        assert corrs == []

    def test_detect_information_cascades_no_data(self):
        engine = PatternEngine()
        cascades = engine.detect_information_cascades()
        assert cascades == []
