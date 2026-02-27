"""Market monitoring clients for prediction market platforms."""

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.market_monitors.polymarket import PolymarketMonitor
from edgedetector.market_monitors.kalshi import KalshiMonitor
from edgedetector.market_monitors.metaculus import MetaculusMonitor
from edgedetector.market_monitors.manifold import ManifoldMonitor
from edgedetector.market_monitors.aggregator import MarketAggregator

__all__ = [
    "BaseMonitor",
    "PolymarketMonitor",
    "KalshiMonitor",
    "MetaculusMonitor",
    "ManifoldMonitor",
    "MarketAggregator",
]
