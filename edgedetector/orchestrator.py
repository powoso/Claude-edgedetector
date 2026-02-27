"""Main Orchestrator.

Ties all components together: monitors, calibration, pattern recognition,
portfolio management, execution, and reporting into a unified pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from edgedetector.calibration.engine import CalibrationEngine
from edgedetector.execution.engine import ExecutionEngine
from edgedetector.market_monitors.aggregator import MarketAggregator
from edgedetector.pattern_recognition.engine import PatternEngine
from edgedetector.portfolio.manager import PortfolioManager
from edgedetector.reporting.dashboard import Dashboard
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


class EdgeDetector:
    """Main orchestrator for the prediction market edge detection framework."""

    def __init__(self) -> None:
        self.aggregator = MarketAggregator()
        self.calibration = CalibrationEngine()
        self.patterns = PatternEngine()
        self.portfolio = PortfolioManager()
        self.execution = ExecutionEngine()
        self.dashboard = Dashboard(self.portfolio, self.calibration, self.execution)

        self._running = False
        self._poll_interval = get_section("general").get("poll_interval_seconds", 60)

    async def scan_once(self) -> dict:
        """Run a single scan cycle across all platforms.

        Returns summary of findings.
        """
        logger.info("Starting scan cycle...")

        # 1. Poll all platforms
        markets = await self.aggregator.poll_all()
        total_markets = sum(len(m) for m in markets.values())
        logger.info(f"Fetched {total_markets} markets across {len(markets)} platforms")

        # 2. Find cross-platform matches
        matches = self.aggregator.find_cross_platform_matches()
        arb_matches = [m for m in matches if m.arbitrage_opportunity > 0.001]
        logger.info(f"Found {len(matches)} cross-platform matches, {len(arb_matches)} with arbitrage")

        # 3. Ingest snapshots for pattern recognition
        self.patterns.ingest_snapshots(self.aggregator.snapshots[-total_markets:])

        # 4. Detect patterns
        volume_leaders = self.aggregator.get_volume_leaders()
        price_movers = self.aggregator.get_price_movers()
        volume_spikes = self.aggregator.detect_volume_spikes()
        stale_markets = self.patterns.detect_stale_markets()

        # 5. Build edge opportunities from all signals
        opportunities = self._build_opportunities(
            matches, price_movers, volume_spikes, stale_markets
        )

        # 6. Allocate capital across opportunities
        allocated = self.portfolio.allocate_capital(opportunities)

        # 7. Update existing position marks
        price_map = {}
        for platform_markets in markets.values():
            for m in platform_markets:
                price_map[m.platform_id] = m.yes_price
        self.portfolio.update_marks(price_map)

        summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "total_markets": total_markets,
            "markets_by_platform": {p.value: len(m) for p, m in markets.items()},
            "cross_platform_matches": len(matches),
            "arbitrage_opportunities": len(arb_matches),
            "price_movers": len(price_movers),
            "volume_spikes": len(volume_spikes),
            "stale_markets": len(stale_markets),
            "edge_opportunities": len(opportunities),
            "allocated_opportunities": len(allocated),
        }

        logger.info(f"Scan complete: {summary}")
        return summary

    async def run_continuous(self) -> None:
        """Run continuous monitoring loop."""
        self._running = True
        logger.info(f"Starting continuous monitoring (poll interval: {self._poll_interval}s)")

        while self._running:
            try:
                summary = await self.scan_once()
                logger.info(f"Cycle complete. Next scan in {self._poll_interval}s")
            except Exception as e:
                logger.error(f"Error in scan cycle: {e}", exc_info=True)

            await asyncio.sleep(self._poll_interval)

    def stop(self) -> None:
        """Stop the continuous monitoring loop."""
        self._running = False

    def _build_opportunities(
        self,
        matches: list,
        price_movers: list[dict],
        volume_spikes: list[dict],
        stale_markets: list[dict],
    ) -> list[dict]:
        """Build a unified list of edge opportunities from all signal sources."""
        opportunities = []

        # Arbitrage opportunities
        for match in matches:
            if match.arbitrage_opportunity > 0.001:
                best_market = max(match.markets, key=lambda m: m.liquidity)
                opportunities.append({
                    "source": "arbitrage",
                    "edge": match.arbitrage_opportunity,
                    "market_price": match.best_yes_price,
                    "platform": match.best_yes_platform.value if match.best_yes_platform else "",
                    "platform_market_id": best_market.platform_id,
                    "market_title": match.question_summary,
                    "liquidity": best_market.liquidity,
                    "volume_24h": best_market.volume_24h,
                    "domain": best_market.category or "general",
                    "correlation_group": "",
                })

        # Price movers — markets that moved significantly may continue or revert
        for mover in price_movers[:20]:
            # Look for mean reversion opportunity on large moves
            if abs(mover["price_change"]) > 0.10:
                edge = -mover["price_change"] * 0.3  # 30% mean reversion bet
                opportunities.append({
                    "source": "mean_reversion",
                    "edge": edge,
                    "market_price": mover["last_price"],
                    "platform": mover["platform"],
                    "platform_market_id": mover["platform_id"],
                    "market_title": mover.get("market_key", ""),
                    "liquidity": 0,
                    "volume_24h": mover["volume_24h"],
                    "domain": "general",
                    "correlation_group": "",
                })

        # Stale markets — may have outdated prices
        for stale in stale_markets[:10]:
            opportunities.append({
                "source": "stale_market",
                "edge": 0.03,  # assume 3% mispricing on stale markets
                "market_price": stale["last_price"],
                "platform": stale["platform"],
                "platform_market_id": stale["platform_id"],
                "market_title": stale.get("market", ""),
                "liquidity": 0,
                "volume_24h": stale["volume_24h"],
                "domain": "general",
                "correlation_group": "",
            })

        # Rank by edge magnitude
        opportunities.sort(key=lambda o: abs(o.get("edge", 0)), reverse=True)

        # Apply volume-weighted edge scoring
        scored = self.patterns.compute_volume_weighted_edge(opportunities)
        return scored

    async def shutdown(self) -> None:
        """Clean shutdown."""
        self.stop()
        await self.aggregator.close_all()
        logger.info("EdgeDetector shutdown complete")
