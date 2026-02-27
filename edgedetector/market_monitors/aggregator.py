"""Market aggregator: polls all platforms, detects cross-platform matches and arbitrage."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime

from edgedetector.market_monitors.base import BaseMonitor
from edgedetector.market_monitors.kalshi import KalshiMonitor
from edgedetector.market_monitors.manifold import ManifoldMonitor
from edgedetector.market_monitors.metaculus import MetaculusMonitor
from edgedetector.market_monitors.polymarket import PolymarketMonitor
from edgedetector.models.markets import CrossPlatformMatch, Market, MarketSnapshot, Platform
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


def _normalize_title(title: str) -> str:
    """Normalize a market title for fuzzy matching across platforms."""
    title = title.lower().strip()
    # Remove common prefixes/suffixes
    title = re.sub(r"^(will |does |is |are |has |have |can |could |would |should )", "", title)
    title = re.sub(r"\?$", "", title)
    # Remove extra whitespace
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def _title_similarity(a: str, b: str) -> float:
    """Compute Jaccard similarity between two normalized titles."""
    words_a = set(_normalize_title(a).split())
    words_b = set(_normalize_title(b).split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


class MarketAggregator:
    """Aggregates markets from all platforms and identifies cross-platform opportunities."""

    def __init__(self) -> None:
        self.monitors: dict[Platform, BaseMonitor] = {}
        self.markets: dict[Platform, list[Market]] = {}
        self.snapshots: list[MarketSnapshot] = []
        self.cross_matches: list[CrossPlatformMatch] = []
        self._init_monitors()

    def _init_monitors(self) -> None:
        """Initialize enabled platform monitors."""
        monitor_classes = {
            Platform.POLYMARKET: (PolymarketMonitor, "polymarket"),
            Platform.KALSHI: (KalshiMonitor, "kalshi"),
            Platform.METACULUS: (MetaculusMonitor, "metaculus"),
            Platform.MANIFOLD: (ManifoldMonitor, "manifold"),
        }
        for platform, (cls, section_name) in monitor_classes.items():
            config = get_section(section_name)
            if config.get("enabled", True):
                self.monitors[platform] = cls(config)
                logger.info(f"Enabled monitor: {platform.value}")

    async def poll_all(self, limit_per_platform: int = 100) -> dict[Platform, list[Market]]:
        """Poll all enabled platforms concurrently."""
        tasks = {}
        for platform, monitor in self.monitors.items():
            tasks[platform] = asyncio.create_task(
                self._safe_fetch(monitor, limit_per_platform)
            )

        results = {}
        for platform, task in tasks.items():
            markets = await task
            results[platform] = markets
            logger.info(f"[{platform.value}] Fetched {len(markets)} active markets")

        self.markets = results

        # Take snapshots
        new_snapshots = []
        for platform_markets in results.values():
            for market in platform_markets:
                snap = MarketSnapshot(
                    platform=market.platform,
                    platform_id=market.platform_id,
                    timestamp=datetime.utcnow(),
                    yes_price=market.yes_price,
                    no_price=market.no_price,
                    volume_24h=market.volume_24h,
                    liquidity=market.liquidity,
                    num_traders=market.num_traders,
                )
                new_snapshots.append(snap)
        self.snapshots.extend(new_snapshots)

        return results

    async def _safe_fetch(self, monitor: BaseMonitor, limit: int) -> list[Market]:
        """Fetch with error handling so one platform failure doesn't kill everything."""
        try:
            return await monitor.fetch_active_markets(limit=limit)
        except Exception as e:
            logger.error(f"[{monitor.platform.value}] Failed to fetch: {e}")
            return []

    def find_cross_platform_matches(
        self, similarity_threshold: float = 0.6
    ) -> list[CrossPlatformMatch]:
        """Find markets across platforms that appear to be about the same question."""
        all_markets: list[Market] = []
        for platform_markets in self.markets.values():
            all_markets.extend(platform_markets)

        if len(all_markets) < 2:
            return []

        # Group by rough similarity
        matches: list[CrossPlatformMatch] = []
        used: set[str] = set()

        for i, m1 in enumerate(all_markets):
            key1 = f"{m1.platform.value}:{m1.platform_id}"
            if key1 in used:
                continue

            group = [m1]
            used.add(key1)

            for j, m2 in enumerate(all_markets):
                if i == j:
                    continue
                key2 = f"{m2.platform.value}:{m2.platform_id}"
                if key2 in used:
                    continue
                # Don't match within the same platform
                if m1.platform == m2.platform:
                    continue

                sim = _title_similarity(m1.title, m2.title)
                if sim >= similarity_threshold:
                    group.append(m2)
                    used.add(key2)

            if len(group) >= 2:
                match_text = _normalize_title(m1.title)
                match_id = hashlib.md5(match_text.encode()).hexdigest()[:12]
                match = CrossPlatformMatch(
                    match_id=match_id,
                    question_summary=m1.title,
                    markets=group,
                )
                match.compute_arbitrage()
                matches.append(match)

        # Sort by arbitrage opportunity
        matches.sort(key=lambda m: m.arbitrage_opportunity, reverse=True)
        self.cross_matches = matches
        return matches

    def get_volume_leaders(self, top_n: int = 20) -> list[Market]:
        """Get markets with highest 24h volume across all platforms."""
        all_markets = []
        for platform_markets in self.markets.values():
            all_markets.extend(platform_markets)
        all_markets.sort(key=lambda m: m.volume_24h, reverse=True)
        return all_markets[:top_n]

    def get_price_movers(self, snapshots_window: int = 100) -> list[dict]:
        """Detect markets with significant recent price movement."""
        if len(self.snapshots) < 2:
            return []

        recent = self.snapshots[-snapshots_window:]
        # Group by market
        by_market: dict[str, list[MarketSnapshot]] = {}
        for snap in recent:
            key = f"{snap.platform.value}:{snap.platform_id}"
            by_market.setdefault(key, []).append(snap)

        movers = []
        for key, snaps in by_market.items():
            if len(snaps) < 2:
                continue
            snaps.sort(key=lambda s: s.timestamp)
            first_price = snaps[0].yes_price
            last_price = snaps[-1].yes_price
            change = abs(last_price - first_price)
            if change > 0.02:  # 2% minimum move
                movers.append({
                    "market_key": key,
                    "platform": snaps[-1].platform.value,
                    "platform_id": snaps[-1].platform_id,
                    "price_change": last_price - first_price,
                    "abs_change": change,
                    "first_price": first_price,
                    "last_price": last_price,
                    "volume_24h": snaps[-1].volume_24h,
                })

        movers.sort(key=lambda m: m["abs_change"], reverse=True)
        return movers

    def detect_volume_spikes(self, multiplier: float = 3.0) -> list[dict]:
        """Detect markets with unusual volume relative to their history."""
        if len(self.snapshots) < 10:
            return []

        by_market: dict[str, list[MarketSnapshot]] = {}
        for snap in self.snapshots:
            key = f"{snap.platform.value}:{snap.platform_id}"
            by_market.setdefault(key, []).append(snap)

        spikes = []
        for key, snaps in by_market.items():
            if len(snaps) < 5:
                continue
            volumes = [s.volume_24h for s in snaps]
            avg_volume = sum(volumes[:-1]) / len(volumes[:-1])
            latest_volume = volumes[-1]
            if avg_volume > 0 and latest_volume > avg_volume * multiplier:
                spikes.append({
                    "market_key": key,
                    "platform": snaps[-1].platform.value,
                    "platform_id": snaps[-1].platform_id,
                    "latest_volume": latest_volume,
                    "avg_volume": avg_volume,
                    "spike_ratio": latest_volume / avg_volume,
                })

        spikes.sort(key=lambda s: s["spike_ratio"], reverse=True)
        return spikes

    async def close_all(self) -> None:
        """Close all monitor HTTP clients."""
        for monitor in self.monitors.values():
            await monitor.close()
