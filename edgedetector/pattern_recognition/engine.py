"""Cross-Domain Pattern Recognition Engine.

Detects correlations, information cascades, liquidity regimes,
market maker behavior, and volume-weighted edge opportunities.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from scipy import stats as scipy_stats

from edgedetector.models.markets import Market, MarketSnapshot, Platform

logger = logging.getLogger(__name__)


class PatternEngine:
    """Detects cross-domain patterns and market microstructure signals."""

    def __init__(self) -> None:
        # Time series of snapshots indexed by market key
        self.series: dict[str, list[MarketSnapshot]] = defaultdict(list)

    def ingest_snapshots(self, snapshots: list[MarketSnapshot]) -> None:
        """Add new snapshots to the time series store."""
        for snap in snapshots:
            key = f"{snap.platform.value}:{snap.platform_id}"
            self.series[key].append(snap)
            # Keep sorted by timestamp
            self.series[key].sort(key=lambda s: s.timestamp)

    def detect_correlations(
        self,
        min_observations: int = 10,
        min_abs_correlation: float = 0.3,
    ) -> list[dict]:
        """Find pairs of markets whose prices move together unexpectedly.

        Returns pairs with their Pearson correlation, sorted by absolute value.
        """
        # Build price return series for each market
        returns: dict[str, list[float]] = {}
        timestamps: dict[str, list[datetime]] = {}

        for key, snaps in self.series.items():
            if len(snaps) < min_observations:
                continue
            prices = [s.yes_price for s in snaps]
            # Compute log returns
            rets = [
                np.log(prices[i] / prices[i - 1]) if prices[i - 1] > 0 else 0.0
                for i in range(1, len(prices))
            ]
            returns[key] = rets
            timestamps[key] = [s.timestamp for s in snaps[1:]]

        keys = list(returns.keys())
        correlations = []

        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                r1, r2 = returns[k1], returns[k2]

                # Align by overlapping time windows (rough alignment)
                min_len = min(len(r1), len(r2))
                if min_len < min_observations:
                    continue

                # Use the most recent overlapping observations
                a = np.array(r1[-min_len:])
                b = np.array(r2[-min_len:])

                # Skip if no variance
                if np.std(a) < 1e-10 or np.std(b) < 1e-10:
                    continue

                corr, p_value = scipy_stats.pearsonr(a, b)

                if abs(corr) >= min_abs_correlation and p_value < 0.05:
                    correlations.append({
                        "market_a": k1,
                        "market_b": k2,
                        "correlation": float(corr),
                        "p_value": float(p_value),
                        "observations": min_len,
                    })

        correlations.sort(key=lambda c: abs(c["correlation"]), reverse=True)
        return correlations

    def detect_information_cascades(
        self,
        window_minutes: int = 60,
        price_change_threshold: float = 0.05,
    ) -> list[dict]:
        """Detect when a price move in one market precedes moves in related markets.

        Identifies potential information cascades where news in one domain
        creates mispricing in another.
        """
        cascades = []
        keys = list(self.series.keys())

        for key, snaps in self.series.items():
            if len(snaps) < 3:
                continue

            # Find large price moves
            for i in range(1, len(snaps)):
                change = snaps[i].yes_price - snaps[i - 1].yes_price
                if abs(change) < price_change_threshold:
                    continue

                # This market had a big move. Check if other markets moved after
                move_time = snaps[i].timestamp
                window_end = move_time + timedelta(minutes=window_minutes)

                followers = []
                for other_key, other_snaps in self.series.items():
                    if other_key == key:
                        continue
                    # Find snapshots in the window after the move
                    before = [s for s in other_snaps if s.timestamp <= move_time]
                    after = [
                        s for s in other_snaps
                        if move_time < s.timestamp <= window_end
                    ]
                    if not before or not after:
                        continue

                    other_change = after[-1].yes_price - before[-1].yes_price
                    if abs(other_change) >= price_change_threshold * 0.5:
                        followers.append({
                            "market": other_key,
                            "price_change": float(other_change),
                            "lag_minutes": (
                                after[-1].timestamp - move_time
                            ).total_seconds() / 60.0,
                        })

                if followers:
                    cascades.append({
                        "leader_market": key,
                        "leader_change": float(change),
                        "move_time": move_time.isoformat(),
                        "followers": followers,
                    })

        return cascades

    def analyze_liquidity_regimes(self) -> list[dict]:
        """Model which markets are most inefficient at which times.

        Returns time-of-day and day-of-week patterns in spread and volume.
        """
        regimes = []

        for key, snaps in self.series.items():
            if len(snaps) < 24:  # Need at least a day of data
                continue

            # Group by hour of day
            by_hour: dict[int, list[MarketSnapshot]] = defaultdict(list)
            for s in snaps:
                by_hour[s.timestamp.hour].append(s)

            # Group by day of week
            by_dow: dict[int, list[MarketSnapshot]] = defaultdict(list)
            for s in snaps:
                by_dow[s.timestamp.weekday()].append(s)

            # Compute spreads and volumes by time bucket
            hourly_stats = {}
            for hour, hour_snaps in by_hour.items():
                spreads = [abs(s.yes_price - (1.0 - s.no_price)) for s in hour_snaps]
                volumes = [s.volume_24h for s in hour_snaps]
                hourly_stats[hour] = {
                    "avg_spread": float(np.mean(spreads)) if spreads else 0.0,
                    "avg_volume": float(np.mean(volumes)) if volumes else 0.0,
                    "count": len(hour_snaps),
                }

            dow_stats = {}
            dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            for dow, dow_snaps in by_dow.items():
                spreads = [abs(s.yes_price - (1.0 - s.no_price)) for s in dow_snaps]
                volumes = [s.volume_24h for s in dow_snaps]
                dow_stats[dow_names[dow]] = {
                    "avg_spread": float(np.mean(spreads)) if spreads else 0.0,
                    "avg_volume": float(np.mean(volumes)) if volumes else 0.0,
                    "count": len(dow_snaps),
                }

            # Find most and least efficient times
            if hourly_stats:
                worst_hour = max(hourly_stats.items(), key=lambda x: x[1]["avg_spread"])
                best_hour = min(hourly_stats.items(), key=lambda x: x[1]["avg_spread"])
            else:
                worst_hour = best_hour = (0, {"avg_spread": 0})

            regimes.append({
                "market": key,
                "hourly_stats": hourly_stats,
                "daily_stats": dow_stats,
                "most_inefficient_hour": worst_hour[0],
                "most_efficient_hour": best_hour[0],
                "total_snapshots": len(snaps),
            })

        return regimes

    def detect_stale_markets(
        self,
        stale_threshold_hours: float = 24.0,
        price_unchanged_threshold: float = 0.001,
    ) -> list[dict]:
        """Detect markets that are stale vs actively maintained.

        Stale markets = no price change for extended periods despite volume elsewhere.
        These may have outdated prices ripe for correction.
        """
        stale = []
        now = datetime.utcnow()

        for key, snaps in self.series.items():
            if len(snaps) < 3:
                continue

            # Check recent price variance
            recent_cutoff = now - timedelta(hours=stale_threshold_hours)
            recent = [s for s in snaps if s.timestamp >= recent_cutoff]

            if len(recent) < 2:
                continue

            prices = [s.yes_price for s in recent]
            price_range = max(prices) - min(prices)

            if price_range < price_unchanged_threshold:
                stale.append({
                    "market": key,
                    "platform": snaps[-1].platform.value,
                    "platform_id": snaps[-1].platform_id,
                    "last_price": snaps[-1].yes_price,
                    "price_range_24h": float(price_range),
                    "last_snapshot": snaps[-1].timestamp.isoformat(),
                    "volume_24h": snaps[-1].volume_24h,
                    "stale_hours": stale_threshold_hours,
                })

        return stale

    def compute_volume_weighted_edge(
        self,
        opportunities: list[dict],
    ) -> list[dict]:
        """Compare: large edge in illiquid market vs small edge in liquid market.

        Input dicts should have: edge, liquidity, volume_24h, market_key
        Returns ranked opportunities by expected value accounting for executability.
        """
        scored = []
        for opp in opportunities:
            edge = abs(opp.get("edge", 0))
            liquidity = opp.get("liquidity", 0)
            volume = opp.get("volume_24h", 0)

            # Estimate executable size as fraction of liquidity
            max_position = min(liquidity * 0.1, volume * 0.05)  # 10% of liquidity or 5% of volume
            if max_position <= 0:
                max_position = 1.0  # minimum $1

            # Expected value = edge * executable size
            ev = edge * max_position

            # Slippage penalty: thinner markets have higher slippage
            slippage_factor = 1.0
            if liquidity > 0:
                # Rough model: slippage = position / (2 * liquidity)
                slippage_factor = max(0.5, 1.0 - max_position / (2 * liquidity))

            adjusted_ev = ev * slippage_factor

            scored.append({
                **opp,
                "max_position": max_position,
                "raw_ev": float(ev),
                "slippage_factor": float(slippage_factor),
                "adjusted_ev": float(adjusted_ev),
            })

        scored.sort(key=lambda s: s["adjusted_ev"], reverse=True)
        return scored
