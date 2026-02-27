"""Universal Calibration Engine.

Tracks all predictions, computes Brier scores, builds calibration curves,
and detects over/under-confidence for automatic probability adjustments.
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from edgedetector.models.predictions import (
    CalibrationBin,
    DomainScore,
    Prediction,
    PredictionOutcome,
)
from edgedetector.utils.config import get_section

logger = logging.getLogger(__name__)


class CalibrationEngine:
    """Master calibration tracker across all domains and models."""

    def __init__(self) -> None:
        config = get_section("calibration")
        self.brier_window_days = config.get("brier_score_window_days", 90)
        self.num_bins = config.get("calibration_bins", 10)
        self.min_predictions = config.get("min_predictions_for_calibration", 20)

        # In-memory prediction store (backed by DB in production)
        self.predictions: dict[str, Prediction] = {}  # prediction_id -> Prediction
        self._by_domain: dict[str, list[str]] = defaultdict(list)
        self._by_model: dict[str, list[str]] = defaultdict(list)

        # Calibration adjustment factors
        self._adjustments: dict[str, float] = {}  # "domain:model" -> adjustment factor

    def record_prediction(
        self,
        platform: str,
        platform_market_id: str,
        market_title: str,
        domain: str,
        model_name: str,
        predicted_probability: float,
        market_price: float,
        confidence: float = 0.5,
        market_close_date: Optional[datetime] = None,
    ) -> Prediction:
        """Record a new prediction from a model."""
        prediction_id = str(uuid.uuid4())
        edge = predicted_probability - market_price

        pred = Prediction(
            prediction_id=prediction_id,
            platform=platform,
            platform_market_id=platform_market_id,
            market_title=market_title,
            domain=domain,
            model_name=model_name,
            predicted_probability=predicted_probability,
            market_price_at_prediction=market_price,
            edge=edge,
            confidence=confidence,
            market_close_date=market_close_date,
        )

        self.predictions[prediction_id] = pred
        self._by_domain[domain].append(prediction_id)
        self._by_model[model_name].append(prediction_id)

        logger.info(
            f"Recorded prediction: {model_name}/{domain} "
            f"pred={predicted_probability:.3f} market={market_price:.3f} "
            f"edge={edge:+.3f}"
        )
        return pred

    def resolve_prediction(self, prediction_id: str, outcome: PredictionOutcome) -> Prediction:
        """Resolve a prediction and compute its Brier score."""
        pred = self.predictions.get(prediction_id)
        if not pred:
            raise ValueError(f"Prediction {prediction_id} not found")
        pred.resolve(outcome)
        logger.info(
            f"Resolved {prediction_id}: outcome={outcome.value} "
            f"brier={pred.brier_score:.4f}" if pred.brier_score is not None else ""
        )
        return pred

    def get_brier_scores(
        self,
        domain: Optional[str] = None,
        model_name: Optional[str] = None,
        window_days: Optional[int] = None,
    ) -> dict[str, float]:
        """Compute aggregate Brier scores with optional filters."""
        window = window_days or self.brier_window_days
        cutoff = datetime.utcnow() - timedelta(days=window)

        filtered = self._filter_predictions(domain, model_name, cutoff, resolved_only=True)
        if not filtered:
            return {"mean_brier": float("nan"), "count": 0}

        scores = [p.brier_score for p in filtered if p.brier_score is not None]
        if not scores:
            return {"mean_brier": float("nan"), "count": 0}

        arr = np.array(scores)
        return {
            "mean_brier": float(np.mean(arr)),
            "median_brier": float(np.median(arr)),
            "std_brier": float(np.std(arr)),
            "count": len(scores),
            "best_brier": float(np.min(arr)),
            "worst_brier": float(np.max(arr)),
        }

    def build_calibration_curve(
        self,
        domain: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> list[CalibrationBin]:
        """Build calibration curve: are your 70% predictions winning 70% of the time?"""
        filtered = self._filter_predictions(domain, model_name, resolved_only=True)
        if len(filtered) < self.min_predictions:
            return []

        bin_edges = np.linspace(0.0, 1.0, self.num_bins + 1)
        bins: list[CalibrationBin] = []

        for i in range(self.num_bins):
            lower = float(bin_edges[i])
            upper = float(bin_edges[i + 1])
            center = (lower + upper) / 2.0

            in_bin = [
                p for p in filtered
                if lower <= p.predicted_probability < upper
                and p.brier_score is not None
            ]

            if not in_bin:
                bins.append(CalibrationBin(
                    bin_lower=lower,
                    bin_upper=upper,
                    bin_center=center,
                    predicted_mean=center,
                    actual_frequency=0.0,
                    count=0,
                    overconfidence=0.0,
                ))
                continue

            predicted_mean = np.mean([p.predicted_probability for p in in_bin])
            actual_freq = np.mean([
                1.0 if p.outcome == PredictionOutcome.YES else 0.0
                for p in in_bin
            ])

            bins.append(CalibrationBin(
                bin_lower=lower,
                bin_upper=upper,
                bin_center=center,
                predicted_mean=float(predicted_mean),
                actual_frequency=float(actual_freq),
                count=len(in_bin),
                overconfidence=float(predicted_mean - actual_freq),
            ))

        return bins

    def compute_calibration_error(
        self,
        domain: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> float:
        """Compute Expected Calibration Error (ECE)."""
        bins = self.build_calibration_curve(domain, model_name)
        if not bins:
            return float("nan")

        total_count = sum(b.count for b in bins)
        if total_count == 0:
            return float("nan")

        ece = sum(
            (b.count / total_count) * abs(b.overconfidence)
            for b in bins
        )
        return ece

    def detect_overconfidence(
        self,
        domain: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> dict[str, float]:
        """Detect systematic overconfidence/underconfidence patterns."""
        bins = self.build_calibration_curve(domain, model_name)
        if not bins:
            return {"bias": 0.0, "direction": "unknown"}

        weighted_bias = 0.0
        total_weight = 0
        for b in bins:
            if b.count > 0:
                weighted_bias += b.overconfidence * b.count
                total_weight += b.count

        if total_weight == 0:
            return {"bias": 0.0, "direction": "unknown"}

        avg_bias = weighted_bias / total_weight

        # Detect if it's more overconfident at extremes vs center
        extreme_bins = [b for b in bins if b.bin_center < 0.2 or b.bin_center > 0.8]
        center_bins = [b for b in bins if 0.3 <= b.bin_center <= 0.7]

        extreme_bias = np.mean([b.overconfidence for b in extreme_bins]) if extreme_bins else 0.0
        center_bias = np.mean([b.overconfidence for b in center_bins]) if center_bins else 0.0

        return {
            "bias": float(avg_bias),
            "direction": "overconfident" if avg_bias > 0.02 else (
                "underconfident" if avg_bias < -0.02 else "well_calibrated"
            ),
            "extreme_bias": float(extreme_bias),
            "center_bias": float(center_bias),
            "ece": self.compute_calibration_error(domain, model_name),
        }

    def adjusted_probability(
        self,
        raw_probability: float,
        domain: str,
        model_name: str,
    ) -> float:
        """Apply calibration adjustment to a raw model probability.

        Uses historical overconfidence data to shrink predictions toward 0.5
        when the model has been systematically overconfident.
        """
        key = f"{domain}:{model_name}"

        # Recompute adjustment if not cached
        if key not in self._adjustments:
            bias_info = self.detect_overconfidence(domain, model_name)
            bias = bias_info.get("bias", 0.0)
            if np.isnan(bias):
                bias = 0.0
            self._adjustments[key] = bias

        bias = self._adjustments[key]

        # Shrink toward 0.5 proportional to detected overconfidence
        adjusted = raw_probability - bias * (raw_probability - 0.5)
        return max(0.01, min(0.99, adjusted))

    def get_domain_scores(self) -> list[DomainScore]:
        """Get aggregate performance scores for all domain/model combos."""
        combos: dict[str, list[Prediction]] = defaultdict(list)
        for pred in self.predictions.values():
            key = f"{pred.domain}:{pred.model_name}"
            combos[key].append(pred)

        scores = []
        for key, preds in combos.items():
            domain, model_name = key.split(":", 1)
            resolved = [p for p in preds if p.outcome not in (
                PredictionOutcome.PENDING, PredictionOutcome.CANCELLED
            )]
            brier_scores = [p.brier_score for p in resolved if p.brier_score is not None]

            # Hit rate: fraction where edge direction was correct
            hits = 0
            for p in resolved:
                if p.outcome == PredictionOutcome.YES and p.edge > 0:
                    hits += 1
                elif p.outcome == PredictionOutcome.NO and p.edge < 0:
                    hits += 1

            scores.append(DomainScore(
                domain=domain,
                model_name=model_name,
                total_predictions=len(preds),
                resolved_predictions=len(resolved),
                mean_brier_score=float(np.mean(brier_scores)) if brier_scores else 0.0,
                mean_edge=float(np.mean([p.edge for p in preds])),
                hit_rate=hits / len(resolved) if resolved else 0.0,
                calibration_error=self.compute_calibration_error(domain, model_name),
            ))

        return scores

    def _filter_predictions(
        self,
        domain: Optional[str] = None,
        model_name: Optional[str] = None,
        cutoff: Optional[datetime] = None,
        resolved_only: bool = False,
    ) -> list[Prediction]:
        """Filter predictions by criteria."""
        preds = list(self.predictions.values())

        if domain:
            preds = [p for p in preds if p.domain == domain]
        if model_name:
            preds = [p for p in preds if p.model_name == model_name]
        if cutoff:
            preds = [p for p in preds if p.predicted_at >= cutoff]
        if resolved_only:
            preds = [
                p for p in preds
                if p.outcome not in (PredictionOutcome.PENDING, PredictionOutcome.CANCELLED)
            ]

        return preds
