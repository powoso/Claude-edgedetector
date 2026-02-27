"""Tests for the Calibration Engine."""

import numpy as np

from edgedetector.calibration.engine import CalibrationEngine
from edgedetector.models.predictions import PredictionOutcome


class TestCalibrationEngine:
    def _make_engine_with_predictions(self, n=50):
        """Helper to create an engine with synthetic resolved predictions."""
        engine = CalibrationEngine()
        np.random.seed(42)

        for i in range(n):
            pred_prob = np.random.uniform(0.1, 0.9)
            market_price = pred_prob + np.random.uniform(-0.1, 0.1)
            market_price = max(0.01, min(0.99, market_price))

            pred = engine.record_prediction(
                platform="test",
                platform_market_id=f"m{i}",
                market_title=f"Test market {i}",
                domain="test_domain",
                model_name="test_model",
                predicted_probability=pred_prob,
                market_price=market_price,
            )
            # Resolve based on true probability with noise
            actual = np.random.random() < pred_prob
            outcome = PredictionOutcome.YES if actual else PredictionOutcome.NO
            engine.resolve_prediction(pred.prediction_id, outcome)

        return engine

    def test_record_prediction(self):
        engine = CalibrationEngine()
        pred = engine.record_prediction(
            platform="polymarket",
            platform_market_id="m1",
            market_title="Test",
            domain="politics",
            model_name="gpt4",
            predicted_probability=0.70,
            market_price=0.55,
        )
        assert pred.prediction_id in engine.predictions
        assert pred.edge == 0.70 - 0.55
        assert pred.outcome == PredictionOutcome.PENDING

    def test_resolve_prediction(self):
        engine = CalibrationEngine()
        pred = engine.record_prediction(
            platform="test",
            platform_market_id="m1",
            market_title="Test",
            domain="test",
            model_name="model",
            predicted_probability=0.80,
            market_price=0.60,
        )
        resolved = engine.resolve_prediction(pred.prediction_id, PredictionOutcome.YES)
        assert resolved.brier_score is not None
        # Brier = (0.80 - 1.0)^2 = 0.04
        assert abs(resolved.brier_score - 0.04) < 0.001

    def test_brier_scores(self):
        engine = self._make_engine_with_predictions(50)
        scores = engine.get_brier_scores()
        assert scores["count"] == 50
        assert 0.0 <= scores["mean_brier"] <= 1.0

    def test_calibration_curve(self):
        engine = self._make_engine_with_predictions(100)
        bins = engine.build_calibration_curve()
        assert len(bins) == 10  # default 10 bins
        # Each bin should have reasonable values
        for b in bins:
            assert 0.0 <= b.bin_lower <= b.bin_upper <= 1.0
            assert b.count >= 0

    def test_calibration_error(self):
        engine = self._make_engine_with_predictions(100)
        ece = engine.compute_calibration_error()
        assert not np.isnan(ece)
        assert 0.0 <= ece <= 1.0

    def test_detect_overconfidence(self):
        engine = self._make_engine_with_predictions(100)
        result = engine.detect_overconfidence()
        assert "bias" in result
        assert "direction" in result
        assert result["direction"] in ("overconfident", "underconfident", "well_calibrated")

    def test_adjusted_probability(self):
        engine = self._make_engine_with_predictions(100)
        adjusted = engine.adjusted_probability(0.80, "test_domain", "test_model")
        assert 0.01 <= adjusted <= 0.99

    def test_domain_scores(self):
        engine = self._make_engine_with_predictions(30)
        scores = engine.get_domain_scores()
        assert len(scores) == 1
        s = scores[0]
        assert s.domain == "test_domain"
        assert s.model_name == "test_model"
        assert s.total_predictions == 30
        assert s.resolved_predictions == 30
        assert 0.0 <= s.hit_rate <= 1.0

    def test_empty_engine(self):
        engine = CalibrationEngine()
        scores = engine.get_brier_scores()
        assert scores["count"] == 0
        bins = engine.build_calibration_curve()
        assert len(bins) == 0
