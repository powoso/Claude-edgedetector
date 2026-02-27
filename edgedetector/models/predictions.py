"""Prediction tracking models for calibration."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PredictionOutcome(str, enum.Enum):
    PENDING = "pending"
    YES = "yes"
    NO = "no"
    AMBIGUOUS = "ambiguous"
    CANCELLED = "cancelled"


class Prediction(BaseModel):
    """A single prediction made by a model against a market."""

    prediction_id: str
    platform: str
    platform_market_id: str
    market_title: str
    domain: str  # e.g., "politics", "weather", "sports", "crypto"
    model_name: str  # which model/strategy generated this

    # The prediction
    predicted_probability: float = Field(ge=0.0, le=1.0)
    market_price_at_prediction: float = Field(ge=0.0, le=1.0)
    edge: float = 0.0  # predicted_probability - market_price (or vice versa)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)

    # Timing
    predicted_at: datetime = Field(default_factory=datetime.utcnow)
    market_close_date: Optional[datetime] = None

    # Outcome tracking
    outcome: PredictionOutcome = PredictionOutcome.PENDING
    resolved_at: Optional[datetime] = None
    brier_score: Optional[float] = None  # (predicted - actual)^2

    def resolve(self, outcome: PredictionOutcome) -> None:
        """Resolve this prediction and compute Brier score."""
        self.outcome = outcome
        self.resolved_at = datetime.utcnow()

        if outcome == PredictionOutcome.YES:
            actual = 1.0
        elif outcome == PredictionOutcome.NO:
            actual = 0.0
        else:
            self.brier_score = None
            return

        self.brier_score = (self.predicted_probability - actual) ** 2


class CalibrationBin(BaseModel):
    """A bin in the calibration curve."""

    bin_lower: float
    bin_upper: float
    bin_center: float
    predicted_mean: float
    actual_frequency: float
    count: int
    overconfidence: float  # predicted_mean - actual_frequency (positive = overconfident)


class DomainScore(BaseModel):
    """Aggregate scoring for a specific domain/model combination."""

    domain: str
    model_name: str
    total_predictions: int = 0
    resolved_predictions: int = 0
    mean_brier_score: float = 0.0
    mean_edge: float = 0.0
    hit_rate: float = 0.0  # fraction where edge direction was correct
    calibration_error: float = 0.0  # mean absolute calibration error
    profit_loss: float = 0.0
    roi_pct: float = 0.0
    last_updated: datetime = Field(default_factory=datetime.utcnow)
