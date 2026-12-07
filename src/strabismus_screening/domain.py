"""Framework-independent screening decision policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TypeAlias

Box: TypeAlias = tuple[int, int, int, int]


class Outcome(StrEnum):
    """Conservative outcomes exposed by the screening pipeline."""

    SCREENING_INDICATION = "screening_indication"
    NO_SCREENING_INDICATION = "no_screening_indication"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class Detection:
    """One model detection in absolute image coordinates."""

    box: Box
    label: str
    score: float

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.box
        if x2 <= x1 or y2 <= y1:
            raise ValueError("detection box must have positive area")
        if not self.label.strip():
            raise ValueError("detection label must not be empty")
        if not isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("detection score must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class ScreeningDecision:
    """A user-facing decision and the evidence that produced it."""

    outcome: Outcome
    score: float | None
    reason: str


def decide_screening(
    detections: list[Detection] | tuple[Detection, ...],
    *,
    minimum_score: float,
) -> ScreeningDecision:
    """Map detector output to a conservative screening outcome.

    Scores are model confidences, not calibrated clinical probabilities. Empty,
    weak, or unrecognized output is explicitly inconclusive rather than normal.
    """

    if not isfinite(minimum_score) or not 0.0 <= minimum_score <= 1.0:
        raise ValueError("minimum_score must be between 0 and 1")
    if not detections:
        return ScreeningDecision(Outcome.INCONCLUSIVE, None, "no_classifier_detections")

    strongest = max(detections, key=lambda item: item.score)
    normalized = {item.label.strip().casefold() for item in detections}
    known_positive = {"juling", "strabismus"}
    known_normal = {"normal"}
    if normalized - known_positive - known_normal:
        return ScreeningDecision(Outcome.INCONCLUSIVE, strongest.score, "unknown_model_label")

    eligible = [item for item in detections if item.score >= minimum_score]
    if not eligible:
        return ScreeningDecision(
            Outcome.INCONCLUSIVE,
            strongest.score,
            "below_score_threshold",
        )

    positives = [item for item in eligible if item.label.strip().casefold() in known_positive]
    if positives:
        positive = max(positives, key=lambda item: item.score)
        return ScreeningDecision(
            Outcome.SCREENING_INDICATION,
            positive.score,
            "positive_detection",
        )

    weak_positives = [
        item for item in detections if item.label.strip().casefold() in known_positive
    ]
    if weak_positives:
        return ScreeningDecision(
            Outcome.INCONCLUSIVE,
            max(item.score for item in weak_positives),
            "weak_positive_evidence",
        )

    normal = max(eligible, key=lambda item: item.score)
    return ScreeningDecision(
        Outcome.NO_SCREENING_INDICATION,
        normal.score,
        "normal_detection",
    )
