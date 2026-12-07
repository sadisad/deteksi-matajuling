"""Framework-independent two-stage screening pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from strabismus_screening.domain import (
    Box,
    Detection,
    Outcome,
    ScreeningDecision,
    decide_screening,
)

RGBImage = NDArray[np.uint8]


class Predictor(Protocol):
    """Minimal adapter implemented by model backends and deterministic fakes."""

    def predict(self, image: RGBImage) -> list[Detection]: ...


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Decision and crop controls for the two-stage pipeline."""

    crop_padding: int = 20
    minimum_classifier_score: float = 0.50

    def __post_init__(self) -> None:
        if self.crop_padding < 0:
            raise ValueError("crop_padding must not be negative")
        if not isfinite(self.minimum_classifier_score) or not (
            0.0 <= self.minimum_classifier_score <= 1.0
        ):
            raise ValueError("minimum_classifier_score must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Pipeline evidence and conservative decision."""

    decision: ScreeningDecision
    eye_detections: tuple[Detection, ...]
    classifier_detections: tuple[Detection, ...]
    crop_box: Box | None


DEFAULT_PIPELINE_CONFIG = PipelineConfig()


def _inconclusive(reason: str) -> ScreeningDecision:
    return ScreeningDecision(Outcome.INCONCLUSIVE, None, reason)


def _validate_rgb_image(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
    ):
        raise ValueError("image must be a non-empty RGB uint8 array")


def _clip_box(box: Box, *, width: int, height: int) -> Box | None:
    x1, y1, x2, y2 = box
    clipped = (
        max(0, min(width, x1)),
        max(0, min(height, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return clipped


def _crop_box(regions: list[Box], *, width: int, height: int, padding: int) -> Box:
    return (
        max(0, min(box[0] for box in regions) - padding),
        max(0, min(box[1] for box in regions) - padding),
        min(width, max(box[2] for box in regions) + padding),
        min(height, max(box[3] for box in regions) + padding),
    )


def _translate_detection(detection: Detection, *, offset_x: int, offset_y: int) -> Detection:
    x1, y1, x2, y2 = detection.box
    return Detection(
        box=(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
        label=detection.label,
        score=detection.score,
    )


def run_pipeline(
    image: RGBImage,
    *,
    eye_detector: Predictor,
    classifier: Predictor,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> PipelineResult:
    """Run eye localization followed by conservative screening classification."""

    _validate_rgb_image(image)
    height, width = image.shape[:2]
    eye_detections = tuple(eye_detector.predict(image))
    if not eye_detections:
        return PipelineResult(_inconclusive("no_eye_regions"), (), (), None)

    valid_regions = [
        clipped
        for item in eye_detections
        if (clipped := _clip_box(item.box, width=width, height=height)) is not None
    ]
    if not valid_regions:
        return PipelineResult(
            _inconclusive("no_valid_eye_regions"),
            eye_detections,
            (),
            None,
        )

    crop_box = _crop_box(
        valid_regions,
        width=width,
        height=height,
        padding=config.crop_padding,
    )
    x1, y1, x2, y2 = crop_box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return PipelineResult(_inconclusive("empty_eye_crop"), eye_detections, (), crop_box)

    local_detections = classifier.predict(crop)
    translated = tuple(
        _translate_detection(item, offset_x=x1, offset_y=y1) for item in local_detections
    )
    decision = decide_screening(
        translated,
        minimum_score=config.minimum_classifier_score,
    )
    return PipelineResult(decision, eye_detections, translated, crop_box)
