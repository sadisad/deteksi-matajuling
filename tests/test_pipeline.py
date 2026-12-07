from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from strabismus_screening.domain import Detection, Outcome
from strabismus_screening.pipeline import PipelineConfig, run_pipeline


@dataclass
class FakePredictor:
    detections: list[Detection]
    calls: list[np.ndarray] = field(default_factory=list)

    def predict(self, image: np.ndarray) -> list[Detection]:
        self.calls.append(image.copy())
        return self.detections


def image(width: int = 200, height: int = 120) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def detection(
    label: str,
    score: float,
    box: tuple[int, int, int, int],
) -> Detection:
    return Detection(box=box, label=label, score=score)


def test_no_eye_detection_is_inconclusive_and_skips_classifier() -> None:
    eye_detector = FakePredictor([])
    classifier = FakePredictor([detection("Normal", 0.99, (1, 1, 10, 10))])

    result = run_pipeline(image(), eye_detector=eye_detector, classifier=classifier)

    assert result.decision.outcome is Outcome.INCONCLUSIVE
    assert result.decision.reason == "no_eye_regions"
    assert result.crop_box is None
    assert classifier.calls == []


def test_classifier_boxes_are_remapped_to_original_image() -> None:
    eye_detector = FakePredictor(
        [
            detection("Eyes", 0.90, (40, 30, 70, 60)),
            detection("Eyes", 0.88, (100, 32, 130, 62)),
        ]
    )
    classifier = FakePredictor([detection("Juling", 0.82, (5, 6, 25, 26))])
    config = PipelineConfig(crop_padding=10, minimum_classifier_score=0.50)

    result = run_pipeline(
        image(),
        eye_detector=eye_detector,
        classifier=classifier,
        config=config,
    )

    assert result.crop_box == (30, 20, 140, 72)
    assert classifier.calls[0].shape == (52, 110, 3)
    assert result.classifier_detections == (detection("Juling", 0.82, (35, 26, 55, 46)),)
    assert result.decision.outcome is Outcome.SCREENING_INDICATION


def test_normal_detection_produces_no_screening_indication() -> None:
    eye_detector = FakePredictor([detection("Eyes", 0.91, (50, 30, 120, 70))])
    classifier = FakePredictor([detection("Normal", 0.87, (5, 5, 30, 25))])

    result = run_pipeline(image(), eye_detector=eye_detector, classifier=classifier)

    assert result.decision.outcome is Outcome.NO_SCREENING_INDICATION
    assert result.decision.score == pytest.approx(0.87)


def test_empty_classifier_output_is_inconclusive() -> None:
    eye_detector = FakePredictor([detection("Eyes", 0.91, (50, 30, 120, 70))])
    classifier = FakePredictor([])

    result = run_pipeline(image(), eye_detector=eye_detector, classifier=classifier)

    assert result.decision.outcome is Outcome.INCONCLUSIVE
    assert result.decision.reason == "no_classifier_detections"


def test_low_classifier_score_is_inconclusive() -> None:
    eye_detector = FakePredictor([detection("Eyes", 0.91, (50, 30, 120, 70))])
    classifier = FakePredictor([detection("Normal", 0.49, (5, 5, 30, 25))])

    result = run_pipeline(image(), eye_detector=eye_detector, classifier=classifier)

    assert result.decision.outcome is Outcome.INCONCLUSIVE
    assert result.decision.reason == "below_score_threshold"


def test_crop_padding_is_clipped_to_image_bounds() -> None:
    eye_detector = FakePredictor([detection("Eyes", 0.91, (2, 3, 198, 118))])
    classifier = FakePredictor([detection("Normal", 0.90, (1, 1, 20, 20))])

    result = run_pipeline(
        image(),
        eye_detector=eye_detector,
        classifier=classifier,
        config=PipelineConfig(crop_padding=20),
    )

    assert result.crop_box == (0, 0, 200, 120)
    assert classifier.calls[0].shape == (120, 200, 3)


def test_eye_regions_outside_image_are_inconclusive() -> None:
    eye_detector = FakePredictor([detection("Eyes", 0.91, (250, 200, 300, 250))])
    classifier = FakePredictor([])

    result = run_pipeline(image(), eye_detector=eye_detector, classifier=classifier)

    assert result.decision.outcome is Outcome.INCONCLUSIVE
    assert result.decision.reason == "no_valid_eye_regions"
    assert classifier.calls == []


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((120, 200), dtype=np.uint8),
        np.zeros((120, 200, 4), dtype=np.uint8),
        np.zeros((120, 200, 3), dtype=np.float32),
        np.zeros((0, 200, 3), dtype=np.uint8),
    ],
)
def test_rejects_invalid_image_arrays(invalid: np.ndarray) -> None:
    with pytest.raises(ValueError, match="RGB uint8"):
        run_pipeline(invalid, eye_detector=FakePredictor([]), classifier=FakePredictor([]))


def test_config_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        PipelineConfig(minimum_classifier_score=1.1)
