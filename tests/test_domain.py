from __future__ import annotations

import pytest

from strabismus_screening.domain import Detection, Outcome, decide_screening


def detection(label: str, score: float) -> Detection:
    return Detection(box=(10, 20, 50, 60), label=label, score=score)


def test_positive_detection_produces_screening_indication() -> None:
    decision = decide_screening(
        [detection("Normal", 0.92), detection("Juling", 0.81)],
        minimum_score=0.50,
    )

    assert decision.outcome is Outcome.SCREENING_INDICATION
    assert decision.score == pytest.approx(0.81)
    assert decision.reason == "positive_detection"


def test_high_confidence_normal_detection_produces_no_indication() -> None:
    decision = decide_screening([detection("Normal", 0.88)], minimum_score=0.50)

    assert decision.outcome is Outcome.NO_SCREENING_INDICATION
    assert decision.score == pytest.approx(0.88)
    assert decision.reason == "normal_detection"


def test_empty_classifier_output_is_inconclusive_not_normal() -> None:
    decision = decide_screening([], minimum_score=0.50)

    assert decision.outcome is Outcome.INCONCLUSIVE
    assert decision.score is None
    assert decision.reason == "no_classifier_detections"


def test_low_score_output_is_inconclusive() -> None:
    decision = decide_screening([detection("Normal", 0.49)], minimum_score=0.50)

    assert decision.outcome is Outcome.INCONCLUSIVE
    assert decision.score == pytest.approx(0.49)
    assert decision.reason == "below_score_threshold"


def test_unknown_checkpoint_label_fails_closed() -> None:
    decision = decide_screening([detection("Unexpected", 0.99)], minimum_score=0.50)

    assert decision.outcome is Outcome.INCONCLUSIVE
    assert decision.score == pytest.approx(0.99)
    assert decision.reason == "unknown_model_label"


def test_detection_rejects_invalid_score() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        detection("Normal", 1.01)


def test_detection_rejects_invalid_box() -> None:
    with pytest.raises(ValueError, match="positive area"):
        Detection(box=(10, 10, 10, 20), label="Normal", score=0.8)


def test_minimum_score_must_be_a_probability() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        decide_screening([detection("Normal", 0.9)], minimum_score=-0.1)
