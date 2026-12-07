import pytest

from strabismus_screening.domain import Detection, Outcome, decide_screening


def test_weak_positive_evidence_does_not_become_a_reassuring_negative() -> None:
    decision = decide_screening(
        [Detection((1, 1, 20, 20), "Normal", 0.95), Detection((2, 2, 25, 25), "Juling", 0.49)],
        minimum_score=0.50,
    )
    assert decision.outcome is Outcome.INCONCLUSIVE
    assert decision.reason == "weak_positive_evidence"
    assert decision.score == pytest.approx(0.49)


def test_unknown_label_even_below_threshold_fails_closed() -> None:
    decision = decide_screening(
        [Detection((1, 1, 20, 20), "Normal", 0.95), Detection((2, 2, 25, 25), "Other", 0.10)],
        minimum_score=0.50,
    )
    assert decision.outcome is Outcome.INCONCLUSIVE
    assert decision.reason == "unknown_model_label"
