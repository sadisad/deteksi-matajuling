import os
from pathlib import Path

import numpy as np
import pytest

from strabismus_screening.domain import Outcome
from strabismus_screening.models import UltralyticsPredictor, load_manifest
from strabismus_screening.pipeline import run_pipeline


@pytest.mark.model
@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_SMOKE") != "1", reason="explicit real-model smoke gate"
)
def test_real_checkpoints_load_and_blank_image_is_inconclusive() -> None:
    root = Path(__file__).parents[1]
    specs = load_manifest(root / "models/manifest.json")
    detector = UltralyticsPredictor.load(root, specs["eye_detector"])
    classifier = UltralyticsPredictor.load(root, specs["screening_detector"])
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = run_pipeline(blank, eye_detector=detector, classifier=classifier)
    assert result.decision.outcome is Outcome.INCONCLUSIVE
    assert result.decision.reason == "no_eye_regions"
    assert result.decision.score is None
    # Exercise the second real detector independently even when the first abstains.
    assert classifier.predict(blank) == []
