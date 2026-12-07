"""Command-line access to the same screening core used by Streamlit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from strabismus_screening.image_io import DEFAULT_IMAGE_LIMITS, decode_image
from strabismus_screening.models import UltralyticsPredictor, load_manifest, verify_model_file
from strabismus_screening.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Educational screening prototype; not a diagnosis."
    )
    parser.add_argument("image", nargs="?", type=Path, help="Local static JPEG or PNG image")
    parser.add_argument(
        "--verify-models",
        action="store_true",
        help="Verify checkpoint checksums without loading the ML backend",
    )
    args = parser.parse_args()
    if not args.verify_models and args.image is None:
        parser.error("provide an image path or --verify-models")
    try:
        specs = load_manifest(ROOT / "models" / "manifest.json")
        if args.verify_models:
            for spec in specs.values():
                verify_model_file(ROOT, spec)
            print(
                json.dumps(
                    {
                        "status": "verified",
                        "models": [
                            {"id": spec.id, "sha256": spec.sha256} for spec in specs.values()
                        ],
                    }
                )
            )
            return 0
        with args.image.open("rb") as image_file:
            payload = image_file.read(DEFAULT_IMAGE_LIMITS.max_bytes + 1)
        decoded = decode_image(payload)
        result = run_pipeline(
            decoded.rgb,
            eye_detector=UltralyticsPredictor.load(ROOT, specs["eye_detector"]),
            classifier=UltralyticsPredictor.load(ROOT, specs["screening_detector"]),
        )
        print(
            json.dumps(
                {
                    "outcome": result.decision.outcome.value,
                    "reason": result.decision.reason,
                    "score": result.decision.score,
                    "eye_region_count": len(result.eye_detections),
                    "crop_box": result.crop_box,
                    "disclaimer": "Educational prototype; not a medical diagnosis.",
                }
            )
        )
        return 0
    except Exception:
        print(
            json.dumps(
                {
                    "outcome": "inconclusive",
                    "reason": "input_or_backend_unavailable",
                    "score": None,
                }
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
