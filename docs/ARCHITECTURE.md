# Architecture

```text
JPEG / PNG upload or camera capture
  -> bounded byte/content/pixel validation and EXIF normalization
  -> RGB uint8 image
  -> integrity-checked eye-region YOLO detector
  -> clipped union of eye boxes + 20-pixel padding
  -> integrity-checked two-label YOLO detector
  -> crop-to-original coordinate mapping
  -> conservative decision policy
  -> English UI + evidence overlay + decision trace
```

## Modules

- `image_io.py`: static-format allowlist, byte/pixel bounds, orientation, RGB conversion.
- `domain.py`: immutable detections and outcome policy independent of UI/model frameworks.
- `pipeline.py`: minimal `Predictor` protocol, crop bounds, coordinate translation, evidence trace.
- `models.py`: manifest validation, path containment, SHA-256 checks, lazy Ultralytics loading, CPU inference, RGB-to-BGR conversion, checkpoint label contract.
- `app.py`: explicit-run Streamlit surface; shared cached models are protected by an inference lock.
- `main.py`: CLI using the same core; `--verify-models` does not import the ML backend.

## Decision semantics

The classifier adapter retains detections at score 0.10 or higher so the policy can inspect weak evidence. The decision threshold is 0.50 and has not been clinically calibrated.

- `screening_indication`: at least one known positive label meets the decision threshold.
- `no_screening_indication`: at least one normal label meets the threshold and no positive or unknown label is present in the retained evidence. This does not rule out a condition.
- `inconclusive`: no eye region, invalid region, no classifier output, weak evidence, uncertain positive evidence, unexpected labels, invalid input, or unavailable inference backend.

The system never invents normal detections or a confidence of 1.0 when inference returns nothing. It no longer falls back to the whole photograph or a Haar cascade with different training assumptions. Capture quality, face count, gaze, and patient identity are not automatically validated; the UI states this boundary.

## Testing boundaries

Routine tests use deterministic predictors, synthetic image payloads, fake YOLO-shaped results, and Streamlit AppTest. They test application correctness, not medical accuracy. Real-model integration is a separate smoke gate against the two tracked checkpoint files. A black synthetic image is used only to reproduce the no-evidence regression; no accuracy figure is derived from it.
