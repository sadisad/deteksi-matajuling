# Model card: Strabismus Screening AI

## Intended use

An educational computer-vision portfolio prototype connecting two object detectors to an explicit uncertainty policy. Intended users are developers reviewing architecture, inference, testing, and evidence handling. It is not a medical diagnosis, a clinically validated screening tool, or a substitute for an eye-care professional.

Do not use it for treatment, referral prioritization, clearance, or deciding whether a person needs care. “No screening indication” does not rule out strabismus.

## Checkpoints

| Artifact | Role | Original labels | Embedded architecture | Runtime |
| --- | --- | --- | --- | --- |
| `model_mata.pt` | Eye-region localization | `0: Eyes` | YOLOv8n, `task=detect` | Active |
| `model_juling.pt` | Two-label detection in eye crop | `0: Juling`, `1: Normal` | YOLOv8n, `task=detect` | Active |
| `model_juling1.pt` | Alternate training run | `0: Juling`, `1: Normal` | YOLOv8n, `task=detect` | Historical, unused |

Both stages are object detectors. The application uses the second detector's labels for a screening decision; it is not a softmax image-classification model. `Juling` is translated as “strabismus-associated label” in the interface. Original checkpoint bytes and class ordering are preserved.

## Artifact identity

| Artifact | SHA-256 |
| --- | --- |
| `model_mata.pt` | `bc1034380377584e3bd371fde166d957fcd780bc0e907ad8369f930cdc6f34bc` |
| `model_juling.pt` | `a86def0652931f5306393ed01abbabc69b3152b2d3e435c33f05072d104e74ed` |
| `model_juling1.pt` | `243483011be8f35ec4b77a79e0e05d24181bea08ff6e19e88d0f6e7ae075211d` |

The active digests are enforced before checkpoint loading. Digests establish integrity, not safe serialization, training rights, or model quality.

## Embedded training metadata — not independently reproduced

The following values were read from the existing checkpoint metadata. They are training-run records only; the underlying data, annotations, sample counts, and splits are unavailable. They must not be called clinical accuracy, independent test-set results, or patient-level sensitivity/specificity.

| Artifact | Metadata date | Training Ultralytics | Epochs configured | Precision(B) | Recall(B) | mAP50(B) | mAP50–95(B) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `model_mata.pt` | 2026-04-27 | 8.4.41 | 20 | 0.99804 | 0.99186 | 0.99489 | 0.71462 |
| `model_juling.pt` | 2026-04-29 | 8.3.40 | 100 | 0.87088 | 0.93574 | 0.93205 | 0.72928 |
| `model_juling1.pt` | 2026-04-28 | 8.3.40 | 100 | 0.94320 | 0.93371 | 0.98486 | 0.75098 |

All records specify `imgsz=640`, `batch=16`, `seed=0`, and `deterministic=True`. The exported checkpoints have `epoch=-1`; configured epoch counts do not prove that all epochs completed. Dataset paths point to Colab directories and do not identify reproducible public dataset versions.

## Preprocessing and decision policy

1. Accept one static JPEG/PNG; validate bytes, dimensions, decoded pixels, and frame count.
2. Normalize EXIF orientation and convert to RGB.
3. Convert NumPy RGB to contiguous BGR at the Ultralytics boundary; use CPU.
4. Localize eye regions at detector confidence 0.15, up to four retained detections.
5. Clip boxes and crop their union with 20 pixels of padding.
6. Retain second-stage detections at score 0.10; inspect them with a 0.50 decision threshold.
7. Positive evidence above threshold gives `screening_indication`; normal evidence with no positive/unknown retained evidence gives `no_screening_indication`. Otherwise return `inconclusive`.

The thresholds are engineering defaults. Scores are not calibrated probabilities and are not directly comparable to medical risk. Model NMS and score filtering still affect retained evidence; abstention cannot guarantee that missed positive findings are detected.

## Validation status

- Unit/integration-style tests verify input handling, policy, crop translation, integrity gates, lazy loading, and English UI.
- A local real-model smoke verifies both checkpoints load and a synthetic blank image produces an inconclusive result.
- No independent held-out evaluation of this pipeline has been performed.
- No clinical or field validation, calibration fitting, subgroup analysis, or false-negative study has been performed.

## Risks and limitations

Single photos cannot provide a clinical eye-alignment examination. Gaze direction, head rotation, age, camera/lighting, occlusion, glasses, reflections, and multiple subjects can distort predictions. The prototype does not verify face count, identity, gaze, or capture quality. Model training population and demographic coverage are unknown. End-to-end crop distribution may differ from the original detector training data.

The original notebook, patient-level split, dataset rights, and consent evidence must be recovered before meaningful evaluation or wider reuse. See [provenance](PROVENANCE.md) and [security/privacy](../SECURITY.md).

## Next evidence gate

Recover licensed/consented data and annotations; freeze patient-level train/validation/test splits; evaluate the complete two-stage pipeline; report confusion matrix, sensitivity, specificity, abstention coverage, confidence intervals, failure cases, and demographic/device/lighting slices. Compare against a baseline, fit thresholds on validation only, and obtain appropriate clinical/ethical review before proposing a health-use study.
