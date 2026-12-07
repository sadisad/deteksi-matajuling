# Strabismus Screening AI

[![CI](https://github.com/sadisad/deteksi-matajuling/actions/workflows/ci.yml/badge.svg)](https://github.com/sadisad/deteksi-matajuling/actions/workflows/ci.yml)
[![CodeQL](https://github.com/sadisad/deteksi-matajuling/actions/workflows/codeql.yml/badge.svg)](https://github.com/sadisad/deteksi-matajuling/actions/workflows/codeql.yml)

An educational two-stage computer-vision prototype with explicit **inconclusive** outcomes. It connects an eye-region YOLO detector to a second two-label detector, validates image uploads, verifies checkpoint integrity, and exposes the evidence behind each decision.

> **Educational computer-vision prototype; not a medical diagnosis or a clinically validated screening tool. Do not use its results to make health decisions.**

## Why this project

The original prototype treated empty classifier output as **normal with 100% confidence**. This overhaul replaces that unsafe fallback with a testable decision policy: no evidence is inconclusive, weak positive evidence is not silently turned into a negative result, and a normal-label output never claims to rule out a condition.

The portfolio value is the engineering around existing models—not an unsupported accuracy claim:

- Framework-independent decision and inference core with deterministic predictor tests.
- Bounded JPEG/PNG decoding, EXIF normalization, and correct RGB/BGR conversion.
- SHA-256 checkpoint verification before trusted model loading; label-contract checks.
- CPU-only PyTorch dependency sources and a reproducible `uv.lock`.
- English Streamlit UI, camera/upload input, model-evidence overlay, and decision trace.
- CLI using the same pipeline, Python 3.11/3.12 CI, static checks, and CodeQL.
- Model card separating embedded training metadata from independently reproduced results.

## Run locally

The supported reference runtime is **Linux x86-64, Python 3.11–3.12**. Install [uv](https://docs.astral.sh/uv/) first. Keep sensitive face photos on a trusted local machine.

```bash
git clone https://github.com/sadisad/deteksi-matajuling.git
cd deteksi-matajuling
uv sync --frozen --extra app
uv run python main.py --verify-models
YOLO_AUTOINSTALL=false uv run streamlit run app.py
```

Open `http://127.0.0.1:8501`. Models load only after you select an image and click **Run screening prototype**. The default configuration binds to loopback and disables Streamlit usage telemetry. This is a local demo; no public deployment is included.

Inputs must be static JPEG/PNG, at most 5 MiB and 12 megapixels, at least 200 × 160 pixels. Use one front-facing subject with both eyes visible. Capture quality and face count are not automatically verified.

For a CLI result:

```bash
YOLO_AUTOINSTALL=false uv run python main.py /path/to/photo.jpg
```

For a pip-style installation, `requirements.txt` is a hashed runtime export, not an independently maintained manifest:

```bash
uv venv --python 3.12
uv pip install --torch-backend cpu --require-hashes -r requirements.txt
uv pip install --no-deps -e .
```

`uv.lock` is authoritative. The core wheel does not bundle the UI or checkpoints; clone the repository to run the complete demo. Installing both `opencv-python` and `opencv-python-headless` is unsupported because they share the `cv2` namespace. The tested runtime uses one pinned OpenCV package.

## Decision semantics

| Outcome | Meaning |
| --- | --- |
| `screening_indication` | A strabismus-associated model label meets the engineering score threshold. It is **not** confirmation of a condition. |
| `no_screening_indication` | Retained evidence contains normal-label detections above threshold and no positive/unknown label. It **does not rule out** strabismus. |
| `inconclusive` | Insufficient evidence, weak/uncertain output, unknown labels, invalid image, or unavailable backend. No diagnosis is produced. |

Scores are uncalibrated detector confidences, not probabilities of disease. The 0.50 decision threshold has not been clinically calibrated. See [architecture and policy](docs/ARCHITECTURE.md).

![Actual local UI on a synthetic blank regression image, showing an inconclusive result](docs/screenshots/inconclusive.png)

*Screenshot from the running application. The black image is a synthetic regression input, not a patient photo or an accuracy benchmark.*

## Architecture

```text
Untrusted image
  -> bounded decode and RGB normalization
  -> integrity-checked eye-region detector
  -> clipped, padded eye-region crop
  -> integrity-checked two-label detector
  -> coordinate remapping and conservative decision policy
  -> English result, evidence overlay, and trace
```

Both YOLO checkpoints are **object-detection models**. The second detector is used to derive a screening label, not as a calibrated image classifier. Original checkpoint labels remain intact and are translated only for presentation.

## What has actually been verified

| Evidence | Status |
| --- | --- |
| Application tests | 62 passing tests; core branch-aware coverage 92.08% on Python 3.12 |
| Real-checkpoint smoke | Both tracked active models load on CPU; blank input abstains; second detector runs independently |
| Browser flow | Upload → inference → inconclusive result at 390, 768, and 1440 px; invalid image rejected; no overflow or console/page errors |
| Dependency advisory scan | 92 packages queried, zero skipped, no known advisories at verification time; official CPU variants mapped to upstream releases for advisory lookup only |
| Embedded training metrics | Available in checkpoints, **not independently reproduced**; [details](docs/MODEL_CARD.md) |
| Independent end-to-end model evaluation | **Not performed**: data/annotations and patient-level splits are unavailable |
| Clinical/field validation and calibration | **Not performed** |

Local execution details are recorded in [verification evidence](docs/VERIFICATION.md). A passing smoke test verifies wiring, not medical accuracy. No sensitivity, specificity, or clinical accuracy is claimed.

## Verify the engineering

Routine tests do not load checkpoints or require the optional ML backend:

```bash
uv sync --frozen --group dev
uv run pytest --cov --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python main.py --verify-models
uv build
```

Explicit real-model smoke:

```bash
uv sync --frozen --extra app --group dev
RUN_MODEL_SMOKE=1 YOLO_AUTOINSTALL=false uv run pytest tests/test_model_smoke.py -v
```

Normal CI checks Python 3.11 and 3.12 with deterministic fakes. The separate **Model smoke** workflow is manually dispatched and installs the pinned CPU backend.

## Limitations and responsible use

Single-image gaze, pose, occlusion, reflections, lighting, camera differences, and multiple subjects can invalidate results. Training population and demographic coverage are unknown. The UI does not enforce face count or gaze quality. No model decision should delay professional assessment.

The original training notebooks, dataset versions, labels, patient-level splits, consent, and licensing evidence are missing. Embedded validation mAP is not clinical accuracy. The alternative `model_juling1.pt` is retained as historical material and is not used by the runtime.

The application does not intentionally persist photos or cache image-level results. A hosted Streamlit instance still receives uploads in server memory; this is **not browser-only inference**. See [security/privacy](SECURITY.md).

## Documentation

- [Model card](docs/MODEL_CARD.md): checkpoint identity, metadata, preprocessing, limitations.
- [Architecture](docs/ARCHITECTURE.md): data flow, outcomes, trust boundaries.
- [Provenance and licensing status](docs/PROVENANCE.md): known evidence and missing rights/data records.
- [Verification evidence](docs/VERIFICATION.md): measured engineering checks.
- [Security](SECURITY.md): upload/model/hosting boundaries and private reporting.

**Licensing status:** this repository does not assign new reuse rights to the existing code, checkpoints, or data. Ultralytics and checkpoint metadata declare AGPL-3.0 requirements; dataset rights and consent remain unverified. Review [provenance](docs/PROVENANCE.md) before reuse or redistribution.

Built by **Irsyad Dzulfikar** as an AI-engineering portfolio project. Next research gate: recover licensed data, freeze patient-level splits, evaluate the complete pipeline, and report abstention and failure cases before making stronger model claims.
