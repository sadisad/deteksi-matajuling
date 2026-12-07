# English Portfolio Overhaul Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Rebuild the existing prototype as an English, recruiter-facing, uncertainty-aware strabismus screening portfolio project without presenting it as a diagnostic or clinically validated system.

**Architecture:** Separate a framework-independent screening core from the Ultralytics adapter and Streamlit interface. Validate uploads before inference, verify tracked model checksums before trusted checkpoint loading, and return an explicit inconclusive outcome whenever evidence is insufficient. Keep model provenance, embedded training metrics, and validation limitations visible in documentation.

**Tech Stack:** Python 3.11–3.12, NumPy, Pillow, Ultralytics YOLO, Streamlit, pytest, Ruff, mypy, uv, GitHub Actions.

---

### Task 1: Decision policy

**Files:**
- Create: `src/strabismus_screening/domain.py`
- Create: `tests/test_domain.py`

**Steps:**
1. Write failing tests for positive, no-indication, low-score, unknown-label, and empty-prediction outcomes.
2. Run the focused tests and confirm failure because the package does not exist.
3. Implement immutable detection/result types and a conservative decision function.
4. Run focused and full tests.

### Task 2: Safe image ingestion

**Files:**
- Create: `src/strabismus_screening/image_io.py`
- Create: `tests/test_image_io.py`

**Steps:**
1. Write failing tests for valid PNG, invalid bytes, oversize payload, animation, tiny dimensions, and decompression limits.
2. Confirm RED.
3. Implement bounded in-memory decoding with EXIF orientation handling and JPEG/PNG allowlisting.
4. Confirm GREEN.

### Task 3: Two-stage pipeline

**Files:**
- Create: `src/strabismus_screening/pipeline.py`
- Create: `tests/test_pipeline.py`

**Steps:**
1. Write failing tests with deterministic fake detectors.
2. Cover no-eye, empty crop, no classifier result, coordinate remapping, positive, and conservative no-indication behavior.
3. Implement the pipeline without importing Streamlit or Ultralytics.
4. Confirm GREEN.

### Task 4: Trusted model adapter and manifest

**Files:**
- Create: `src/strabismus_screening/models.py`
- Create: `models/manifest.json`
- Create: `tests/test_models.py`

**Steps:**
1. Write tests for checksum acceptance, checksum rejection, missing model, and result parsing.
2. Confirm RED.
3. Implement checksum verification before loading the repository-controlled PyTorch checkpoints and lazy Ultralytics imports.
4. Run unit tests and a real local checkpoint load smoke test.

### Task 5: English Streamlit interface

**Files:**
- Replace: `app.py`
- Replace: `main.py` with a CLI delegating to the same tested pipeline
- Create: `.streamlit/config.toml`

**Steps:**
1. Build an English interface around the tested core.
2. Put the non-diagnostic limitation before upload controls.
3. Label model scores as uncalibrated and make inconclusive states actionable.
4. Start the application and verify it in a real browser at mobile and desktop widths.

### Task 6: Reproducible project and evidence

**Files:**
- Create: `pyproject.toml`
- Create: `uv.lock`
- Replace: `requirements.txt`
- Create: `README.md`
- Create: `docs/MODEL_CARD.md`
- Create: `docs/ARCHITECTURE.md`
- Create: `SECURITY.md`
- Create: `docs/PROVENANCE.md` without assigning unverified licenses
- Preserve: `models/model_juling1.pt` as an unused historical checkpoint

**Steps:**
1. Pin runtime and development dependencies.
2. Document architecture, decision semantics, checksums, embedded checkpoint metrics, data gaps, privacy, and limitations.
3. Clearly distinguish embedded training-run metrics from independent evaluation.
4. State that no clinical or field validation has been performed.

### Task 7: CI and repository presentation

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/codeql.yml`
- Create: `.github/dependabot.yml`

**Steps:**
1. Add Python 3.11/3.12 tests, lint, formatting, type checks, manifest validation, dependency review, and CodeQL.
2. Run the same gates locally.
3. Update repository name, description, and topics only after the branch is reviewed.
4. Open a PR, wait for every required check, merge normally, and confirm branch cleanup.

### Task 8: Profile pin

**Steps:**
1. Preserve the existing three pinned repositories.
2. Add LeafSentry AI through GitHub’s authenticated “Customize your pins” dialog; GitHub exposes no REST or public GraphQL mutation for profile pins.
3. Re-read `pinnedItems` through GraphQL and verify LeafSentry is present before claiming success.
4. If no authenticated web session is available, report that single blocked UI action rather than replacing another pin or claiming success.
