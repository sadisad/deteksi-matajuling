# Engineering verification

Recorded on 4 October 2026 against the English portfolio-overhaul source. These are engineering checks, not an independent medical/model benchmark.

## Reference environment

- Linux x86-64; Python 3.12.3.
- NumPy 2.3.5, Pillow 12.3.0, Streamlit 1.65.0.
- Ultralytics 8.4.172; OpenCV 4.13.0.92.
- PyTorch 2.13.0+cpu and torchvision 0.28.0+cpu from the official CPU index.
- Runtime and development packages resolved by `uv.lock`.

## Executed gates

| Command / probe | Observed result |
| --- | --- |
| `uv run pytest --cov --cov-report=term-missing` | 62 passed; one opt-in model test skipped; branch-aware core coverage 92.08% |
| `uv run ruff check .` and `uv run ruff format --check .` | Passed |
| `uv run mypy` | Strict check passed for five source files |
| `uv run python main.py --verify-models` | Two active checkpoints matched manifest SHA-256 digests |
| `uv lock --check` and `uv build` | Passed; wheel and source distribution built |
| `RUN_MODEL_SMOKE=1 YOLO_AUTOINSTALL=false uv run pytest tests/test_model_smoke.py -v` | One real-model integration test passed; both checkpoints loaded and executed |
| Real CLI on a synthetic blank PNG | `inconclusive`, `no_eye_regions`, null score |
| Browser input → real CPU inference at 390 / 768 / 1440 px | HTTP 200, inconclusive result, no document overflow, no page/console errors |
| Invalid image after model initialization | Safely rejected; no plugin auto-install or traceback exposed |
| Full dependency advisory lookup | 92 dependencies, zero skipped, no known advisories returned at scan time |

The browser screenshot in `screenshots/inconclusive.png` was captured from the running local app with a synthetic black image. It contains no patient/identity photograph. Browser tests also checked the visible non-diagnostic warning and disabled run button before upload.

The decoder regression specifically exercises the backend's Pillow monkeypatch boundary: after model initialization, malformed input must still use the original bounded Pillow decoder rather than attempt optional plugin installation.

## Audit scope

The dependency scan used a frozen export of the full runtime plus development graph, with `pip-audit --no-deps --disable-pip` and JSON validation requiring package names, versions, explicit advisory lists, zero skips, and zero returned advisories. Only the official `torch==2.13.0+cpu` and `torchvision==0.28.0+cpu` entries were mapped to their upstream base releases in a separate advisory-input copy. Installation hashes and lockfile sources were not changed.

This is an advisory query, not proof that CPU binaries or future package versions are vulnerability-free. Re-run audits and real inference after dependency changes.

## Evidence limits

- Synthetic fixtures prove wiring and failure handling, not sensitivity, specificity, calibration, or representative accuracy.
- Coverage applies to `src/strabismus_screening`, not all UI/CLI branches. The UI and CLI have separate smoke/behavior tests.
- No public hosting, container deployment, clinical evaluation, patient-level held-out benchmark, or demographic fairness validation is included.
- Dataset rights, consent, and training provenance remain unresolved; see `MODEL_CARD.md` and `PROVENANCE.md`.

## Reproduction

Run the commands in the root README. Routine CI covers Python 3.11 and 3.12 without loading the optional model backend. The manually dispatched Model smoke workflow loads the tracked checkpoints on CPU. Current GitHub workflow results are authoritative for the published commit; this local record is not a substitute for checking them.
