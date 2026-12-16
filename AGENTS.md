# AGENTS.md — deteksi-matajuling

Educational two-stage YOLO eye-screening prototype (eye detection -> strabismus screening classification). Not a medical device.

## Safety & decision-policy invariants

- **Fail-closed abstention**: missing face/eye detections, empty classifier output, or weak positive evidence must yield an explicit `inconclusive` abstention — never turn empty output into `normal` or claim to rule out a condition.
- **Checkpoint integrity**: verify SHA-256 digests via `--verify-models` before loading weights and keep label-contract checks intact. Keep embedded upstream training metadata separate from independently reproduced evaluation results in docs.
- **Local demo defaults**: bind Streamlit to loopback (`127.0.0.1`) with usage telemetry disabled and lazy model loading behind user action.

## Dependency & lockfile rules

- `uv.lock` is authoritative; re-export `requirements.txt` from `uv.lock` whenever dependencies change so both stay hash-locked and zero-CVE.
- **Keep `+cpu` PyTorch wheels**: `pyproject.toml` pins `torch==...+cpu` and `torchvision==...+cpu` from the `pytorch-cpu` index. Reject or manually fix Dependabot PRs that strip the `+cpu` suffix or modify `pyproject.toml`/`requirements.txt` without updating `uv.lock`.
- **Single OpenCV package**: never install both `opencv-python` and `opencv-python-headless` together (shared `cv2` namespace conflict).

## Verification

Ensure `pytest`, `ruff`, `mypy`, and `.github/workflows/ci.yml` + `codeql.yml` pass across Python 3.11 and 3.12 before merging without `--admin`.
