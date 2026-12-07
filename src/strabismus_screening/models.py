"""Integrity-gated adapters for repository-controlled Ultralytics checkpoints."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from strabismus_screening.domain import Detection

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ModelIntegrityError(RuntimeError):
    """A checkpoint or its manifest does not satisfy the trust contract."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Validated manifest entry for one model checkpoint."""

    id: str
    path: Path
    sha256: str
    role: str
    task: str
    labels: dict[int, str]
    inference_confidence: float
    max_detections: int = 10


def _require_string(entry: Mapping[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ModelIntegrityError(f"manifest field {key!r} must be a non-empty string")
    return value.strip()


def _parse_spec(entry: object) -> ModelSpec:
    if not isinstance(entry, dict):
        raise ModelIntegrityError("each model entry must be an object")

    model_id = _require_string(entry, "id")
    raw_path = Path(_require_string(entry, "path"))
    if raw_path.is_absolute():
        raise ModelIntegrityError("model path must be relative to the project root")

    digest = _require_string(entry, "sha256").lower()
    if not _SHA256.fullmatch(digest):
        raise ModelIntegrityError("model checksum must be a lowercase SHA-256 digest")

    raw_labels = entry.get("labels")
    if not isinstance(raw_labels, dict) or not raw_labels:
        raise ModelIntegrityError("model labels must be a non-empty object")
    try:
        labels = {int(key): str(value).strip() for key, value in raw_labels.items()}
    except (TypeError, ValueError) as error:
        raise ModelIntegrityError("model label keys must be integer strings") from error
    if any(index < 0 or not label for index, label in labels.items()):
        raise ModelIntegrityError("model labels must contain non-negative ids and names")

    confidence = entry.get("inference_confidence")
    if not isinstance(confidence, (int, float)) or not isfinite(float(confidence)):
        raise ModelIntegrityError("inference_confidence must be a finite number")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ModelIntegrityError("inference_confidence must be between 0 and 1")

    max_detections = entry.get("max_detections", 10)
    if not isinstance(max_detections, int) or max_detections <= 0:
        raise ModelIntegrityError("max_detections must be a positive integer")

    return ModelSpec(
        id=model_id,
        path=raw_path,
        sha256=digest,
        role=_require_string(entry, "role"),
        task=_require_string(entry, "task"),
        labels=labels,
        inference_confidence=float(confidence),
        max_detections=max_detections,
    )


def load_manifest(path: Path) -> dict[str, ModelSpec]:
    """Load and validate a versioned model manifest."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelIntegrityError(f"unable to read model manifest: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ModelIntegrityError("unsupported model manifest schema")
    entries = payload.get("models")
    if not isinstance(entries, list) or not entries:
        raise ModelIntegrityError("manifest must contain at least one model")

    specs: dict[str, ModelSpec] = {}
    for entry in entries:
        spec = _parse_spec(entry)
        if spec.id in specs:
            raise ModelIntegrityError(f"duplicate model id: {spec.id}")
        specs[spec.id] = spec
    return specs


def verify_model_file(project_root: Path, spec: ModelSpec) -> Path:
    """Verify location and SHA-256 before any checkpoint deserialization."""

    root = project_root.resolve()
    candidate = (root / spec.path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ModelIntegrityError("model path resolves outside project root") from error
    if not candidate.is_file():
        raise ModelIntegrityError(f"model file is missing: {spec.path}")

    digest = hashlib.sha256()
    with candidate.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != spec.sha256:
        raise ModelIntegrityError(
            f"model checksum mismatch for {spec.path}: expected {spec.sha256}, got {actual}"
        )
    return candidate


def _default_model_loader(path: str) -> Any:
    from ultralytics.models.yolo.model import YOLO

    return YOLO(path, task="detect")


def _normalized_names(raw_names: object) -> dict[int, str]:
    if isinstance(raw_names, dict):
        try:
            return {int(key): str(value) for key, value in raw_names.items()}
        except (TypeError, ValueError) as error:
            raise ModelIntegrityError("checkpoint labels are malformed") from error
    if isinstance(raw_names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(raw_names)}
    raise ModelIntegrityError("checkpoint exposes no usable labels")


def _scalar(value: object) -> float:
    current: Any = value
    for method in ("detach", "cpu"):
        candidate = getattr(current, method, None)
        if callable(candidate):
            current = candidate()
    if hasattr(current, "item"):
        return float(current.item())
    return float(current)


def _coordinates(value: object) -> tuple[float, float, float, float]:
    current: Any = value
    for method in ("detach", "cpu"):
        candidate = getattr(current, method, None)
        if callable(candidate):
            current = candidate()
    if hasattr(current, "tolist"):
        current = current.tolist()
    values = list(current)
    if len(values) != 4:
        raise ModelIntegrityError("checkpoint returned a malformed box")
    return float(values[0]), float(values[1]), float(values[2]), float(values[3])


@dataclass(slots=True)
class UltralyticsPredictor:
    """Small Predictor adapter around an integrity-checked YOLO model."""

    model: Any
    spec: ModelSpec

    @classmethod
    def load(
        cls,
        project_root: Path,
        spec: ModelSpec,
        *,
        model_loader: Callable[[str], Any] = _default_model_loader,
    ) -> UltralyticsPredictor:
        model_path = verify_model_file(project_root, spec)
        model = model_loader(str(model_path))
        names = _normalized_names(getattr(model, "names", None))
        if names != spec.labels:
            raise ModelIntegrityError(
                f"checkpoint label mismatch for {spec.id}: expected {spec.labels}, got {names}"
            )
        return cls(model=model, spec=spec)

    def predict(self, image: np.ndarray) -> list[Detection]:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be an RGB uint8 array")

        # Ultralytics interprets NumPy arrays as BGR images.
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        results = self.model.predict(
            bgr,
            conf=self.spec.inference_confidence,
            device="cpu",
            max_det=self.spec.max_detections,
            verbose=False,
        )
        height, width = image.shape[:2]
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(_scalar(box.cls[0]))
                if class_id not in self.spec.labels:
                    raise ModelIntegrityError(f"checkpoint returned undeclared class id {class_id}")
                score = _scalar(box.conf[0])
                raw_x1, raw_y1, raw_x2, raw_y2 = _coordinates(box.xyxy[0])
                coordinates = (
                    max(0, min(width, floor(raw_x1))),
                    max(0, min(height, floor(raw_y1))),
                    max(0, min(width, ceil(raw_x2))),
                    max(0, min(height, ceil(raw_y2))),
                )
                if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                    continue
                detections.append(
                    Detection(
                        box=coordinates,
                        label=self.spec.labels[class_id],
                        score=score,
                    )
                )
        return detections
