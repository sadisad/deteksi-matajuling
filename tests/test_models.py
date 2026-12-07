from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from strabismus_screening.models import (
    ModelIntegrityError,
    UltralyticsPredictor,
    load_manifest,
    verify_model_file,
)


def manifest_entry(path: str, digest: str) -> dict[str, Any]:
    return {
        "id": "screening_detector",
        "path": path,
        "sha256": digest,
        "role": "screening classification as object detection",
        "task": "detect",
        "labels": {"0": "Juling", "1": "Normal"},
        "inference_confidence": 0.10,
    }


def write_manifest(path: Path, entry: dict[str, Any]) -> None:
    path.write_text(json.dumps({"schema_version": 1, "models": [entry]}))


def test_load_manifest_returns_specs_by_id(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"trusted model")
    manifest = tmp_path / "manifest.json"
    write_manifest(
        manifest, manifest_entry("model.pt", hashlib.sha256(model.read_bytes()).hexdigest())
    )

    specs = load_manifest(manifest)

    assert set(specs) == {"screening_detector"}
    assert specs["screening_detector"].labels == {0: "Juling", 1: "Normal"}
    assert specs["screening_detector"].inference_confidence == pytest.approx(0.10)


def test_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    entry = manifest_entry("model.pt", "a" * 64)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "models": [entry, entry]}))

    with pytest.raises(ModelIntegrityError, match="duplicate model id"):
        load_manifest(path)


def test_verify_model_file_accepts_exact_checksum(tmp_path: Path) -> None:
    model = tmp_path / "models" / "model.pt"
    model.parent.mkdir()
    model.write_bytes(b"trusted model")
    manifest = tmp_path / "manifest.json"
    write_manifest(
        manifest,
        manifest_entry("models/model.pt", hashlib.sha256(model.read_bytes()).hexdigest()),
    )
    spec = load_manifest(manifest)["screening_detector"]

    assert verify_model_file(tmp_path, spec) == model.resolve()


def test_verify_model_file_rejects_checksum_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"tampered")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_entry("model.pt", "0" * 64))
    spec = load_manifest(manifest)["screening_detector"]

    with pytest.raises(ModelIntegrityError, match="checksum mismatch"):
        verify_model_file(tmp_path, spec)


def test_verify_model_file_rejects_path_escape(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_entry("../outside.pt", "0" * 64))
    spec = load_manifest(manifest)["screening_detector"]

    with pytest.raises(ModelIntegrityError, match="outside project root"):
        verify_model_file(tmp_path, spec)


def test_loader_is_not_called_before_checksum_validation(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"tampered")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_entry("model.pt", "0" * 64))
    spec = load_manifest(manifest)["screening_detector"]
    calls: list[str] = []

    with pytest.raises(ModelIntegrityError, match="checksum mismatch"):
        UltralyticsPredictor.load(
            tmp_path,
            spec,
            model_loader=lambda path: calls.append(path) or object(),
        )

    assert calls == []


class FakeModel:
    names = {0: "Juling", 1: "Normal"}

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, dict[str, object]]] = []

    def predict(self, image: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append((image.copy(), kwargs))
        box = SimpleNamespace(
            xyxy=np.asarray([[1.2, 2.3, 11.8, 12.9]], dtype=np.float32),
            cls=np.asarray([0.0], dtype=np.float32),
            conf=np.asarray([0.87], dtype=np.float32),
        )
        return [SimpleNamespace(boxes=[box])]


def make_verified_predictor(tmp_path: Path, fake: FakeModel) -> UltralyticsPredictor:
    model = tmp_path / "model.pt"
    model.write_bytes(b"trusted")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_entry("model.pt", hashlib.sha256(b"trusted").hexdigest()))
    spec = load_manifest(manifest)["screening_detector"]
    return UltralyticsPredictor.load(tmp_path, spec, model_loader=lambda _: fake)


def test_predict_converts_rgb_to_contiguous_bgr_and_parses_boxes(tmp_path: Path) -> None:
    fake = FakeModel()
    predictor = make_verified_predictor(tmp_path, fake)
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgb[0, 0] = [10, 20, 30]

    detections = predictor.predict(rgb)

    sent, kwargs = fake.calls[0]
    assert sent.flags.c_contiguous
    assert sent[0, 0].tolist() == [30, 20, 10]
    assert kwargs == {
        "conf": 0.10,
        "device": "cpu",
        "max_det": 10,
        "verbose": False,
    }
    assert len(detections) == 1
    assert detections[0].box == (1, 2, 12, 13)
    assert detections[0].label == "Juling"
    assert detections[0].score == pytest.approx(0.87)


def test_load_rejects_checkpoint_label_mismatch(tmp_path: Path) -> None:
    fake = FakeModel()
    fake.names = {0: "Unexpected"}
    model = tmp_path / "model.pt"
    model.write_bytes(b"trusted")
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_entry("model.pt", hashlib.sha256(b"trusted").hexdigest()))
    spec = load_manifest(manifest)["screening_detector"]

    with pytest.raises(ModelIntegrityError, match="label mismatch"):
        UltralyticsPredictor.load(tmp_path, spec, model_loader=lambda _: fake)


def test_load_manifest_rejects_invalid_digest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest_entry("model.pt", "not-a-sha256"))

    with pytest.raises(ModelIntegrityError, match="SHA-256"):
        load_manifest(path)


@pytest.mark.parametrize(
    "payload", [{}, {"schema_version": 2, "models": []}, {"schema_version": 1, "models": []}]
)
def test_manifest_rejects_missing_or_unsupported_schema(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ModelIntegrityError):
        load_manifest(path)


def test_manifest_read_error_is_integrity_error(tmp_path: Path) -> None:
    with pytest.raises(ModelIntegrityError, match="unable to read"):
        load_manifest(tmp_path / "absent.json")


@pytest.mark.parametrize(
    "update",
    [
        {"id": ""},
        {"path": "/tmp/model.pt"},
        {"labels": {}},
        {"labels": {"x": "Bad"}},
        {"labels": {"-1": "Bad"}},
        {"inference_confidence": "bad"},
        {"inference_confidence": float("nan")},
        {"inference_confidence": 1.1},
        {"max_detections": 0},
    ],
)
def test_manifest_rejects_malformed_fields(tmp_path: Path, update: dict[str, object]) -> None:
    entry = manifest_entry("model.pt", "a" * 64)
    entry.update(update)
    path = tmp_path / "manifest.json"
    write_manifest(path, entry)
    with pytest.raises(ModelIntegrityError):
        load_manifest(path)


def test_missing_checkpoint_is_integrity_error(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest_entry("absent.pt", "0" * 64))
    with pytest.raises(ModelIntegrityError, match="missing"):
        verify_model_file(tmp_path, load_manifest(path)["screening_detector"])


def test_predict_rejects_invalid_image(tmp_path: Path) -> None:
    predictor = make_verified_predictor(tmp_path, FakeModel())
    with pytest.raises(ValueError, match="RGB uint8"):
        predictor.predict(np.zeros((20, 30), dtype=np.uint8))


def test_predict_handles_no_boxes(tmp_path: Path) -> None:
    class EmptyModel(FakeModel):
        def predict(self, image: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
            return [SimpleNamespace(boxes=None)]

    predictor = make_verified_predictor(tmp_path, EmptyModel())
    assert predictor.predict(np.zeros((20, 30, 3), dtype=np.uint8)) == []


def test_predict_rejects_undeclared_class(tmp_path: Path) -> None:
    class BadModel(FakeModel):
        def predict(self, image: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
            result = super().predict(image, **kwargs)
            result[0].boxes[0].cls = np.asarray([99])
            return result

    predictor = make_verified_predictor(tmp_path, BadModel())
    with pytest.raises(ModelIntegrityError, match="undeclared class"):
        predictor.predict(np.zeros((20, 30, 3), dtype=np.uint8))
