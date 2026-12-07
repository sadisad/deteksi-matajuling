"""English interface for the educational screening prototype."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageDraw

from strabismus_screening.domain import Outcome
from strabismus_screening.image_io import ImageValidationError, decode_image
from strabismus_screening.models import UltralyticsPredictor, load_manifest
from strabismus_screening.pipeline import PipelineResult, run_pipeline

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
DISCLAIMER = (
    "Educational computer-vision prototype; not a medical diagnosis or a clinically "
    "validated screening tool. Do not use its results to make health decisions."
)

st.set_page_config(
    page_title="Strabismus Screening AI",
    page_icon="👁️",
    layout="centered",
)


@st.cache_resource
def load_models() -> tuple[UltralyticsPredictor, UltralyticsPredictor, Lock]:
    """Load trusted checkpoints only after the user explicitly starts inference."""
    manifest = load_manifest(ROOT / "models" / "manifest.json")
    detector = UltralyticsPredictor.load(ROOT, manifest["eye_detector"])
    classifier = UltralyticsPredictor.load(ROOT, manifest["screening_detector"])
    # Cached YOLO models are shared across Streamlit sessions, so serialize inference.
    return detector, classifier, Lock()


def annotated_image(rgb: Image.Image, result: PipelineResult) -> Image.Image:
    """Visualize model evidence without relabeling it as a diagnosis."""
    annotated = rgb.copy()
    draw = ImageDraw.Draw(annotated)
    if result.crop_box:
        draw.rectangle(result.crop_box, outline="#f0ad4e", width=3)
    for item in result.classifier_detections:
        positive = item.label.casefold() in {"juling", "strabismus"}
        label = "Strabismus label" if positive else "Normal label"
        if item.label.casefold() not in {"juling", "strabismus", "normal"}:
            label = "Unknown label"
        color = "#d35454" if positive else "#4682b4"
        draw.rectangle(item.box, outline=color, width=3)
        x, y, _, _ = item.box
        draw.text((x, max(0, y - 14)), f"{label}: {item.score:.2f}", fill=color)
    return annotated


def show_result(result: PipelineResult) -> None:
    decision = result.decision
    if decision.outcome is Outcome.SCREENING_INDICATION:
        st.error("Screening indication — model detected a strabismus-associated label.")
        st.write("This is an experimental model output, not confirmation of a condition.")
    elif decision.outcome is Outcome.NO_SCREENING_INDICATION:
        st.info(
            "No screening indication — model returned only its normal label above the threshold."
        )
        st.write("This does not rule out strabismus or any other eye condition.")
    else:
        st.warning("Inconclusive — this image did not provide sufficient model evidence.")
        st.write(
            "Use one front-facing subject with both eyes visible and good lighting. "
            "The prototype may still be unable to interpret a suitable photograph."
        )
    if decision.score is not None:
        st.metric("Uncalibrated model score", f"{decision.score:.2f}")
    st.caption("A model score is not a probability that a person has or does not have strabismus.")
    st.caption(
        "If you have concerns about eye alignment, "
        "seek an assessment from an eye-care professional."
    )
    with st.expander("Decision trace"):
        st.json(
            {
                "outcome": decision.outcome.value,
                "reason": decision.reason,
                "score": decision.score,
                "decision_threshold": 0.50,
                "eye_region_count": len(result.eye_detections),
                "screening_detection_count": len(result.classifier_detections),
                "crop_box": result.crop_box,
            }
        )


st.title("Strabismus Screening AI")
st.caption("Two-stage computer vision · CPU inference · Explicit inconclusive outcomes")
st.warning(DISCLAIMER)
st.write(
    "Explore how an eye-region detector and a second YOLO detector can be connected "
    "to a conservative decision policy. This portfolio demonstrates inference engineering, "
    "not medical effectiveness."
)

with st.expander("Before you start", expanded=True):
    st.write(
        "Use a static JPEG or PNG with one front-facing subject, both eyes visible, and "
        "even lighting. Maximum file size: 5 MiB; maximum resolution: 12 megapixels. "
        "Minimum dimensions: 200 × 160 pixels."
    )
    st.caption(
        "Run locally for sensitive images. A hosted instance receives the photo on its server. "
        "The application does not intentionally save photos, cache image results, "
        "or use them for training."
    )

source = st.radio("Image source", ("Upload image", "Camera"), horizontal=True)
if source == "Upload image":
    upload = st.file_uploader("Choose a face photo", type=["jpg", "jpeg", "png"])
else:
    upload = st.camera_input("Take a front-facing photo")

if st.button("Run screening prototype", type="primary", disabled=upload is None):
    assert upload is not None
    try:
        decoded = decode_image(upload.getvalue())
    except ImageValidationError as error:
        st.error(f"Image rejected: {error}")
    else:
        original = Image.fromarray(decoded.rgb)
        st.image(original, caption="Submitted image", width="stretch")
        try:
            with st.spinner("Verifying checkpoints and running CPU inference…"):
                detector, classifier, inference_lock = load_models()
                with inference_lock:
                    result = run_pipeline(
                        decoded.rgb,
                        eye_detector=detector,
                        classifier=classifier,
                    )
        except Exception:
            # Do not include submitted images or model exception details in public errors.
            LOGGER.error("screening inference unavailable")
            st.warning("Inconclusive — the inference backend is unavailable.")
            st.caption("No result was produced. Check the local installation and model manifest.")
        else:
            show_result(result)
            st.image(
                annotated_image(original, result),
                caption=(
                    "Model evidence: amber outline is the eye-region crop; "
                    "labels are not diagnoses."
                ),
                width="stretch",
            )

st.divider()
with st.expander("Model evidence and limitations"):
    st.write(
        "The two tracked checkpoints are verified by SHA-256 before loading. Their original "
        "labels are mapped to English in the interface. The training datasets, annotations, "
        "patient-level splits, and consent records are not included, so embedded validation "
        "metrics have not been independently reproduced."
    )
    st.write(
        "The 0.50 decision threshold is an engineering default, not a calibrated clinical "
        "cutoff. Single-image gaze, pose, reflections, occlusions, and multiple subjects can "
        "invalidate results. Face count and capture quality are not automatically verified."
    )
    st.page_link(
        "https://github.com/sadisad/deteksi-matajuling/blob/main/docs/MODEL_CARD.md",
        label="Read the model card",
    )
st.caption("Built by Irsyad Dzulfikar · Educational use only")
