"""Bounded image decoding for untrusted uploads."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Capture before lazy ML imports can monkeypatch Pillow with plugin auto-install.
_PILLOW_OPEN = Image.open


@dataclass(frozen=True, slots=True)
class ImageLimits:
    """Resource and quality limits applied before inference."""

    max_bytes: int = 5 * 1024 * 1024
    max_pixels: int = 12_000_000
    min_width: int = 200
    min_height: int = 160

    def __post_init__(self) -> None:
        values = (self.max_bytes, self.max_pixels, self.min_width, self.min_height)
        if any(value <= 0 for value in values):
            raise ValueError("all image limits must be positive")


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """A validated static image in RGB channel order."""

    rgb: np.ndarray
    format: str
    width: int
    height: int


DEFAULT_IMAGE_LIMITS = ImageLimits()


class ImageValidationError(ValueError):
    """Expected rejection of an unsafe or unsuitable upload."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def decode_image(
    payload: bytes,
    *,
    limits: ImageLimits = DEFAULT_IMAGE_LIMITS,
) -> DecodedImage:
    """Decode one static JPEG or PNG while enforcing byte and pixel bounds."""

    if len(payload) > limits.max_bytes:
        raise ImageValidationError("payload_too_large", "Image file exceeds the upload limit.")
    if not payload:
        raise ImageValidationError("invalid_image", "Image file is empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with _PILLOW_OPEN(BytesIO(payload), formats=("JPEG", "PNG", "WEBP", "GIF")) as source:
                image_format = (source.format or "").upper()
                if image_format not in {"JPEG", "PNG"}:
                    raise ImageValidationError(
                        "unsupported_format",
                        "Only static JPEG and PNG images are supported.",
                    )
                if getattr(source, "n_frames", 1) != 1:
                    raise ImageValidationError(
                        "animated_image",
                        "Animated or multi-frame images are not supported.",
                    )
                width, height = source.size
                if width * height > limits.max_pixels:
                    raise ImageValidationError(
                        "image_too_large",
                        "Decoded image exceeds the pixel limit.",
                    )
                source.load()
                normalized = ImageOps.exif_transpose(source).convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ImageValidationError("invalid_image", "File is not a valid image.") from error
    except Image.DecompressionBombWarning as error:
        raise ImageValidationError(
            "image_too_large", "Decoded image exceeds the pixel limit."
        ) from error

    width, height = normalized.size
    if width < limits.min_width or height < limits.min_height:
        raise ImageValidationError(
            "image_too_small",
            "Image dimensions are too small for this prototype.",
        )
    if width * height > limits.max_pixels:
        raise ImageValidationError("image_too_large", "Decoded image exceeds the pixel limit.")

    rgb = np.asarray(normalized, dtype=np.uint8).copy()
    rgb.setflags(write=False)
    return DecodedImage(rgb=rgb, format=image_format, width=width, height=height)
