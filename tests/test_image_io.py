from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from strabismus_screening.image_io import (
    ImageLimits,
    ImageValidationError,
    decode_image,
)


def encoded_image(
    *,
    image_format: str = "PNG",
    size: tuple[int, int] = (320, 240),
    frames: int = 1,
) -> bytes:
    images = [Image.new("RGB", size, (index * 40, 80, 120)) for index in range(frames)]
    output = BytesIO()
    images[0].save(
        output,
        format=image_format,
        save_all=frames > 1,
        append_images=images[1:],
        duration=100,
        loop=0,
    )
    return output.getvalue()


def test_decodes_static_png_as_rgb_array() -> None:
    decoded = decode_image(encoded_image())

    assert decoded.format == "PNG"
    assert decoded.width == 320
    assert decoded.height == 240
    assert decoded.rgb.shape == (240, 320, 3)
    assert decoded.rgb.dtype == np.uint8


def test_applies_exif_orientation_before_returning_dimensions() -> None:
    image = Image.new("RGB", (320, 200), (10, 20, 30))
    exif = Image.Exif()
    exif[274] = 6
    output = BytesIO()
    image.save(output, format="JPEG", exif=exif)

    decoded = decode_image(output.getvalue())

    assert (decoded.width, decoded.height) == (200, 320)
    assert decoded.rgb.shape == (320, 200, 3)


def test_rejects_payload_above_byte_limit_before_decode() -> None:
    limits = ImageLimits(max_bytes=8)

    with pytest.raises(ImageValidationError) as error:
        decode_image(b"not-an-image", limits=limits)

    assert error.value.code == "payload_too_large"


def test_rejects_invalid_image_bytes() -> None:
    with pytest.raises(ImageValidationError) as error:
        decode_image(b"not-an-image")

    assert error.value.code == "invalid_image"


def test_rejects_unsupported_image_format() -> None:
    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded_image(image_format="WEBP"))

    assert error.value.code == "unsupported_format"


def test_rejects_animated_png() -> None:
    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded_image(frames=2))

    assert error.value.code == "animated_image"


def test_rejects_images_below_minimum_dimensions() -> None:
    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded_image(size=(100, 100)))

    assert error.value.code == "image_too_small"


def test_rejects_images_above_pixel_limit() -> None:
    limits = ImageLimits(max_pixels=50_000)

    with pytest.raises(ImageValidationError) as error:
        decode_image(encoded_image(size=(320, 240)), limits=limits)

    assert error.value.code == "image_too_large"


def test_limits_reject_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="positive"):
        ImageLimits(max_bytes=0)


def test_decoder_uses_original_pillow_after_backend_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsafe_open(*args: object, **kwargs: object) -> None:
        raise ModuleNotFoundError("simulated backend plugin auto-install path")

    monkeypatch.setattr(Image, "open", unsafe_open)
    with pytest.raises(ImageValidationError) as error:
        decode_image(b"invalid image after model load")
    assert error.value.code == "invalid_image"
