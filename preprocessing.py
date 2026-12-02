from io import BytesIO
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps


def _to_uint8(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = np.nan_to_num(array)
        if array.max(initial=0) <= 1.0:
            array *= 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def pil_to_model_input(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Convert an uploaded or drawn PIL image to MNIST-style 28x28 input."""
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(white, rgba).convert("RGB")
    gray = np.asarray(composited.convert("L"), dtype=np.float32)

    # White canvas + dark ink: invert to MNIST's black background / white digit.
    # Dark canvas: keep the image unchanged and still normalize it.
    corners = np.concatenate([
        gray[: max(1, gray.shape[0] // 8)].ravel(),
        gray[-max(1, gray.shape[0] // 8):].ravel(),
        gray[:, : max(1, gray.shape[1] // 8)].ravel(),
        gray[:, -max(1, gray.shape[1] // 8):].ravel(),
    ])
    if float(corners.mean()) > 127:
        mnist = 255.0 - gray
    else:
        mnist = gray

    # Remove antialiasing noise and isolate the digit.
    mnist[mnist < 18] = 0
    active = mnist > 28
    if not active.any():
        raise ValueError("The image appears empty. Please draw or upload a visible digit.")

    ys, xs = np.where(active)
    mnist = mnist[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]

    pil = Image.fromarray(_to_uint8(mnist), mode="L")
    pil = ImageOps.contain(pil, (20, 20), method=Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(pil, ((28 - pil.width) // 2, (28 - pil.height) // 2))

    processed = np.asarray(canvas, dtype=np.float32) / 255.0
    model_input = processed.reshape(1, 28, 28, 1)
    return model_input, processed


def bytes_to_model_input(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    try:
        image = Image.open(BytesIO(content)).convert("RGBA")
    except Exception as exc:
        raise ValueError("Unsupported or damaged image. Please upload a PNG or JPG.") from exc
    return pil_to_model_input(image)


def mnist_sample_to_input(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    processed = np.asarray(image, dtype=np.float32)
    if processed.max() > 1.0:
        processed /= 255.0
    return processed.reshape(1, 28, 28, 1), processed
