"""Conservative preprocessing for handwritten document images."""

from io import BytesIO
import warnings

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_SIDE = 2600
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}


def load_document_image(content: bytes) -> Image.Image:
    if not content:
        raise ValueError("The uploaded image is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is larger than 20 MB. Please resize it and upload again.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(BytesIO(content))
            if image.format not in SUPPORTED_FORMATS:
                raise ValueError("Use a PNG, JPG, JPEG, or WEBP image.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are too large. Please resize the image.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("The file is not a readable image or its dimensions are unsafe.") from exc


def prepare_document_image(
    image: Image.Image,
    rotation: int = 0,
    crop: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    """Apply user rotation/crop and restrained contrast/sharpness enhancement."""
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    if rotation not in (0, 90, 180, 270):
        raise ValueError("Rotation must be 0, 90, 180, or 270 degrees.")
    if rotation:
        prepared = prepared.rotate(rotation, expand=True, fillcolor="white")

    if crop is not None:
        left, top, right, bottom = crop
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Crop bounds must form a non-empty rectangle.")
        box = (
            round(left * prepared.width),
            round(top * prepared.height),
            round(right * prepared.width),
            round(bottom * prepared.height),
        )
        prepared = prepared.crop(box)

    prepared.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    prepared = ImageOps.autocontrast(prepared, cutoff=1)
    prepared = ImageEnhance.Contrast(prepared).enhance(1.15)
    prepared = prepared.filter(ImageFilter.UnsharpMask(radius=1, percent=90, threshold=4))
    return prepared
