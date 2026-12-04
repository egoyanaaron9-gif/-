"""Image preprocessing identical to the training notebook."""

from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = 128
ALLOWED_FORMATS = {"JPEG", "PNG"}


class InvalidImageError(ValueError):
    pass


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG, apply EXIF orientation, RGB, bilinear resize.

    Returns float32 pixels in [0, 255]. The saved Keras model contains its
    own Rescaling(1/255) layer, just as it did during training.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise InvalidImageError("Поддерживаются только изображения JPEG и PNG.")
                image = ImageOps.exif_transpose(image).convert("RGB")
                image = image.resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    Image.Resampling.BILINEAR,
                )
                array = np.asarray(image, dtype=np.float32)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise InvalidImageError("Файл не является корректным изображением.") from exc

    if array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise InvalidImageError("Не удалось подготовить изображение для модели.")

    return array
