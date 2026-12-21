"""Image decoding and single-image inference for the classroom demo app."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from .features import extract_densenet_logits
from .inference_bundle import InferenceBundle

IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


class ImageInputError(ValueError):
    """Raised when an uploaded file cannot be safely used as an image."""


def decode_uploaded_image(image_bytes: bytes) -> tuple[Image.Image, Image.Image, np.ndarray]:
    """Decode an upload using the same RGB, direct-resize, and /255 path as training."""
    if not image_bytes:
        raise ImageInputError("Dosya boş görünüyor. Bir PNG veya JPEG görüntüsü seçin.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ImageInputError("Dosya 20 MB sınırını aşıyor. Daha küçük bir görüntü seçin.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ImageInputError("Görüntü boyutu desteklenen sınırı aşıyor.")
            original = source.convert("RGB")
            resized = original.resize(IMAGE_SIZE)
            # Keep a copy so the images are detached from the closed source handle.
            original = original.copy()
            resized = resized.copy()
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageInputError("Dosya okunamadı. Geçerli bir PNG veya JPEG görüntüsü seçin.") from exc

    batch = np.asarray(resized, dtype=np.float32)[None, ...] / np.float32(255.0)
    if batch.shape != (1, IMAGE_SIZE[1], IMAGE_SIZE[0], 3) or not np.isfinite(batch).all():
        raise ImageInputError("Görüntü model için beklenen RGB biçimine dönüştürülemedi.")
    return original, resized, batch


def predict_uploaded_image(
    image_bytes: bytes,
    dataset: str,
    feature_model,
    inference_bundle: InferenceBundle,
) -> tuple[Image.Image, Image.Image, dict]:
    """Extract one DenseNet logit vector and run the frozen ANFIS models."""
    if inference_bundle.dataset != dataset:
        raise ValueError("Seçilen veri kümesi ile yüklenen model paketi uyuşmuyor.")
    original, resized, image_batch = decode_uploaded_image(image_bytes)
    logits = extract_densenet_logits(
        image_batch,
        batch_size=1,
        preprocess="div255",
        model=feature_model,
    )
    if logits.shape != (1, 1000):
        raise ValueError(f"DenseNet beklenen (1, 1000) öznitelik yerine {logits.shape} üretti.")
    return original, resized, inference_bundle.predict_logits(logits)
