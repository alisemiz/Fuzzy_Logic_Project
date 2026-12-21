"""DenseNet-201 logit extraction with lazy TensorFlow import and disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _build_logits_model(weights: str = "imagenet"):
    """Build DenseNet-201 with the pretrained final-layer weights and no softmax."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required only for DenseNet feature extraction") from exc

    base = tf.keras.applications.DenseNet201(weights=weights, include_top=True)

    def clone_layer(layer):
        config = layer.get_config()
        if layer.name == "predictions":
            config["activation"] = "linear"
        return layer.__class__.from_config(config)

    logits_model = tf.keras.models.clone_model(base, clone_function=clone_layer)
    logits_model.set_weights(base.get_weights())
    return logits_model


def extract_densenet_logits(
    images: np.ndarray,
    batch_size: int = 64,
    preprocess: str = "div255",
    weights: str = "imagenet",
    model=None,
) -> np.ndarray:
    """Extract 1000-D pre-softmax DenseNet outputs from [0,1] RGB images.

    Supplying ``model`` bypasses TensorFlow construction, which supports unit
    tests with a lightweight fake model.
    """
    x = np.asarray(images, dtype=np.float32)
    if x.ndim != 4 or x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("images must be a finite NHWC RGB batch")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if preprocess not in {"div255", "keras"}:
        raise ValueError("preprocess must be 'div255' or 'keras'")
    if x.min(initial=0) < 0 or x.max(initial=0) > 1:
        raise ValueError("images must be scaled to [0, 1] before feature extraction")

    if preprocess == "keras":
        try:
            from tensorflow.keras.applications.densenet import preprocess_input
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required for Keras DenseNet preprocessing") from exc
        x = preprocess_input(x * np.float32(255.0))
    if model is None:
        model = _build_logits_model(weights=weights)

    output_chunks = []
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size]
        if hasattr(model, "predict"):
            logits = model.predict(batch, verbose=0)
        else:
            logits = model(batch)
            if hasattr(logits, "numpy"):
                logits = logits.numpy()
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim != 2 or logits.shape[0] != len(batch):
            raise ValueError("Feature model must return a 2-D (batch, features) array")
        output_chunks.append(logits)
    if not output_chunks:
        return np.empty((0, 1000), dtype=np.float32)
    result = np.concatenate(output_chunks, axis=0)
    if result.shape[1] != 1000:
        raise ValueError(f"Expected 1000 logit features, got {result.shape[1]}")
    return result


def extract_and_cache(
    images: np.ndarray,
    feature_path: str | Path,
    labels: np.ndarray | None = None,
    labels_path: str | Path | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load cached features/labels or compute and atomically save them."""
    feat_path = Path(feature_path)
    label_path = Path(labels_path) if labels_path is not None else None
    if feat_path.exists() and (label_path is None or label_path.exists()):
        features = np.load(feat_path, allow_pickle=False)
        cached_labels = np.load(label_path, allow_pickle=False) if label_path else labels
        return features, cached_labels

    features = extract_densenet_logits(images, **kwargs)
    if labels is not None:
        labels = np.asarray(labels)
        if len(labels) != len(features):
            raise ValueError("labels must align with the extracted feature rows")
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    temp_feature = feat_path.with_name(feat_path.stem + ".tmp.npy")
    np.save(temp_feature, features, allow_pickle=False)
    temp_feature.replace(feat_path)
    if label_path is not None and labels is not None:
        label_path.parent.mkdir(parents=True, exist_ok=True)
        temp_labels = label_path.with_name(label_path.stem + ".tmp.npy")
        np.save(temp_labels, labels, allow_pickle=False)
        temp_labels.replace(label_path)
    return features, labels


def extract_paths_and_cache(
    image_paths,
    labels: np.ndarray,
    feature_path: str | Path,
    labels_path: str | Path,
    batch_size: int = 64,
    image_size: tuple[int, int] = (224, 224),
    preprocess: str = "div255",
    weights: str = "imagenet",
    model=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and cache path features batch-by-batch, resuming partial work.

    This keeps the image tensor bounded in memory. A partial 1000-D feature
    array and manifest are flushed after each batch, so an interrupted Colab
    session resumes from the last completed batch if inputs/settings match.
    """
    from .data import load_rgb_image

    paths = [Path(path) for path in image_paths]
    labels = np.asarray(labels)
    if len(paths) != len(labels):
        raise ValueError("image_paths and labels must have the same length")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    feature_file, label_file = Path(feature_path), Path(labels_path)
    if feature_file.exists() and label_file.exists():
        cached_features = np.load(feature_file, allow_pickle=False)
        cached_labels = np.load(label_file, allow_pickle=False)
        if len(cached_features) != len(paths) or not np.array_equal(cached_labels, labels):
            raise ValueError("Existing feature cache does not match current record order/labels")
        return cached_features, cached_labels

    feature_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = feature_file.with_name(feature_file.stem + ".partial.npy")
    manifest_file = feature_file.with_name(feature_file.stem + ".partial.json")
    fingerprint = hashlib.sha256()
    fingerprint.update(np.ascontiguousarray(labels).view(np.uint8))
    for path in paths:
        stat = path.stat()
        fingerprint.update(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    cache_id = hashlib.sha256(
        f"{fingerprint.hexdigest()}|{batch_size}|{image_size}|{preprocess}|{weights}".encode("utf-8")
    ).hexdigest()

    completed = 0
    if partial_file.exists() and manifest_file.exists():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest.get("cache_id") == cache_id and int(manifest.get("total", -1)) == len(paths):
                completed = min(int(manifest.get("completed", 0)), len(paths))
        except (OSError, ValueError, json.JSONDecodeError):
            completed = 0
    if completed:
        partial_features = np.load(partial_file, mmap_mode="r+", allow_pickle=False)
        if partial_features.shape != (len(paths), 1000):
            if hasattr(partial_features, "_mmap"):
                partial_features._mmap.close()
            completed = 0
            partial_features = np.lib.format.open_memmap(partial_file, mode="w+", dtype=np.float32, shape=(len(paths), 1000))
    else:
        partial_features = np.lib.format.open_memmap(partial_file, mode="w+", dtype=np.float32, shape=(len(paths), 1000))
    manifest = {"cache_id": cache_id, "total": len(paths), "completed": completed}
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    if model is None and completed < len(paths):
        model = _build_logits_model(weights=weights)
    for start in range(completed, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        batch_images = np.stack([load_rgb_image(path, size=image_size) for path in batch_paths])
        batch_features = extract_densenet_logits(
            batch_images, batch_size=batch_size, preprocess=preprocess,
            weights=weights, model=model,
        )
        partial_features[start : start + len(batch_features)] = batch_features
        partial_features.flush()
        manifest["completed"] = start + len(batch_features)
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    features = np.array(partial_features, copy=True)
    if hasattr(partial_features, "_mmap"):
        partial_features._mmap.close()
    del partial_features
    temp_features = feature_file.with_name(feature_file.stem + ".tmp.npy")
    temp_labels = label_file.with_name(label_file.stem + ".tmp.npy")
    # The partial memmap is already a valid NPY file; move it into place.
    partial_file.replace(temp_features)
    np.save(temp_labels, labels, allow_pickle=False)
    temp_features.replace(feature_file)
    temp_labels.replace(label_file)
    manifest_file.unlink(missing_ok=True)
    return features, labels

