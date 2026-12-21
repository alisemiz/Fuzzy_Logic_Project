"""Dataset helpers, stratified splits, and train-only normalization."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXPECTED_CLASS_COUNTS = {
    "DB1": {1: 1802, 2: 1800, 3: 1626},
    "DB2": {0: 2079, 1: 1683},
}


def assert_no_test_indices(
    train_indices: Sequence[int], test_indices: Sequence[int]
) -> None:
    """Raise when a fitting stage's indices overlap the held-out test indices."""
    train = np.asarray(train_indices, dtype=np.int64)
    test = np.asarray(test_indices, dtype=np.int64)
    if np.intersect1d(train, test).size:
        raise AssertionError("Training/fitting indices overlap test indices")


def split_indices(
    y: Sequence[int] | np.ndarray, seed: int, test_size: float = 0.30
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint stratified train/test row indices."""
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.size < 2:
        raise ValueError("y must be a one-dimensional array with at least 2 rows")
    classes, counts = np.unique(labels, return_counts=True)
    if classes.size < 2 or np.any(counts < 2):
        raise ValueError("Stratified split requires at least 2 examples per class")
    all_indices = np.arange(labels.size, dtype=np.int64)
    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    assert_no_test_indices(train_idx, test_idx)
    assert np.array_equal(np.sort(np.concatenate([train_idx, test_idx])), all_indices)
    return train_idx, test_idx


def normalize_from_train(
    X: np.ndarray,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-score all rows using only training-row statistics.

    Returns ``X_scaled, mean, scale, train_scaled``. Constant columns use a
    scale of one, so they remain finite and centered.
    """
    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("X must be a finite 2-D feature matrix")
    train_idx = np.asarray(train_indices, dtype=np.int64)
    test_idx = np.asarray(test_indices, dtype=np.int64)
    assert_no_test_indices(train_idx, test_idx)
    if train_idx.size == 0 or np.any(train_idx < 0) or np.any(train_idx >= len(features)):
        raise ValueError("Training indices are empty or out of range")
    if np.any(test_idx < 0) or np.any(test_idx >= len(features)):
        raise ValueError("Test indices are out of range")

    mean = features[train_idx].mean(axis=0)
    scale = features[train_idx].std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    normalized = (features - mean) / scale
    return normalized, mean, scale, normalized[train_idx]


def load_rgb_image(path: str | Path, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load one RGB image as float32 in [0, 1], using PIL lazily."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB").resize(size)
        return np.asarray(image, dtype=np.float32) / np.float32(255.0)


def download_kaggle_dataset(slug: str, cache_dir: str | Path | None = None) -> Path:
    """Download a Kaggle dataset on demand; KaggleHub is an optional dependency."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Install kagglehub to download datasets") from exc
    location = kagglehub.dataset_download(slug, path=str(cache_dir) if cache_dir else None)
    return Path(location)


def walk_image_paths(root: str | Path) -> list[Path]:
    """List supported images deterministically using os.walk."""
    base = Path(root)
    found = []
    for current, dirs, files in os.walk(base):
        dirs.sort()
        for name in files:
            if Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                found.append(Path(current) / name)
    return sorted(found, key=lambda path: str(path).casefold())


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _db1_label(path: Path) -> int | None:
    for part in reversed(path.parts[:-1]):
        token = _normalized_name(part)
        if "covid" in token:
            return 3
        if "pneumonia" in token:
            return 2
        if "normal" in token:
            return 1
    return None


def _record_summary(dataset: str, records: list[dict], expected: dict[int, int] | None) -> dict:
    counts = {int(label): sum(int(row["label"]) == int(label) for row in records)
              for label in sorted({int(row["label"]) for row in records})}
    deviations = None
    matches = None
    if expected is not None:
        labels = sorted(set(expected) | set(counts))
        deviations = {int(label): counts.get(int(label), 0) - int(expected.get(int(label), 0)) for label in labels}
        matches = all(value == 0 for value in deviations.values())
    return {
        "dataset": dataset,
        "n_images": len(records),
        "class_counts_observed": {str(k): v for k, v in counts.items()},
        "class_counts_expected": ({str(k): int(v) for k, v in expected.items()} if expected is not None else None),
        "class_count_deviation": ({str(k): int(v) for k, v in deviations.items()} if deviations is not None else None),
        "class_counts_match": matches,
    }


def _write_summary(summary_path: str | Path | None, dataset_summary: dict) -> None:
    if summary_path is None:
        return
    path = Path(summary_path)
    if path.exists():
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            summary = {}
    else:
        summary = {}
    summary.setdefault("datasets", {})[dataset_summary["dataset"]] = dataset_summary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _validate_expected(summary: dict) -> None:
    if summary["class_counts_match"] is False:
        raise ValueError(
            f"{summary['dataset']} class counts differ from the expected dataset counts; "
            "see data_summary.json. Experiment stopped before feature extraction."
        )


def load_db1_records(
    root: str | Path,
    expected_counts: dict[int, int] | None = EXPECTED_CLASS_COUNTS["DB1"],
    summary_path: str | Path | None = None,
) -> list[dict]:
    """Discover DB1 files by class folder and validate all expected counts."""
    base = Path(root)
    records = []
    unknown = []
    for path in walk_image_paths(base):
        label = _db1_label(path.relative_to(base))
        if label is None:
            unknown.append(str(path))
        else:
            records.append({"path": path, "label": label})
    summary = _record_summary("DB1", records, expected_counts)
    summary["unknown_image_count"] = len(unknown)
    summary["dataset_root"] = str(base)
    _write_summary(summary_path, summary)
    if unknown:
        raise ValueError(f"DB1 contains {len(unknown)} images without a recognized class folder; see data_summary.json")
    _validate_expected(summary)
    return records


def _find_column(fieldnames: list[str], candidates: set[str]) -> str | None:
    normalized = {_normalized_name(name): name for name in fieldnames}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def find_db2_label_csv(root: str | Path) -> Path:
    """Choose the unique CSV with detectable image and label columns."""
    base = Path(root)
    candidates = sorted(base.rglob("*.csv"))
    image_names = {"image", "filename", "imagename", "imagefile", "imageid", "filepath", "path", "file"}
    label_names = {"class", "label", "tumor", "tumour", "target", "diagnosis", "status"}
    valid = []
    for candidate in candidates:
        try:
            with candidate.open("r", newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames and _find_column(reader.fieldnames, image_names) and _find_column(reader.fieldnames, label_names):
                    row_count = sum(1 for _ in reader)
                    valid.append((row_count, candidate))
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
    if not valid:
        raise ValueError(f"No DB2 CSV with recognizable image/label columns found under {base}")
    max_rows = max(row_count for row_count, _ in valid)
    winners = [path for row_count, path in valid if row_count == max_rows]
    if len(winners) != 1:
        raise ValueError(f"DB2 label CSV is ambiguous; candidates with {max_rows} rows: {winners}")
    return winners[0]


def _db2_label(value: str) -> int:
    token = _normalized_name(str(value))
    if token in {"0", "00", "no", "healthy", "health", "notumor", "nonumor", "tumorfree", "withouttumor"}:
        return 0
    if token in {"1", "10", "yes", "tumor", "tumour", "withtumor", "braintumor"} or "tumor" in token or "tumour" in token:
        return 1
    raise ValueError(f"Unrecognized DB2 label value: {value!r}")


def load_db2_records(
    root: str | Path,
    csv_path: str | Path | None = None,
    expected_counts: dict[int, int] | None = EXPECTED_CLASS_COUNTS["DB2"],
    summary_path: str | Path | None = None,
) -> list[dict]:
    """Map DB2 CSV labels to recursively discovered image files.

    CSV image/label column names are detected from common variants. An
    ambiguous filename match or missing image is treated as a data error.
    """
    base = Path(root)
    if csv_path is None:
        csv_file = find_db2_label_csv(base)
    else:
        csv_file = Path(csv_path)
    image_paths = walk_image_paths(base)
    by_name: dict[str, list[Path]] = {}
    for path in image_paths:
        by_name.setdefault(path.name.casefold(), []).append(path)
        by_name.setdefault(path.stem.casefold(), []).append(path)
    records = []
    seen = set()
    with csv_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"DB2 label CSV has no header: {csv_file}")
        image_col = _find_column(reader.fieldnames, {"image", "filename", "imagename", "imagefile", "imageid", "filepath", "path", "file"})
        label_col = _find_column(reader.fieldnames, {"class", "label", "tumor", "tumour", "target", "diagnosis", "status"})
        if image_col is None or label_col is None:
            raise ValueError(f"Could not identify image and label columns in {csv_file}; columns={reader.fieldnames}")
        missing = []
        ambiguous = []
        for row in reader:
            raw_name = str(row.get(image_col, "")).strip().replace("\\", "/")
            raw_path = Path(raw_name)
            direct = (base / raw_path) if not raw_path.is_absolute() else raw_path
            candidates = [direct] if direct.is_file() else by_name.get(raw_path.name.casefold(), [])
            if not candidates and raw_path.suffix == "":
                candidates = by_name.get(raw_path.stem.casefold(), [])
            candidates = list(dict.fromkeys(path.resolve() for path in candidates))
            if len(candidates) == 0:
                missing.append(raw_name)
                continue
            if len(candidates) > 1:
                ambiguous.append(raw_name)
                continue
            image_path = candidates[0]
            if image_path in seen:
                raise ValueError(f"Duplicate DB2 CSV image entry: {raw_name}")
            seen.add(image_path)
            records.append({"path": image_path, "label": _db2_label(row[label_col])})
    summary = _record_summary("DB2", records, expected_counts)
    summary.update({"dataset_root": str(base), "label_csv": str(csv_file), "discovered_image_count": len(image_paths),
                    "missing_csv_images": len(missing), "ambiguous_csv_images": len(ambiguous)})
    _write_summary(summary_path, summary)
    if missing or ambiguous:
        raise ValueError(f"DB2 CSV mapping failed: {len(missing)} missing and {len(ambiguous)} ambiguous filenames; see data_summary.json")
    if len(records) != len(image_paths):
        raise ValueError(f"DB2 CSV maps {len(records)} rows but {len(image_paths)} images were discovered; see data_summary.json")
    _validate_expected(summary)
    return records


def load_sample_images(records: list[dict], max_per_class: int = 3, seed: int = 0, size=(224, 224)):
    """Load a deterministic, small image sample for the dataset overview plot."""
    rng = np.random.default_rng(seed)
    selected = []
    labels = np.asarray([int(row["label"]) for row in records])
    for label in np.unique(labels):
        candidates = np.flatnonzero(labels == label)
        selected.extend(rng.choice(candidates, size=min(max_per_class, len(candidates)), replace=False).tolist())
    images = np.stack([load_rgb_image(records[i]["path"], size=size) for i in selected])
    return images, labels[selected]

