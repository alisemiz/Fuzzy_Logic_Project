"""Load and verify the frozen seed-0 models used by the application demo."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .anfis import ANFIS, load_flattened, parameter_count

BUNDLE_VERSION = 1
SEED = 0
INPUT_FEATURES = 1000
DATASETS = {
    "DB1": (143, 3, {1: "Normal", 2: "Pnömoni", 3: "COVID-19"}),
    "DB2": (96, 2, {0: "Tümör yok", 1: "Tümör var"}),
}
MODELS = ("ANFIS", "ANFIS-GA")
RAW_ATOL = 1e-7
RAW_RTOL = 1e-7


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_prediction_csv(archive: ZipFile, dataset: str, model: str) -> dict[str, np.ndarray]:
    name = f"results/predictions/{dataset}_{model}_seed{SEED}_test.csv"
    rows = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
    if not rows:
        raise ValueError(f"{name}: test tahmini bulunamadı")
    result = {
        "true": np.array([np.float64(row["y_true"]) for row in rows]),
        "raw": np.array([np.float64(row["y_pred_raw"]) for row in rows]),
        "label": np.array([np.float64(row["y_pred_cls"]) for row in rows]),
    }
    if any(not np.isfinite(array).all() for array in result.values()):
        raise ValueError(f"{name}: sonlu olmayan tahmin veya etiket")
    return result


def check_predictions(actual: dict, expected: dict, context: str) -> float:
    raw = expected["raw"]
    if actual["raw"].shape != raw.shape or not np.isfinite(raw).all():
        raise ValueError(f"{context}: geçersiz referans skor dizisi")
    max_difference = float(np.max(np.abs(actual["raw"] - raw)))
    if not np.allclose(actual["raw"], raw, atol=RAW_ATOL, rtol=RAW_RTOL):
        raise ValueError(f"{context}: ham skorlar uyuşmuyor (en büyük mutlak fark {max_difference:.9g})")
    if not np.array_equal(actual["label"], expected["label"]):
        raise ValueError(f"{context}: sınıf tahminleri uyuşmuyor")
    return max_difference


def _finite_float(array, shape: tuple[int, ...], dtype, name: str) -> np.ndarray:
    result = np.asarray(array)
    if result.shape != shape or result.dtype != dtype or not np.isfinite(result).all():
        raise ValueError(f"{name}: beklenen boyut {shape}, tür {np.dtype(dtype)} ve sonlu değerler")
    return result


class InferenceBundle:
    """A pair of saved models operating on 1,000 DenseNet logits per sample."""

    def __init__(self, dataset: str, arrays):
        if dataset not in DATASETS:
            raise ValueError(f"Bilinmeyen veri kümesi: {dataset}")
        n_features, n_rules, labels = DATASETS[dataset]
        self.dataset = dataset
        self.class_names = dict(labels)
        self.mean = _finite_float(arrays["mean"], (INPUT_FEATURES,), np.float64, "mean")
        self.scale = _finite_float(arrays["scale"], (INPUT_FEATURES,), np.float64, "scale")
        self.feature_idx = np.asarray(arrays["feature_idx"])
        if np.any(self.scale <= 0):
            raise ValueError("Normalizasyon ölçeği pozitif olmalı")
        if (self.feature_idx.shape != (n_features,) or self.feature_idx.dtype.kind not in "iu"
                or np.any(self.feature_idx >= INPUT_FEATURES) or np.any(self.feature_idx < 0)
                or np.any(self.feature_idx[1:] <= self.feature_idx[:-1])):
            raise ValueError(f"{dataset}: geçersiz veya sırasız WOA öznitelik indeksleri")
        n_params = parameter_count(n_features, n_rules)
        self._models = {}
        for name, key in zip(MODELS, ("anfis_theta", "ga_theta")):
            theta = _finite_float(arrays[key], (n_params,), np.float32, key)
            shape = (n_rules, n_features)
            model = ANFIS(np.zeros(shape, dtype=np.float32), np.ones(shape, dtype=np.float32))
            load_flattened(model, theta)
            self._models[name] = model.eval()

    @torch.inference_mode()
    def predict_logits(self, logits: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        x = np.asarray(logits, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != INPUT_FEATURES or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Sonlu ve boş olmayan (N, {INPUT_FEATURES}) logit dizisi gerekli")
        # Match run_dataset: float64 normalization, WOA selection, float32 tensor,
        # and only then the float64 forward pass.
        selected = ((x.astype(np.float64) - self.mean) / self.scale)[:, self.feature_idx]
        input_tensor = torch.as_tensor(np.ascontiguousarray(selected), dtype=torch.float32)
        if not torch.isfinite(input_tensor).all():
            raise ValueError("Normalizasyon sonlu bir model girdisi üretmedi")
        low, high = min(self.class_names), max(self.class_names)
        output = {}
        for name, model in self._models.items():
            raw = model.forward_double(input_tensor).cpu().numpy()
            if not np.isfinite(raw).all():
                raise ValueError(f"{self.dataset}/{name}: sonlu olmayan model çıktısı")
            output[name] = {"raw": raw, "label": np.clip(np.rint(raw), low, high).astype(np.int64)}
        return output


def _read_manifest(archive: ZipFile) -> dict:
    manifest = json.loads(archive.read("manifest.json"))
    if (manifest.get("bundle_version") != BUNDLE_VERSION or manifest.get("seed") != SEED
            or set(manifest.get("datasets", {})) != set(DATASETS)):
        raise ValueError("Desteklenmeyen model paketi biçimi")
    return manifest


def _read_npz(archive: ZipFile, manifest: dict, name: str) -> dict[str, np.ndarray]:
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"Paket dosyası sağlama toplamı uyuşmuyor: {name}")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def load_model_bundle(zip_path: Path, dataset: str) -> InferenceBundle:
    """Load one dataset's models without loading its verification fixtures."""
    if dataset not in DATASETS:
        raise ValueError(f"Bilinmeyen veri kümesi: {dataset}")
    with ZipFile(zip_path) as archive:
        manifest = _read_manifest(archive)
        arrays = _read_npz(archive, manifest, f"models/{dataset}_seed{SEED}.npz")
    return InferenceBundle(dataset, arrays)


def verify_model_bundle(zip_path: Path, reference_zip: Path | None = None) -> dict:
    """Replay packaged logit fixtures, optionally checking the original CSV references."""
    summary = {}
    with ZipFile(zip_path) as archive:
        manifest = _read_manifest(archive)
        if reference_zip is not None and file_sha256(reference_zip) != manifest["reference_sha256"]:
            raise ValueError("Paket farklı bir deney arşivine ait")
        reference = ZipFile(reference_zip) if reference_zip is not None else None
        try:
            for dataset in DATASETS:
                model = InferenceBundle(dataset, _read_npz(archive, manifest, f"models/{dataset}_seed{SEED}.npz"))
                fixture = _read_npz(archive, manifest, f"verification/{dataset}_seed{SEED}.npz")
                output = model.predict_logits(fixture["logits"])
                rows = fixture["test_positions"]
                count = len(fixture["logits"])
                source_count = manifest["datasets"][dataset]["test_rows"]
                if (rows.shape != (count,) or rows.dtype.kind not in "iu" or np.any(rows < 0)
                        or np.any(rows >= source_count) or np.any(rows[1:] <= rows[:-1])):
                    raise ValueError(f"{dataset}: doğrulama örneği satır numaraları geçersiz")
                differences = {}
                for i, name in enumerate(MODELS):
                    expected = {"raw": fixture["raw"][i], "label": fixture["labels"][i]}
                    if reference is not None:
                        csv_values = read_prediction_csv(reference, dataset, name)
                        if len(csv_values["raw"]) != source_count or any(
                            not np.array_equal(expected[key], csv_values[key][rows]) for key in expected
                        ):
                            raise ValueError(f"{dataset}/{name}: örnekler arşivdeki test satırlarıyla uyuşmuyor")
                    differences[name] = check_predictions(output[name], expected, f"{dataset}/{name}")
                summary[dataset] = {"fixture_rows": count, "max_abs_difference": differences}
        finally:
            if reference is not None:
                reference.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FuzzyLab model paketindeki test örneklerini doğrula")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--reference", type=Path, help="Orijinal son deney ZIP'i")
    args = parser.parse_args()
    print(json.dumps(verify_model_bundle(args.bundle, args.reference), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
