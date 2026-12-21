"""Compare local image inference with frozen test-image references."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .features import _build_logits_model, extract_densenet_logits
from .inference_bundle import MODELS, RAW_ATOL, RAW_RTOL, check_predictions, file_sha256, load_model_bundle
from .live_inference import decode_uploaded_image


def compare_samples(samples_zip: Path, model_zip: Path) -> dict:
    """Replay source images and compare them with Colab's cached logits and CSVs."""
    with ZipFile(samples_zip) as archive:
        source = json.loads(archive.read("source.json"))
        dataset = source.get("dataset")
        if dataset not in {"DB1", "DB2"} or source.get("seed") != 0:
            raise ValueError("Beklenen DB1/DB2 seed 0 örnek paketi değil")
        if file_sha256(model_zip) != source["model_bundle_sha256"]:
            raise ValueError("Örnekler başka bir model paketine ait")

        rows = list(csv.DictReader(io.StringIO(archive.read("expected.csv").decode("utf-8-sig"))))
        with np.load(io.BytesIO(archive.read("expected_logits.npz")), allow_pickle=False) as data:
            reference_logits = data["logits"].copy()
            positions = data["test_positions"].copy()
        if not rows or reference_logits.shape != (len(rows), 1000):
            raise ValueError("Örnek görüntü ve logit sayıları uyuşmuyor")
        if not np.isfinite(reference_logits).all() or positions.shape != (len(rows),):
            raise ValueError("Geçersiz referans logitleri veya satır numaraları")
        if [int(row["test_position"]) for row in rows] != positions.tolist():
            raise ValueError("CSV ve logit test satırları uyuşmuyor")

        batches = [decode_uploaded_image(archive.read(row["image_file"]))[2] for row in rows]

    bundle = load_model_bundle(model_zip, dataset)
    cached_predictions = bundle.predict_logits(reference_logits)
    for name in MODELS:
        expected = {
            "raw": np.array([float(row[f"{name}_raw"]) for row in rows], dtype=np.float64),
            "label": np.array([int(row[f"{name}_cls"]) for row in rows], dtype=np.int64),
        }
        check_predictions(cached_predictions[name], expected, f"{dataset}/{name}/Colab logitleri")

    feature_model = _build_logits_model(weights="imagenet")
    local_logits = extract_densenet_logits(
        np.concatenate(batches, axis=0),
        batch_size=len(rows),
        preprocess="div255",
        model=feature_model,
    )
    local_predictions = bundle.predict_logits(local_logits)
    comparison_rows = []
    for index, row in enumerate(rows):
        comparison = {
            "image_file": row["image_file"],
            "true_label": int(row["true_label"]),
            "test_position": int(row["test_position"]),
            "max_abs_logit_difference": float(np.max(np.abs(local_logits[index] - reference_logits[index]))),
            "models": {},
        }
        for name in MODELS:
            expected_raw = float(row[f"{name}_raw"])
            expected_label = int(row[f"{name}_cls"])
            actual_raw = float(local_predictions[name]["raw"][index])
            actual_label = int(local_predictions[name]["label"][index])
            comparison["models"][name] = {
                "reference_raw": expected_raw,
                "local_raw": actual_raw,
                "raw_difference": actual_raw - expected_raw,
                "reference_label": expected_label,
                "local_label": actual_label,
                "label_match": actual_label == expected_label,
                "raw_within_bundle_tolerance": bool(np.isclose(
                    actual_raw, expected_raw, atol=RAW_ATOL, rtol=RAW_RTOL
                )),
            }
        comparison_rows.append(comparison)
    return {"dataset": dataset, "seed": 0, "samples": comparison_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Uygulama görüntülerini Colab referanslarıyla karşılaştır")
    parser.add_argument("samples_zip", type=Path)
    parser.add_argument(
        "--bundle", type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "FuzzyLab_models_seed0.zip",
    )
    args = parser.parse_args()
    report = compare_samples(args.samples_zip, args.bundle)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
