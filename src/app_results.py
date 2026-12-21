"""Read the final measured experiment tables for the presentation app."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from .inference_bundle import DATASETS, MODELS, file_sha256

SEEDS = (0, 1, 2, 3, 4)
TEST_METRICS = ("accuracy", "RMSE", "f1_macro")


def _read_csv(archive: ZipFile, name: str) -> list[dict]:
    data = archive.read(name).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(data)))
    if not rows:
        raise ValueError(f"Deney tablosu boş: {name}")
    return rows


def load_experiment_results(results_zip: Path, model_zip: Path) -> dict:
    """Return seed-level test metrics after tying the archive to the model ZIP."""
    results_zip, model_zip = Path(results_zip), Path(model_zip)
    with ZipFile(model_zip) as model_archive:
        model_manifest = json.loads(model_archive.read("manifest.json"))
    if file_sha256(results_zip) != model_manifest["reference_sha256"]:
        raise ValueError("Deney sonuçları ZIP'i bu model paketine ait değil")

    with ZipFile(results_zip) as archive:
        configuration = json.loads(archive.read("results/config.json"))["config"]
        summary = _read_csv(archive, "results/metrics/summary.csv")
        metrics = _read_csv(archive, "results/metrics/metrics_all.csv")
    if configuration.get("real_kaggle_data_used") is not True:
        raise ValueError("Gerçek veri koşusu işareti bulunamadı")

    test_summary = [row for row in summary if row["split"] == "test"]
    test_metrics = [row for row in metrics if row["split"] == "test"]
    expected_pairs = {(dataset, model) for dataset in DATASETS for model in MODELS}
    if len(test_summary) != len(expected_pairs) or len(test_metrics) != len(expected_pairs) * len(SEEDS):
        raise ValueError("Beklenen beş seed test metrikleri eksik")

    for dataset, model in expected_pairs:
        rows = [row for row in test_metrics if (row["dataset"], row["model"]) == (dataset, model)]
        summaries = [row for row in test_summary if (row["dataset"], row["model"]) == (dataset, model)]
        if sorted(int(row["seed"]) for row in rows) != list(SEEDS) or len(summaries) != 1:
            raise ValueError(f"{dataset}/{model}: eksik veya yinelenen seed")
        for metric in TEST_METRICS:
            values = [float(row[metric]) for row in rows]
            published_mean = float(summaries[0][f"{metric}_mean"])
            if abs(fmean(values) - published_mean) > 1e-10:
                raise ValueError(f"{dataset}/{model}/{metric}: özet ve seed kayıtları uyuşmuyor")

    return {"config": configuration, "summary": test_summary, "per_seed": test_metrics}
