"""Contract-compatible CSV/JSON/NPZ result exporters."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


METRIC_COLUMNS = [
    "dataset", "model", "split", "seed", "MSE", "RMSE", "STD", "R2",
    "accuracy", "precision_macro", "recall_macro", "f1_macro",
    "n_features", "n_rules", "n_params",
]
SUMMARY_METRICS = [
    "MSE", "RMSE", "STD", "R2", "accuracy", "precision_macro",
    "recall_macro", "f1_macro",
]
PAPER_REFERENCE = [
    {"dataset": "DB1", "model": "ANFIS", "MSE": 0.12441, "RMSE": 0.35272, "STD": 0.3528, "R2": 0.89964},
    {"dataset": "DB1", "model": "ANFIS-GA", "MSE": 0.10998, "RMSE": 0.33164, "STD": 0.33174, "R2": 0.92581},
    {"dataset": "DB2", "model": "ANFIS", "MSE": 0.07048, "RMSE": 0.2655, "STD": 0.26559, "R2": 0.85457},
    {"dataset": "DB2", "model": "ANFIS-GA", "MSE": 0.03038, "RMSE": 0.17431, "STD": 0.17418, "R2": 0.93693},
]


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _metric_row(run: dict, model_name: str, split: str, output: dict) -> dict:
    metrics = output["metrics"]
    row = {
        "dataset": run["dataset"], "model": model_name, "split": split,
        "seed": run["seed"], "n_features": run["n_features"],
        "n_rules": run["n_rules"], "n_params": run["n_params"],
    }
    row.update({name: metrics.get(name) for name in SUMMARY_METRICS})
    return row


def export_run(run: dict, results_dir: str | Path) -> list[dict]:
    """Write artifacts for one (dataset, seed) run and return metric rows."""
    root = Path(results_dir)
    dataset, seed = run["dataset"], int(run["seed"])
    rows = []
    for model_name, key in (("ANFIS", "anfis"), ("ANFIS-GA", "ga")):
        for split in ("train", "test"):
            output = run[key][split]
            rows.append(_metric_row(run, model_name, split, output))
            if split == "test":
                pred = output
                _write_csv(
                    root / "predictions" / f"{dataset}_{model_name}_seed{seed}_test.csv",
                    ["y_true", "y_pred_raw", "y_pred_cls"],
                    [
                        {"y_true": a, "y_pred_raw": b, "y_pred_cls": c}
                        for a, b, c in zip(pred["y_true"], pred["y_pred_raw"], pred["y_pred_cls"])
                    ],
                )
                cm = np.asarray(pred["metrics"]["confusion_matrix"])
                labels = run["class_labels"]
                cm_rows = []
                for i, label in enumerate(labels):
                    cm_rows.append({"true_label": label, **{str(col): int(cm[i, j]) for j, col in enumerate(labels)}})
                _write_csv(
                    root / "confusion" / f"cm_{dataset}_{model_name}_seed{seed}.csv",
                    ["true_label", *[str(label) for label in labels]], cm_rows,
                )

    _write_csv(
        root / "woa" / f"woa_convergence_{dataset}_seed{seed}.csv",
        ["iter", "best_fitness"],
        [{"iter": i, "best_fitness": value} for i, value in enumerate(run["woa"].convergence)],
    )
    _write_csv(
        root / "curves" / f"anfis_epoch_{dataset}_seed{seed}.csv",
        ["epoch", "train_rmse", "test_rmse"], run["anfis_curve"],
    )
    _write_csv(
        root / "curves" / f"ga_cost_{dataset}_seed{seed}.csv",
        ["iter", "best_train_rmse"],
        [{"iter": i + 1, "best_train_rmse": value} for i, value in enumerate(run["ga_curve"])],
    )
    mf_dir = root / "mf"
    mf_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        mf_dir / f"mf_{dataset}_seed{seed}.npz",
        c_before=run["c_before"], sigma_before=run["sigma_before"],
        c_after=run["c_after"], sigma_after=run["sigma_after"],
        feature_idx=run["feature_idx"],
    )
    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_dir / f"split_{dataset}_seed{seed}.npz", train_idx=run["train_idx"], test_idx=run["test_idx"])
    return rows


def export_aggregates(
    metric_rows: list[dict], results_dir: str | Path, woa_rows: list[dict] | None = None
) -> None:
    root = Path(results_dir)
    _write_csv(root / "metrics" / "metrics_all.csv", METRIC_COLUMNS, metric_rows)
    summary_rows = []
    group_keys = sorted({(r["dataset"], r["model"], r["split"]) for r in metric_rows})
    for dataset, model, split in group_keys:
        group = [r for r in metric_rows if (r["dataset"], r["model"], r["split"]) == (dataset, model, split)]
        row = {"dataset": dataset, "model": model, "split": split}
        for metric in SUMMARY_METRICS:
            vals = np.asarray([r[metric] for r in group], dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(vals))
            row[f"{metric}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float("nan")
        summary_rows.append(row)
    summary_columns = ["dataset", "model", "split"] + [f"{m}_{suffix}" for m in SUMMARY_METRICS for suffix in ("mean", "std")]
    _write_csv(root / "metrics" / "summary.csv", summary_columns, summary_rows)

    stat_rows = []
    datasets = sorted({r["dataset"] for r in metric_rows})
    for dataset in datasets:
        for metric in ("RMSE", "accuracy"):
            paired = sorted(set(r["seed"] for r in metric_rows if r["dataset"] == dataset and r["split"] == "test"))
            a_by_seed = {r["seed"]: r[metric] for r in metric_rows if r["dataset"] == dataset and r["model"] == "ANFIS-GA" and r["split"] == "test"}
            b_by_seed = {r["seed"]: r[metric] for r in metric_rows if r["dataset"] == dataset and r["model"] == "ANFIS" and r["split"] == "test"}
            common = [s for s in paired if s in a_by_seed and s in b_by_seed]
            if len(common) >= 2:
                stat, p_value = wilcoxon([a_by_seed[s] for s in common], [b_by_seed[s] for s in common])
                stat, p_value = float(stat), float(p_value)
            else:
                stat, p_value = float("nan"), float("nan")
            stat_rows.append({"dataset": dataset, "metric": metric, "stat": stat, "p_value": p_value, "n_seeds": len(common)})
    _write_csv(root / "stats" / "wilcoxon.csv", ["dataset", "metric", "stat", "p_value", "n_seeds"], stat_rows)

    _write_csv(
        root / "woa" / "woa_summary.csv",
        ["dataset", "seed", "n_selected", "best_fitness", "knn_val_acc"],
        woa_rows or [],
    )
    _write_csv(
        root / "metrics" / "paper_reference.csv",
        ["dataset", "model", "MSE", "RMSE", "STD", "R2"],
        PAPER_REFERENCE,
    )
    ablation_path = root / "ablation" / "ablation_summary.csv"
    if not ablation_path.exists():
        _write_csv(ablation_path, ["experiment_id", "dataset", "model", "seed", *SUMMARY_METRICS, "note"], [])


def export_metadata(results_dir: str | Path, config: dict, data_summary: dict, run_log: str) -> None:
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    packages = {}
    for package in ("numpy", "torch", "scikit-learn", "scikit-fuzzy", "tensorflow", "matplotlib"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    with (root / "config.json").open("w", encoding="utf-8") as file:
        json.dump({"config": config, "library_versions": packages, "created_utc": datetime.now(timezone.utc).isoformat()}, file, indent=2)
    with (root / "data_summary.json").open("w", encoding="utf-8") as file:
        json.dump(data_summary, file, indent=2, ensure_ascii=False)
    (root / "RUN_LOG.md").write_text(run_log, encoding="utf-8")

