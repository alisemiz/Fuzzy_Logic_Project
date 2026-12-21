"""A1–A6 ablation experiments, kept separate from the main result tables.

The runners accept already extracted feature matrices. In particular, A6 needs
both DenseNet feature matrices produced with the two preprocessing modes.
Nothing in this module changes the configured GA defaults.
"""

from __future__ import annotations

import csv
from itertools import permutations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib.pyplot as plt

from .data import normalize_from_train, split_indices
from .experiments import ExperimentConfig, run_dataset
from .metrics import all_metrics


ABLATION_COLUMNS = [
    "experiment_id", "dataset", "model", "seed", "MSE", "RMSE", "STD", "R2",
    "accuracy", "precision_macro", "recall_macro", "f1_macro", "note",
]


def _test_row(experiment_id: str, dataset: str, model: str, seed: int,
              y_test: np.ndarray, prediction: np.ndarray, labels: np.ndarray,
              note: str) -> dict:
    metric = all_metrics(y_test, prediction, (int(labels.min()), int(labels.max())))
    return {"experiment_id": experiment_id, "dataset": dataset, "model": model,
            "seed": int(seed), **{name: metric[name] for name in ABLATION_COLUMNS[4:-1]},
            "note": note}


def _append_rows(results_dir: str | Path, rows: list[dict]) -> None:
    path = Path(results_dir) / "ablation" / "ablation_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ABLATION_COLUMNS:
                raise ValueError(f"Unexpected ablation CSV columns in {path}")
            existing = list(reader)
    keyed = {(r["experiment_id"], r["dataset"], r["model"], int(r["seed"])): r for r in existing}
    for row in rows:
        key = (row["experiment_id"], row["dataset"], row["model"], int(row["seed"]))
        keyed[key] = row
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ABLATION_COLUMNS)
        writer.writeheader()
        writer.writerows(keyed.values())

    # One compact, seed-level test-RMSE figure per ablation variant.
    figure_dir = Path(results_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({row["experiment_id"] for row in rows})
    for experiment_id in ids:
        selected = [row for row in keyed.values() if row["experiment_id"] == experiment_id]
        labels = [f"{row['dataset']} / {row['model']}" for row in selected]
        values = [float(row["RMSE"]) for row in selected]
        width = max(7, min(14, 0.8 * len(labels)))
        fig, ax = plt.subplots(figsize=(width, 4.5))
        ax.bar(np.arange(len(labels)), values, color="#4477AA")
        ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
        ax.set_ylabel("Test RMSE")
        ax.set_title(experiment_id)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / f"ablation_{experiment_id}.png", dpi=200)
        plt.close(fig)


def _baseline_run(dataset: str, X: np.ndarray, y: np.ndarray, results_dir: str | Path,
                  seed: int, config: ExperimentConfig, n_rules: int | None = None) -> dict:
    return run_dataset(dataset, X, y, results_dir, seed=seed, n_rules=n_rules,
                       config=config, cache_tag="main")


def _run_core(experiment_id: str, dataset: str, X: np.ndarray, y: np.ndarray,
              results_dir: str | Path, seed: int, config: ExperimentConfig,
              *, n_rules: int | None = None, feature_idx: np.ndarray | None = None,
              ga_init: str | None = None, note: str) -> tuple[dict, list[dict]]:
    run = run_dataset(dataset, X, y, results_dir, seed=seed, n_rules=n_rules,
                      config=config, feature_idx_override=feature_idx,
                      ga_init_override=ga_init, cache_tag=experiment_id)
    rows = []
    for model_name, key in (("ANFIS", "anfis"), ("ANFIS-GA", "ga")):
        output = run[key]["test"]
        rows.append(_test_row(experiment_id, dataset, model_name, seed,
                              output["y_true"], output["y_pred_raw"],
                              np.asarray(run["class_labels"]), note))
    return run, rows


def _a3_rows(dataset: str, X: np.ndarray, y: np.ndarray, feature_idx: np.ndarray,
             seed: int, config: ExperimentConfig) -> list[dict]:
    train_idx, test_idx = split_indices(y, seed=seed, test_size=config.test_size)
    X_scaled, _, _, _ = normalize_from_train(X, train_idx, test_idx)
    X_train, X_test = X_scaled[train_idx][:, feature_idx], X_scaled[test_idx][:, feature_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    estimators = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=seed),
        "SVM-RBF": SVC(kernel="rbf"),
        "KNN-5": KNeighborsClassifier(n_neighbors=5),
    }
    rows = []
    for name, estimator in estimators.items():
        estimator.fit(X_train, y_train)
        prediction = estimator.predict(X_test)
        rows.append(_test_row("A3", dataset, name, seed, y_test,
                              prediction.astype(np.float64), np.unique(y),
                              "Train-only z-score; WOA feature subset; labels scored by rounded ordinal metrics."))
    return rows


def run_ablations(
    datasets: dict[str, tuple[np.ndarray, np.ndarray]],
    results_dir: str | Path,
    *,
    seed: int = 0,
    config: ExperimentConfig | None = None,
    experiments: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5"),
    keras_datasets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[dict]:
    """Execute selected ablations for one seed and append only test metrics.

    A6 is enabled when ``keras_datasets`` provides corresponding features. The
    arrays must be aligned row-for-row with ``datasets`` and use Keras
    DenseNet preprocessing; this function cannot infer or verify that history.
    """
    config = config or ExperimentConfig()
    requested = tuple(dict.fromkeys(experiments))
    unknown = set(requested) - {"A1", "A2", "A3", "A4", "A5", "A6"}
    if unknown:
        raise ValueError(f"Unknown ablation IDs: {sorted(unknown)}")
    if "A6" in requested and keras_datasets is None:
        raise ValueError("A6 requires keras_datasets feature matrices")
    all_rows: list[dict] = []

    for dataset, (X_input, y_input) in datasets.items():
        X = np.asarray(X_input, dtype=np.float32)
        y = np.asarray(y_input).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError(f"Invalid feature matrix/labels for {dataset}")
        baseline = _baseline_run(dataset, X, y, results_dir, seed, config)
        selected = baseline["feature_idx"]

        if "A1" in requested:
            # Explicitly compare the 1000-logit/full input against train-only WOA.
            full_idx = np.arange(X.shape[1], dtype=np.int64)
            _, rows = _run_core("A1-no-WOA", dataset, X, y, results_dir, seed,
                                config, feature_idx=full_idx,
                                note="No WOA; all extracted features retained.")
            all_rows.extend(rows)
            for model_name, key in (("ANFIS", "anfis"), ("ANFIS-GA", "ga")):
                output = baseline[key]["test"]
                all_rows.append(_test_row("A1-WOA", dataset, model_name, seed,
                                          output["y_true"], output["y_pred_raw"],
                                          np.asarray(baseline["class_labels"]),
                                          "Train-only WOA selected feature subset."))

        if "A2" in requested:
            random_run, rows = _run_core("A2-random", dataset, X, y, results_dir,
                                         seed, config, feature_idx=selected,
                                         ga_init="random", note="GA initialized uniformly within parameter bounds.")
            all_rows.append(next(row for row in rows if row["model"] == "ANFIS-GA"))
            initialization_note = (
                "GA initialized around FCM premise parameters with one training-only LSE consequent solve."
                if config.ga_initialization == "fcm_lse"
                else "GA initialized around hybrid-trained ANFIS."
            )
            init_variant = "A2-fcm-lse" if config.ga_initialization == "fcm_lse" else "A2-anfis"
            all_rows.append(_test_row(init_variant, dataset, "ANFIS-GA", seed,
                                      baseline["ga"]["test"]["y_true"],
                                      baseline["ga"]["test"]["y_pred_raw"],
                                      np.asarray(baseline["class_labels"]),
                                      initialization_note))

        if "A3" in requested:
            all_rows.extend(_a3_rows(dataset, X, y, selected, seed, config))

        if "A4" in requested:
            for rules in (2, 3, 4, 5):
                _, rows = _run_core(f"A4-R{rules}", dataset, X, y, results_dir,
                                    seed, config, n_rules=rules, feature_idx=selected,
                                    note=f"Number of fuzzy rules: {rules}.")
                all_rows.extend(rows)

        if "A5" in requested and dataset == "DB1":
            labels = np.sort(np.unique(y))
            if len(labels) != 3:
                raise ValueError("A5 requires exactly three DB1 class labels")
            for order in permutations(labels.tolist()):
                mapping = dict(zip(labels.tolist(), order))
                y_permuted = np.asarray([mapping[int(label)] for label in y], dtype=np.int64)
                perm_id = "A5-map-" + "".join(str(int(v)) for v in order)
                _, rows = _run_core(perm_id, dataset, X, y_permuted, results_dir,
                                    seed, config,
                                    note=f"Ordinal target coding mapping: {mapping}.")
                all_rows.extend(rows)

        if "A6" in requested:
            if dataset not in keras_datasets:
                raise ValueError(f"A6 has no Keras-preprocessed features for {dataset}")
            X_keras, y_keras = keras_datasets[dataset]
            X_keras = np.asarray(X_keras, dtype=np.float32)
            y_keras = np.asarray(y_keras).reshape(-1)
            if X_keras.shape != X.shape or not np.array_equal(y_keras, y):
                raise ValueError(f"A6 features/labels for {dataset} are not row-aligned")
            for tag, matrix in (("A6-div255", X), ("A6-keras", X_keras)):
                _, rows = _run_core(tag, dataset, matrix, y, results_dir, seed,
                                    config, note=f"DenseNet preprocessing: {tag.removeprefix('A6-')}.")
                all_rows.extend(rows)

    _append_rows(results_dir, all_rows)
    return all_rows

