"""Contract figures with a colorblind-friendly palette and English labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _line_plot(x, y, title, xlabel, ylabel, path: Path, label=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(x, y, color=PALETTE[0], linewidth=1.8, label=label)
    if label:
        ax.legend(frameon=False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.22)
    _save(fig, path)


def plot_run(run: dict, results_dir: str | Path) -> None:
    """Write the per-run convergence, MF, prediction, and confusion figures."""
    root = Path(results_dir) / "figures"
    dataset, seed = run["dataset"], run["seed"]
    woa = run["woa"]
    _line_plot(np.arange(len(woa.convergence)), woa.convergence,
               f"WOA convergence — {dataset}", "Iteration", "Best fitness",
               root / f"woa_convergence_{dataset}.png")
    curve = run["anfis_curve"]
    _line_plot([r["epoch"] for r in curve], [r["train_rmse"] for r in curve],
               f"ANFIS training RMSE — {dataset}", "Epoch", "RMSE",
               root / f"anfis_epoch_rmse_{dataset}.png", label="Train")
    _line_plot(np.arange(1, len(run["ga_curve"]) + 1), run["ga_curve"],
               f"GA convergence — {dataset}", "Iteration", "Best training RMSE",
               root / f"ga_convergence_{dataset}.png")

    feature_count = min(4, len(run["feature_idx"]))
    if feature_count:
        fig, axes = plt.subplots(feature_count, 1, figsize=(7, max(2.3, feature_count * 1.8)), squeeze=False)
        for j, ax in enumerate(axes[:, 0]):
            ax.scatter(run["c_before"][:, j], np.arange(run["n_rules"]), color=PALETTE[0], label="Before", marker="o")
            ax.scatter(run["c_after"][:, j], np.arange(run["n_rules"]), color=PALETTE[1], label="After", marker="x")
            ax.set_ylabel(f"Rule / feature {run['feature_idx'][j]}")
            ax.grid(alpha=0.2)
            if j == 0:
                ax.legend(frameon=False, ncol=2)
        axes[-1, 0].set_xlabel("Membership center (standardized units)")
        fig.suptitle(f"Membership centers before and after — {dataset}")
        _save(fig, root / f"mf_before_after_{dataset}.png")

    for model_label, key in (("ANFIS", "anfis"), ("ANFIS-GA", "ga")):
        pred = run[key]["test"]
        actual = np.asarray(pred["y_true"])
        raw = np.asarray(pred["y_pred_raw"])
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        ax.scatter(actual, raw, s=16, alpha=0.6, color=PALETTE[0])
        low = min(float(actual.min()), float(raw.min()))
        high = max(float(actual.max()), float(raw.max()))
        ax.plot([low, high], [low, high], linestyle="--", color=PALETTE[1])
        ax.set(title=f"Actual vs predicted — {dataset} {model_label}", xlabel="Actual label", ylabel="Raw prediction")
        ax.grid(alpha=0.2)
        _save(fig, root / f"scatter_actual_vs_pred_{dataset}_{model_label}.png")

        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        ax.hist(raw - actual, bins=20, color=PALETTE[2], edgecolor="white")
        ax.set(title=f"Prediction errors — {dataset} {model_label}", xlabel="Prediction error", ylabel="Count")
        ax.grid(axis="y", alpha=0.2)
        _save(fig, root / f"error_hist_{dataset}_{model_label}.png")

        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ConfusionMatrixDisplay(pred["metrics"]["confusion_matrix"], display_labels=run["class_labels"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set(title=f"Confusion matrix — {dataset} {model_label}")
        _save(fig, root / f"confusion_{dataset}_{model_label}.png")


def plot_class_distribution(runs: list[dict], results_dir: str | Path) -> None:
    root = Path(results_dir) / "figures"
    datasets = sorted({run["dataset"] for run in runs})
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    labels = sorted({label for run in runs for label in run["class_labels"]})
    width = 0.8 / max(1, len(datasets))
    x = np.arange(len(labels))
    for i, dataset in enumerate(datasets):
        run = next(r for r in runs if r["dataset"] == dataset)
        counts = [int(np.count_nonzero(run["all_y"] == label)) for label in labels]
        ax.bar(x + i * width, counts, width=width, label=dataset, color=PALETTE[i % len(PALETTE)])
    ax.set(title="Class distribution", xlabel="Class label", ylabel="Sample count", xticks=x + width * (len(datasets) - 1) / 2, xticklabels=labels)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, root / "class_distribution.png")


def plot_sample_images(images: np.ndarray, labels: np.ndarray, results_dir: str | Path, seed: int = 0) -> None:
    """Plot up to three real input images per class when raw images are available."""
    x = np.asarray(images)
    y = np.asarray(labels).reshape(-1)
    if x.ndim != 4 or len(x) != len(y) or x.shape[-1] != 3:
        raise ValueError("images must be an NHWC RGB batch aligned with labels")
    classes = np.unique(y)
    if not len(classes):
        return
    rng = np.random.default_rng(seed)
    selected = [rng.choice(np.flatnonzero(y == cls), size=min(3, np.count_nonzero(y == cls)), replace=False) for cls in classes]
    fig, axes = plt.subplots(len(classes), 3, figsize=(8, max(2.5, 2.2 * len(classes))), squeeze=False)
    for row, (cls, indices) in enumerate(zip(classes, selected)):
        for col in range(3):
            ax = axes[row, col]
            if col < len(indices):
                image = np.clip(x[indices[col]], 0.0, 1.0)
                ax.imshow(image)
                ax.set_title(f"Class {cls}")
            ax.axis("off")
    fig.suptitle("Sample images by class")
    _save(fig, Path(results_dir) / "figures" / "sample_images.png")


def plot_bar_compare(runs: list[dict], results_dir: str | Path) -> None:
    root = Path(results_dir) / "figures"
    for dataset in sorted({r["dataset"] for r in runs}):
        selected = [r for r in runs if r["dataset"] == dataset]
        metrics = [
            [r[k]["test"]["metrics"]["RMSE"] for r in selected]
            for k in ("anfis", "ga")
        ]
        means = [float(np.mean(v)) for v in metrics]
        stds = [float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for v in metrics]
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        ax.bar(["ANFIS", "ANFIS-GA"], means, yerr=stds, capsize=5, color=PALETTE[:2])
        ax.set(title=f"Test RMSE by model — {dataset}", ylabel="RMSE")
        ax.grid(axis="y", alpha=0.2)
        _save(fig, root / f"bar_compare_{dataset}.png")


def plot_all(runs: list[dict], results_dir: str | Path) -> None:
    if not runs:
        return
    plot_class_distribution(runs, results_dir)
    plot_bar_compare(runs, results_dir)
    # Single-run plots share contract names across seeds; the latest run rewrites them.
    for run in runs:
        plot_run(run, results_dir)

