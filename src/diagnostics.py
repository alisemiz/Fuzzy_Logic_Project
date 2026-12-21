"""Training-only diagnostics for replaying a saved ANFIS-GA run."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from .anfis import ANFIS, flatten, rmse_batch
from .data import split_indices
from .ga import GA_OPERATOR_REVISION, run_ga
from .train_hybrid import lse_step


def replay_ga_with_diagnostics(
    dataset: str,
    X: np.ndarray,
    y: np.ndarray,
    results_dir: str | Path,
    *,
    seed: int = 0,
    test_size: float = 0.30,
    ridge: float = 1e-6,
    ga_options: dict | None = None,
    operator_mode: str = "paper_single_point",
    device: str | None = None,
) -> tuple[list[dict], dict]:
    """Replay GA from the saved FCM state, using only that seed's train rows.

    The saved WOA feature indices and pre-GA FCM premise parameters are read
    from the result bundle. Outer test rows are never normalized, transformed,
    passed to LSE, or passed to GA.
    """
    root = Path(results_dir)
    dataset = str(dataset)
    if dataset not in {"DB1", "DB2"}:
        raise ValueError("dataset must be 'DB1' or 'DB2'")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2-D matrix aligned with y")

    artifact_path = root / "mf" / f"mf_{dataset}_seed{seed}.npz"
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved FCM/WOA artifact is missing: {artifact_path}")
    with np.load(artifact_path, allow_pickle=False) as artifact:
        feature_idx = np.asarray(artifact["feature_idx"], dtype=np.int64)
        centers = np.asarray(artifact["c_before"], dtype=np.float32)
        sigmas = np.asarray(artifact["sigma_before"], dtype=np.float32)
    if (feature_idx.ndim != 1 or not len(feature_idx)
            or np.any(feature_idx < 0) or np.any(feature_idx >= X.shape[1])
            or len(np.unique(feature_idx)) != len(feature_idx)):
        raise ValueError("Saved feature indices are invalid for X")
    if centers.ndim != 2 or centers.shape != sigmas.shape or centers.shape[1] != len(feature_idx):
        raise ValueError("Saved FCM premise dimensions do not match the selected features")

    train_idx, test_idx = split_indices(y, seed=seed, test_size=test_size)
    split_path = root / "splits" / f"split_{dataset}_seed{seed}.npz"
    if split_path.is_file():
        with np.load(split_path, allow_pickle=False) as saved_split:
            saved_train = np.asarray(saved_split["train_idx"], dtype=np.int64)
            saved_test = np.asarray(saved_split["test_idx"], dtype=np.int64)
        if not np.array_equal(saved_train, train_idx) or not np.array_equal(saved_test, test_idx):
            raise ValueError("Recreated split does not match the saved experiment split")
        train_idx = saved_train
    # Fit scaling only from outer training rows; do not transform held-out rows.
    X64 = X.astype(np.float64, copy=False)
    train_raw = X64[train_idx]
    mean = train_raw.mean(axis=0)
    scale = train_raw.std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    X_train = ((train_raw - mean) / scale)[:, feature_idx].astype(np.float32)
    y_train = y[train_idx].astype(np.float32)

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ANFIS(centers, sigmas).to(target_device)
    X_train_t = torch.as_tensor(X_train, dtype=torch.float32, device=target_device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=target_device)
    lse_step(model, X_train_t, y_train_t, ridge=ridge)
    with torch.no_grad():
        fcm_lse_train_rmse = float(rmse_batch(
            flatten(model), X_train_t, y_train_t, model.n_rules, chunk_size=1,
        )[0].cpu())

    options = dict(ga_options or {})
    options.pop("operator_mode", None)
    options.pop("collect_diagnostics", None)
    options.setdefault("init", "anfis")
    ga_result = run_ga(
        model, X_train_t, y_train_t, seed=seed,
        operator_mode=operator_mode, collect_diagnostics=True, **options,
    )
    diagnostic_rows = ga_result.diagnostic_rows
    if diagnostic_rows is None:
        raise RuntimeError("GA diagnostic telemetry was not collected")

    generation_rows = diagnostic_rows[1:]
    improved_generations = sum(
        float(row["best_train_rmse"]) < float(row["previous_best_rmse"]) - 1e-12
        for row in generation_rows
    )
    offspring_better_generations = sum(int(row["offspring_better_count"]) > 0 for row in generation_rows)
    mutated_candidate_better_generations = sum(
        int(row["mutated_candidate_better_count"]) > 0 for row in generation_rows
    )
    offspring_better_than_pair_generations = sum(
        int(row["offspring_better_than_pair_best_parent_count"]) > 0 for row in generation_rows
    )
    mutated_candidates_better_than_source_generations = sum(
        int(row["mutated_candidate_better_than_source_count"]) > 0 for row in generation_rows
    )
    crossover_cut_counts = {
        "center_block": int(sum(int(row["crossover_cut_in_center_count"]) for row in generation_rows)),
        "log_sigma_block": int(sum(int(row["crossover_cut_in_logsigma_count"]) for row in generation_rows)),
        "consequent_block": int(sum(int(row["crossover_cut_in_consequent_count"]) for row in generation_rows)),
        "block_boundary": int(sum(int(row["crossover_cut_at_block_boundary_count"]) for row in generation_rows)),
    }
    # Block-boundary cuts are already included in one of the three block
    # categories; count the disjoint block categories only for the total.
    total_crossover_events = int(sum(
        crossover_cut_counts[name]
        for name in ("center_block", "log_sigma_block", "consequent_block")
    ))
    finite_effective_parent_counts = np.asarray(
        [float(row["roulette_effective_parent_count"]) for row in generation_rows], dtype=np.float64
    )
    finite_effective_parent_counts = finite_effective_parent_counts[
        np.isfinite(finite_effective_parent_counts)
    ]

    saved_curve_path = root / "curves" / f"ga_cost_{dataset}_seed{seed}.csv"
    saved_curve = None
    max_saved_curve_abs_diff = None
    if saved_curve_path.is_file():
        with saved_curve_path.open(newline="", encoding="utf-8") as handle:
            saved_curve = np.asarray(
                [float(row["best_train_rmse"]) for row in csv.DictReader(handle)],
                dtype=np.float64,
            )
        if saved_curve.shape == ga_result.convergence.shape:
            max_saved_curve_abs_diff = float(np.max(np.abs(saved_curve - ga_result.convergence)))

    summary = {
        "dataset": dataset,
        "seed": int(seed),
        "train_rows_used": int(len(train_idx)),
        "outer_test_rows_used": 0,
        "n_features": int(len(feature_idx)),
        "n_rules": int(model.n_rules),
        "ga_generations": int(len(ga_result.convergence)),
        "ga_operator_revision": (
            GA_OPERATOR_REVISION if operator_mode == "paper_single_point" else "legacy"
        ),
        "mutation_target": diagnostic_rows[-1]["mutation_target"],
        "fcm_lse_train_rmse": fcm_lse_train_rmse,
        "initial_population_best_train_rmse": float(ga_result.initial_train_rmse),
        "final_best_train_rmse": float(ga_result.best_train_rmse),
        "accepted_best_improvement_generations": int(improved_generations),
        "generations_with_better_offspring": int(offspring_better_generations),
        "generations_with_better_mutated_candidates": int(mutated_candidate_better_generations),
        "generations_with_offspring_better_than_pair_best_parent": int(offspring_better_than_pair_generations),
        "generations_with_mutated_candidates_better_than_source": int(
            mutated_candidates_better_than_source_generations
        ),
        "mean_roulette_effective_parent_count": (
            float(finite_effective_parent_counts.mean()) if len(finite_effective_parent_counts) else None
        ),
        "mean_selected_parent_unique_count": float(np.mean([
            int(row["selected_parent_unique_count"]) for row in generation_rows
        ])) if generation_rows else None,
        "median_selected_parent_max_share": float(np.median([
            float(row["selected_parent_max_share"]) for row in generation_rows
        ])) if generation_rows else None,
        "mean_mutated_genes_attempted_per_individual": float(np.mean([
            float(row["mean_mutated_genes_attempted"]) for row in generation_rows
        ])) if generation_rows else None,
        "mean_mutated_genes_changed_per_individual": float(np.mean([
            float(row["mean_mutated_genes_changed"]) for row in generation_rows
        ])) if generation_rows else None,
        "mean_mutated_individual_count": float(np.mean([
            int(row["mutated_individual_count"]) for row in generation_rows
        ])) if generation_rows else None,
        "crossover_cut_counts": crossover_cut_counts,
        "total_crossover_events": total_crossover_events,
        "distinct_cost_values_in_replay_curve": int(len(np.unique(ga_result.convergence))),
        "initial_population_unique_genomes": int(diagnostic_rows[0]["population_unique_genomes"]),
        "last_snapshot_population_unique_genomes": int(diagnostic_rows[-1]["population_unique_genomes"]),
        "saved_curve_rows": int(len(saved_curve)) if saved_curve is not None else None,
        "replay_vs_saved_curve_max_abs_difference": max_saved_curve_abs_diff,
        "device": str(target_device),
        "test_data_used_for_fitting": False,
    }
    return diagnostic_rows, summary
