"""Binary Whale Optimization Algorithm for train-only feature selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from .data import assert_no_test_indices


@dataclass(frozen=True)
class WOAResult:
    mask: np.ndarray
    convergence: np.ndarray
    n_selected: int
    best_fitness: float
    knn_val_acc: float


def binary_woa(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 0,
    population_size: int = 20,
    max_iter: int = 100,
    knn_k: int = 5,
    n_selected: int | None = None,
    train_indices=None,
    test_indices=None,
) -> WOAResult:
    """Select features using a stratified 80/20 holdout internal to training.

    The caller supplies only its outer training split. Optional global indices
    allow an explicit assertion that the outer test split is excluded. When
    ``n_selected`` is provided, each continuous whale position is projected to
    its top-k coordinates so the selected feature budget is exact.
    """
    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train).reshape(-1)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X_train must be a finite 2-D matrix aligned with y_train")
    if population_size < 2 or max_iter < 1 or knn_k < 1:
        raise ValueError("population_size >= 2, max_iter >= 1, and knn_k >= 1 are required")
    if train_indices is not None or test_indices is not None:
        if train_indices is None or test_indices is None:
            raise ValueError("Pass both train_indices and test_indices for leakage assertions")
        assert_no_test_indices(train_indices, test_indices)
        if len(train_indices) != len(X):
            raise ValueError("train_indices must map one-to-one to X_train rows")
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2 or np.min(counts) < 2:
        raise ValueError("WOA needs at least two classes and two samples per class")

    idx = np.arange(len(y))
    fit_idx, val_idx = train_test_split(
        idx, test_size=0.20, random_state=seed, stratify=y
    )
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]
    if n_selected is not None and not 1 <= int(n_selected) <= n_features:
        raise ValueError("n_selected must be between 1 and the input feature count")
    positions = rng.uniform(0.0, 1.0, size=(population_size, n_features))
    best_position = positions[0].copy()
    best_mask = np.ones(n_features, dtype=bool)
    best_fitness = np.inf
    best_acc = 0.0
    convergence = []

    def evaluate(position: np.ndarray) -> tuple[float, np.ndarray, float]:
        if n_selected is None:
            probabilities = 1.0 / (1.0 + np.exp(-np.clip(10.0 * (position - 0.5), -60, 60)))
            mask = rng.random(n_features) < probabilities
        else:
            # The article reports the final subset sizes (143 and 96), but
            # does not specify a fixed-cardinality binary projection. Top-k is
            # the documented deterministic projection used by the paper mode.
            chosen = np.argsort(position, kind="stable")[-int(n_selected):]
            mask = np.zeros(n_features, dtype=bool)
            mask[chosen] = True
        if not mask.any():
            return 1.0, mask, 0.0
        classifier = KNeighborsClassifier(n_neighbors=min(knn_k, len(fit_idx)), n_jobs=-1)
        classifier.fit(X[fit_idx][:, mask], y[fit_idx])
        accuracy = float(classifier.score(X[val_idx][:, mask], y[val_idx]))
        fitness = 0.99 * (1.0 - accuracy) + 0.01 * (int(mask.sum()) / n_features)
        return float(fitness), mask, accuracy

    for position in positions:
        fitness, mask, accuracy = evaluate(position)
        if fitness < best_fitness or (fitness == best_fitness and mask.any() and not best_mask.any()):
            best_fitness, best_position, best_mask, best_acc = fitness, position.copy(), mask, accuracy
    convergence.append(float(best_fitness))

    for iteration in range(max_iter):
        a = 2.0 - 2.0 * (iteration / max_iter)
        updated = np.empty_like(positions)
        for i, current in enumerate(positions):
            r1, r2, p = rng.random(3)
            A = 2.0 * a * r1 - a
            C = 2.0 * r2
            if p < 0.5:
                if abs(A) < 1.0:
                    distance = np.abs(C * best_position - current)
                    candidate = best_position - A * distance
                else:
                    random_whale = positions[rng.integers(population_size)]
                    distance = np.abs(C * random_whale - current)
                    candidate = random_whale - A * distance
            else:
                distance = np.abs(best_position - current)
                spiral_l = rng.uniform(-1.0, 1.0)
                candidate = distance * np.exp(spiral_l) * np.cos(2.0 * np.pi * spiral_l) + best_position
            updated[i] = np.clip(candidate, 0.0, 1.0)

        positions = updated
        for position in positions:
            fitness, mask, accuracy = evaluate(position)
            if fitness < best_fitness or (fitness == best_fitness and mask.any() and not best_mask.any()):
                best_fitness, best_position, best_mask, best_acc = fitness, position.copy(), mask, accuracy
        convergence.append(float(best_fitness))

    return WOAResult(
        mask=best_mask.astype(bool),
        convergence=np.asarray(convergence, dtype=np.float64),
        n_selected=int(best_mask.sum()),
        best_fitness=float(best_fitness),
        knn_val_acc=float(best_acc),
    )

