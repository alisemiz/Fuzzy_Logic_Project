import inspect

import numpy as np
import pytest
import torch

from src.anfis import ANFIS
from src.ga import _single_point_crossover, run_ga
from src.woa import binary_woa


def test_woa_train_only_shape_and_convergence():
    rng = np.random.default_rng(30)
    X = rng.normal(size=(70, 8)).astype(np.float32)
    y = (X[:, 0] + X[:, 2] > 0).astype(np.int64)
    result = binary_woa(
        X, y, seed=5, population_size=5, max_iter=4,
        train_indices=np.arange(70), test_indices=np.array([70]),
    )
    assert result.mask.shape == (8,)
    assert result.convergence.shape == (5,)
    assert np.all(np.diff(result.convergence) <= 1e-12)
    assert result.n_selected == int(result.mask.sum())
    assert 0.0 <= result.knn_val_acc <= 1.0


def test_woa_rejects_test_indices_in_training_indices():
    X = np.ones((20, 3), dtype=np.float32)
    y = np.tile([0, 1], 10)
    with pytest.raises(AssertionError):
        binary_woa(X, y, population_size=3, max_iter=1,
                   train_indices=np.arange(20), test_indices=np.array([19, 20]))


def test_woa_exact_feature_budget():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(80, 12)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    result = binary_woa(X, y, seed=3, population_size=4, max_iter=2,
                        knn_k=3, n_selected=5)
    assert result.n_selected == 5
    assert int(result.mask.sum()) == 5


def test_paper_text_single_point_crossover():
    parent1 = np.array([1.0, 2.0, 3.0, 4.0])
    parent2 = np.array([9.0, 8.0, 7.0, 6.0])
    child1, child2 = _single_point_crossover(parent1, parent2, cut=2)
    np.testing.assert_array_equal(child1, [1.0, 2.0, 7.0, 6.0])
    np.testing.assert_array_equal(child2, [9.0, 8.0, 3.0, 4.0])


def test_ga_elitism():
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    X = torch.tensor(rng.normal(size=(36, 4)), dtype=torch.float32)
    y = (X[:, 0] - X[:, 1] > 0).float()
    model = ANFIS(torch.zeros(2, 4), torch.ones(2, 4))
    result = run_ga(model, X, y, seed=10, nPop=6, maxit=5, pc=0.5, pm=0.5, mu=0.2, chunk_size=3)
    assert result.convergence.shape == (5,)
    assert np.all(np.diff(result.convergence) <= 1e-7)
    assert result.best_train_rmse == pytest.approx(result.convergence[-1])
    assert result.theta.shape == (model.n_params,)
    assert np.isfinite(result.initial_train_rmse)


def test_ga_paper_operator_mode_smoke():
    rng = np.random.default_rng(22)
    X = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float32)
    y = (X[:, 0] - X[:, 1] > 0).float()
    model = ANFIS(torch.zeros(2, 3), torch.ones(2, 3))
    result = run_ga(
        model, X, y, seed=5, operator_mode="paper_single_point",
        nPop=6, maxit=3, pc=0.5, pm=0.7, mu=0.1, beta=8, gamma=0.7,
        collect_diagnostics=True,
    )
    assert result.convergence.shape == (3,)
    assert np.isfinite(result.convergence).all()
    assert np.all(np.diff(result.convergence) <= 1e-7)
    assert result.best_train_rmse <= result.initial_train_rmse + 1e-7
    assert result.diagnostic_rows is not None
    expected_children = 2 * round(0.5 * 6 / 2)
    expected_mutated_children = round(0.7 * expected_children)
    for row in result.diagnostic_rows[1:]:
        assert row["mutation_target"] == "offspring"
        assert row["mutation_source_population_size"] == expected_children
        assert row["mutated_individual_count"] == expected_mutated_children
        assert row["candidate_pool_size"] == 6 + expected_children


def test_ga_diagnostic_telemetry_does_not_change_search():
    rng = np.random.default_rng(23)
    X = torch.tensor(rng.normal(size=(42, 4)), dtype=torch.float32)
    y = (X[:, 0] - X[:, 2] > 0).float()
    c = torch.zeros(2, 4)
    sigma = torch.ones(2, 4)
    plain = ANFIS(c, sigma)
    observed = ANFIS(c, sigma)
    options = {
        "seed": 17, "operator_mode": "paper_single_point", "nPop": 6,
        "maxit": 4, "pc": 0.5, "pm": 0.7, "mu": 0.1,
        "beta": 8, "gamma": 0.7, "chunk_size": 3,
    }
    result_plain = run_ga(plain, X, y, **options)
    result_observed = run_ga(observed, X, y, collect_diagnostics=True, **options)
    np.testing.assert_array_equal(result_plain.theta, result_observed.theta)
    np.testing.assert_array_equal(result_plain.convergence, result_observed.convergence)
    assert result_observed.diagnostic_rows is not None
    assert len(result_observed.diagnostic_rows) == options["maxit"] + 1
    assert result_observed.diagnostic_rows[0]["generation"] == 0
    assert result_observed.diagnostic_rows[-1]["generation"] == options["maxit"]
    assert result_observed.diagnostic_rows[0]["population_unique_genomes"] >= 1
    assert result_observed.diagnostic_rows[-1]["population_unique_genomes"] >= 1
    first_generation = result_observed.diagnostic_rows[1]
    assert 1 <= first_generation["selected_parent_unique_count"] <= options["nPop"]
    assert 1.0 <= first_generation["roulette_effective_parent_count"] <= options["nPop"]
    assert 0.0 < first_generation["roulette_max_probability"] <= 1.0
    assert first_generation["mean_mutated_genes_attempted"] >= 0.0
    assert first_generation["mean_mutated_genes_changed"] >= 0.0
    assert first_generation["mutation_target"] == "offspring"
    assert first_generation["mutated_individual_count"] == round(0.7 * 4)
    assert first_generation["candidate_pool_size"] == 6 + 4
    assert (
        first_generation["crossover_cut_in_center_count"]
        + first_generation["crossover_cut_in_logsigma_count"]
        + first_generation["crossover_cut_in_consequent_count"]
        == round(options["pc"] * options["nPop"] / 2)
    )
    assert first_generation["crossover_cut_at_block_boundary_count"] <= round(
        options["pc"] * options["nPop"] / 2
    )


def test_ga_random_initialization_smoke():
    X = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([0.0, 1.0, 1.0, 1.0])
    model = ANFIS(torch.zeros(2, 2), torch.ones(2, 2))
    result = run_ga(model, X, y, seed=1, init="random", nPop=4, maxit=2, pc=0.5, pm=0.5)
    assert np.isfinite(result.best_train_rmse)


def test_paper_ga_defaults_are_kept():
    defaults = inspect.signature(run_ga).parameters
    assert defaults["nPop"].default == 25
    assert defaults["maxit"].default == 1000
    assert defaults["pc"].default == 0.4
    assert defaults["pm"].default == 0.7
    assert defaults["mu"].default == 0.1
    assert defaults["beta"].default == 8.0
    assert defaults["gamma"].default == 0.7

