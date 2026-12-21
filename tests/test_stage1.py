import copy
import numpy as np
import pytest
import torch

from src.anfis import ANFIS, flatten, parameter_count, rmse_batch, unflatten
from src.data import assert_no_test_indices, normalize_from_train, split_indices
from src.fcm_init import initialize_fcm
from src.metrics import regression_metrics
from src.train_hybrid import fit_hybrid, lse_step


def test_param_count():
    assert parameter_count(143, 3) == 1290
    assert parameter_count(96, 2) == 578
    assert parameter_count(7, 4) == 4 * 7 * 2 + 4 * 8


def test_wbar_sums_to_one_and_is_stable_at_1000_features():
    rng = np.random.default_rng(8)
    centers = rng.normal(size=(3, 1000)).astype(np.float32)
    sigma = np.exp(rng.normal(size=(3, 1000)).astype(np.float32))
    model = ANFIS(centers, sigma)
    weights = model.wbar(torch.tensor(rng.normal(size=(5, 1000)).astype(np.float32)))
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(5), atol=1e-6, rtol=1e-6)


def test_lse_reduces_loss():
    torch.manual_seed(4)
    X = torch.randn(32, 4)
    y = 1.5 * X[:, 0] - 0.7 * X[:, 2] + 0.2
    model = ANFIS(torch.randn(2, 4), torch.ones(2, 4))
    before = torch.mean((model(X) - y) ** 2).item()
    lse_step(model, X, y)
    after = torch.mean((model(X) - y) ** 2).item()
    assert after <= before + 1e-6


def test_lse_solves_redundant_features_in_double_precision(monkeypatch):
    rng = np.random.default_rng(43)
    base = rng.normal(size=(32, 3)).astype(np.float32)
    X = torch.tensor(np.column_stack([base, base[:, 0], base[:, 1], base[:, 2]]))
    y = torch.tensor((base[:, 0] - 0.4 * base[:, 1]).astype(np.float32))
    model = ANFIS(torch.zeros(2, X.shape[1]), torch.ones(2, X.shape[1]))

    seen_dtypes = []
    original_solve = torch.linalg.solve

    def record_solve_dtype(matrix, rhs):
        seen_dtypes.append(matrix.dtype)
        return original_solve(matrix, rhs)

    monkeypatch.setattr(torch.linalg, "solve", record_solve_dtype)
    loss = lse_step(model, X, y, ridge=1e-6)

    assert seen_dtypes == [torch.float64]
    assert np.isfinite(loss)
    assert torch.isfinite(model.P).all()


def test_no_leakage_and_normalization_uses_training_rows_only():
    with pytest.raises(AssertionError):
        assert_no_test_indices([0, 1, 2], [2, 3])
    X = np.array([[0.0, 2.0], [2.0, 4.0], [1000.0, -500.0]])
    X_scaled, mean, scale, _ = normalize_from_train(X, [0, 1], [2])
    changed_test = X.copy()
    changed_test[2] = [-1e8, 1e8]
    _, changed_mean, changed_scale, _ = normalize_from_train(changed_test, [0, 1], [2])
    np.testing.assert_array_equal(mean, changed_mean)
    np.testing.assert_array_equal(scale, changed_scale)
    np.testing.assert_allclose(X_scaled[:2].mean(axis=0), 0, atol=1e-12)
    assert np.isfinite(X_scaled).all()


def test_fcm_rejects_overlapping_test_indices_before_fitting():
    with pytest.raises(AssertionError):
        initialize_fcm(
            np.ones((3, 2)), np.array([0, 1, 0]), n_rules=2,
            train_indices=[0, 1, 2], test_indices=[2, 3],
        )


def test_fcm_initialization_shapes_and_finite_values():
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(-1, 0.2, (20, 3)), rng.normal(1, 0.2, (20, 3))])
    y = np.repeat([0.0, 1.0], 20)
    centers, sigma = initialize_fcm(
        X, y, n_rules=2, seed=3, train_indices=np.arange(40), test_indices=np.array([40])
    )
    assert centers.shape == sigma.shape == (2, 3)
    assert np.isfinite(centers).all() and np.isfinite(sigma).all()
    assert (sigma >= 1e-3).all()


def test_metrics_known_values():
    result = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))
    assert result["MSE"] == pytest.approx(2 / 3)
    assert result["RMSE"] == pytest.approx(np.sqrt(2 / 3))
    assert result["STD"] == pytest.approx(1.0)
    assert result["R2"] == pytest.approx(0.0)


def test_flatten_roundtrip():
    torch.manual_seed(13)
    model = ANFIS(torch.randn(3, 5), torch.rand(3, 5) + 0.2)
    chromosome = flatten(model)
    c, logsig, P = unflatten(chromosome, 3, 5)
    torch.testing.assert_close(c, model.c)
    torch.testing.assert_close(logsig, model.logsig)
    torch.testing.assert_close(P, model.P)
    assert chromosome.numel() == model.n_params


def test_rmse_batch_matches_single_model():
    torch.manual_seed(7)
    X = torch.randn(9, 3)
    y = torch.randn(9)
    models = [ANFIS(torch.randn(2, 3), torch.rand(2, 3) + 0.5) for _ in range(3)]
    for model in models:
        model.P.data.normal_()
    chromosomes = torch.stack([flatten(model) for model in models])
    actual = rmse_batch(chromosomes, X, y, n_rules=2, chunk_size=2)
    expected = []
    for model in models:
        model64 = copy.deepcopy(model).double()
        expected.append(torch.sqrt(torch.mean((model64(X.double()) - y.double()) ** 2)))
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_rmse_batch_repeated_chromosomes_are_chunk_invariant():
    torch.manual_seed(91)
    X = torch.randn(80, 12)
    y = torch.randn(80)
    model = ANFIS(torch.randn(2, 12), torch.rand(2, 12) + 0.5)
    model.P.data.normal_()
    repeated = flatten(model).repeat(16, 1)

    results = [
        rmse_batch(repeated, X, y, n_rules=2, chunk_size=size)
        for size in (1, 4, 8)
    ]
    assert all(result.dtype == torch.float64 for result in results)
    reference = results[0]
    for result in results[1:]:
        torch.testing.assert_close(result, reference, atol=1e-12, rtol=0)
    for result in results:
        assert float(result.max() - result.min()) <= 1e-12


def test_double_forward_matches_ga_fitness_without_mutating_parameters():
    torch.manual_seed(92)
    X = torch.randn(64, 9)
    y = torch.randn(64)
    model = ANFIS(torch.randn(3, 9), torch.rand(3, 9) + 0.4)
    model.P.data.normal_()
    original_dtypes = (model.c.dtype, model.logsig.dtype, model.P.dtype)
    prediction = model.forward_double(X)
    fitness = rmse_batch(flatten(model), X, y, n_rules=3, chunk_size=8)[0]
    direct_rmse = torch.sqrt(torch.mean((prediction - y.double()) ** 2))
    torch.testing.assert_close(fitness, direct_rmse, atol=1e-12, rtol=1e-12)
    assert (model.c.dtype, model.logsig.dtype, model.P.dtype) == original_dtypes


def test_split_stratified_and_disjoint():
    y = np.repeat([0, 1, 2], [51, 37, 22])
    train, test = split_indices(y, seed=19)
    assert len(np.intersect1d(train, test)) == 0
    assert len(train) + len(test) == len(y)
    for label in np.unique(y):
        expected = 0.30 * np.count_nonzero(y == label)
        assert abs(np.count_nonzero(y[test] == label) - expected) <= 1


def test_test_rmse_is_evaluated_only_on_final_epoch():
    torch.manual_seed(12)
    X = torch.randn(20, 2)
    y = X[:, 0] - 0.5 * X[:, 1]
    model = ANFIS(torch.zeros(2, 2), torch.ones(2, 2))
    _, curve = fit_hybrid(model, X[:15], y[:15], X[15:], y[15:], epochs=3)
    assert np.isnan(curve[0]["test_rmse"])
    assert np.isnan(curve[1]["test_rmse"])
    assert np.isfinite(curve[2]["test_rmse"])

