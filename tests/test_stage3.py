import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.anfis import ANFIS
from src.data import find_db2_label_csv, load_db1_records, load_db2_records
from src.export import METRIC_COLUMNS, export_aggregates
from src.experiments import run_experiments
from src.experiments import ExperimentConfig, _evaluate
import src.experiments as experiments_module
from src.features import extract_and_cache, extract_densenet_logits, extract_paths_and_cache
from src.plots import plot_sample_images
from src.ablations import ABLATION_COLUMNS, _a3_rows, _append_rows, run_ablations


class FakeLogitModel:
    def predict(self, batch, verbose=0):
        # Deterministic 1000-column output; no TensorFlow/ImageNet dependency.
        base = batch.mean(axis=(1, 2, 3), keepdims=False)
        return np.repeat(base[:, None], 1000, axis=1).astype(np.float32)


def test_final_experiment_metrics_use_double_forward():
    rng = np.random.default_rng(88)
    X = torch.tensor(rng.normal(size=(24, 4)).astype(np.float32))
    y = np.tile([0, 1], 12)
    model = ANFIS(torch.zeros(2, 4), torch.ones(2, 4))
    model.P.data.normal_()
    output = _evaluate(model, X, y, (0, 1))
    expected = model.forward_double(X).detach().cpu().numpy()
    np.testing.assert_array_equal(output["y_pred_raw"], expected)


def test_features_fake_model_and_cache(tmp_path):
    rng = np.random.default_rng(11)
    images = rng.random((3, 8, 8, 3), dtype=np.float32)
    model = FakeLogitModel()
    first = extract_densenet_logits(images, batch_size=2, model=model)
    assert first.shape == (3, 1000)
    feat_path = tmp_path / "features.npy"
    label_path = tmp_path / "labels.npy"
    labels = np.array([0, 1, 0])
    features, loaded_labels = extract_and_cache(
        images, feat_path, labels, label_path, model=model, batch_size=2
    )
    np.testing.assert_allclose(features, first)
    np.testing.assert_array_equal(loaded_labels, labels)
    cached, cached_labels = extract_and_cache(
        np.zeros_like(images), feat_path, np.array([1, 1, 1]), label_path, model=model
    )
    np.testing.assert_allclose(cached, first)
    np.testing.assert_array_equal(cached_labels, labels)


def test_metrics_export_schema(tmp_path):
    rows = []
    for model in ("ANFIS", "ANFIS-GA"):
        for split in ("train", "test"):
            rows.append({
                "dataset": "DB2", "model": model, "split": split, "seed": 0,
                "MSE": 0.1, "RMSE": 0.316, "STD": 0.32, "R2": 0.8,
                "accuracy": 0.9, "precision_macro": 0.9, "recall_macro": 0.9,
                "f1_macro": 0.9, "n_features": 3, "n_rules": 2, "n_params": 20,
            })
    export_aggregates(rows, tmp_path, [{
        "dataset": "DB2", "seed": 0, "n_selected": 3,
        "best_fitness": 0.1, "knn_val_acc": 0.9,
    }])
    with (tmp_path / "metrics" / "metrics_all.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        assert next(reader) == METRIC_COLUMNS
        assert len(list(reader)) == 4
    assert (tmp_path / "metrics" / "summary.csv").is_file()
    assert (tmp_path / "stats" / "wilcoxon.csv").is_file()


def test_expected_class_count_mismatch_is_recorded_and_stops(tmp_path):
    X = np.arange(16, dtype=np.float32).reshape(8, 2)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="class counts"):
        run_experiments(
            {"DB2": (X, y)}, tmp_path, seeds=(0,),
            expected_counts={"DB2": {0: 3, 1: 5}},
            config=ExperimentConfig(make_plots=False),
        )
    summary = json.loads((tmp_path / "data_summary.json").read_text(encoding="utf-8"))
    assert summary["datasets"]["DB2"]["class_counts_match"] is False


def test_sample_image_plot_when_raw_images_are_available(tmp_path):
    images = np.zeros((2, 8, 8, 3), dtype=np.float32)
    images[1, :, :, 0] = 1.0
    plot_sample_images(images, np.array([0, 1]), tmp_path)
    assert (tmp_path / "figures" / "sample_images.png").is_file()


def test_dataset_record_adapters_and_count_validation(tmp_path):
    db1 = tmp_path / "db1"
    for name in ("Normal", "Pneumonia", "COVID-19"):
        folder = db1 / name
        folder.mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(folder / "sample.png")
    records = load_db1_records(db1, expected_counts=None)
    assert {r["label"] for r in records} == {1, 2, 3}

    db2 = tmp_path / "db2"
    (db2 / "Tumor").mkdir(parents=True)
    (db2 / "Healthy").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(db2 / "Tumor" / "tumor_a.png")
    Image.new("RGB", (4, 4)).save(db2 / "Healthy" / "healthy_a.png")
    csv_path = db2 / "labels.csv"
    csv_path.write_text("Image,Class\ntumor_a.png,Tumor\nhealthy_a.png,No Tumor\n", encoding="utf-8")
    assert find_db2_label_csv(db2) == csv_path
    auto_records = load_db2_records(db2, expected_counts=None)
    assert len(auto_records) == 2
    records = load_db2_records(db2, csv_path=csv_path, expected_counts=None)
    assert {r["label"] for r in records} == {0, 1}

    summary_path = tmp_path / "results" / "data_summary.json"
    with pytest.raises(ValueError, match="class counts"):
        load_db2_records(db2, csv_path=csv_path, expected_counts={0: 2, 1: 1}, summary_path=summary_path)
    assert summary_path.is_file()


def test_path_feature_extraction_uses_fake_model_and_cache(tmp_path):
    image_paths = []
    for index in range(2):
        path = tmp_path / f"img{index}.png"
        Image.new("RGB", (8, 8), color=(index * 80, 0, 0)).save(path)
        image_paths.append(path)
    features, labels = extract_paths_and_cache(
        image_paths, np.array([0, 1]), tmp_path / "feat.npy", tmp_path / "labels.npy",
        batch_size=1, model=FakeLogitModel(), image_size=(8, 8),
    )
    assert features.shape == (2, 1000)
    np.testing.assert_array_equal(labels, [0, 1])


def test_path_feature_extraction_resumes_after_interruption(tmp_path):
    image_paths = []
    for index in range(3):
        path = tmp_path / f"resume{index}.png"
        Image.new("RGB", (8, 8), color=(index * 60, 0, 0)).save(path)
        image_paths.append(path)

    class InterruptOnSecondBatch(FakeLogitModel):
        def __init__(self):
            self.calls = 0

        def predict(self, batch, verbose=0):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated runtime disconnect")
            return super().predict(batch, verbose)

    feature_path, label_path = tmp_path / "resume_features.npy", tmp_path / "resume_labels.npy"
    labels = np.array([0, 1, 1])
    with pytest.raises(RuntimeError, match="disconnect"):
        extract_paths_and_cache(
            image_paths, labels, feature_path, label_path, batch_size=1,
            image_size=(8, 8), model=InterruptOnSecondBatch(),
        )
    manifest = tmp_path / "resume_features.partial.json"
    assert manifest.is_file()
    assert '"completed": 1' in manifest.read_text(encoding="utf-8")
    resumed, resumed_labels = extract_paths_and_cache(
        image_paths, labels, feature_path, label_path, batch_size=1,
        image_size=(8, 8), model=FakeLogitModel(),
    )
    assert resumed.shape == (3, 1000)
    np.testing.assert_array_equal(resumed_labels, labels)
    assert not manifest.exists()


def test_experiment_passes_sample_labels_alongside_sample_images(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(experiments_module, "plot_all", lambda runs, root: None)

    def capture_sample_plot(images, labels, results_dir, seed=0):
        captured["images"] = np.asarray(images)
        captured["labels"] = np.asarray(labels)

    monkeypatch.setattr(experiments_module, "plot_sample_images", capture_sample_plot)
    rng = np.random.default_rng(92)
    X = rng.normal(size=(40, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    sample_images = np.zeros((2, 8, 8, 3), dtype=np.float32)
    sample_labels = np.array([0, 1])
    config = ExperimentConfig(
        anfis_epochs=1, woa_population_size=2, woa_max_iter=1,
        ga_options={"nPop": 4, "maxit": 1, "pc": 0.5, "pm": 0.5, "mu": 0.1},
        resume=False, make_plots=True,
    )
    run_experiments(
        {"DB2": (X, y)}, tmp_path, seeds=(0,), config=config,
        sample_images={"DB2": (sample_images, sample_labels)},
    )
    assert captured["images"].shape[0] == len(captured["labels"]) == 2
    np.testing.assert_array_equal(captured["labels"], sample_labels)


def test_paper_aligned_run_uses_fixed_woa_budget_and_fcm_ga_start(tmp_path):
    from src.ga import GA_OPERATOR_REVISION

    rng = np.random.default_rng(93)
    X = rng.normal(size=(48, 5)).astype(np.float32)
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(np.int64)
    config = ExperimentConfig(
        anfis_epochs=2,
        woa_population_size=3,
        woa_max_iter=2,
        woa_knn_k=3,
        woa_selected_features={"DB2": 3},
        ga_options={
            "nPop": 4, "maxit": 2, "pc": 0.5, "pm": 0.7,
            "mu": 0.1, "beta": 8, "gamma": 0.7, "init": "anfis",
        },
        ga_initialization="fcm_lse",
        ga_operator_mode="paper_single_point",
        pipeline_version="paper-aligned-test",
        resume=False,
        make_plots=False,
    )
    runs = run_experiments({"DB2": (X, y)}, tmp_path, seeds=(0,), config=config)
    assert len(runs) == 1
    run = runs[0]
    assert run["n_features"] == 3
    assert np.isfinite(run["ga_start_train_rmse"])
    assert np.isfinite(run["ga_initial_train_rmse"])
    assert np.isfinite(run["ga_final_train_rmse"])
    assert run["ga_operator_revision"] == GA_OPERATOR_REVISION
    cache_files = list((tmp_path / ".cache").glob("*.npz"))
    assert any(path.name.startswith("woa_DB2_seed0_") for path in cache_files)
    assert any(path.name.startswith("hybrid_DB2_seed0_") for path in cache_files)
    assert any(path.name.endswith(f"_{GA_OPERATOR_REVISION}.npz") for path in cache_files)
    summary = json.loads((tmp_path / "data_summary.json").read_text(encoding="utf-8"))
    split = summary["datasets"]["DB2"]["splits_by_seed"]["0"]
    assert split["train_size"] + split["test_size"] == len(y)
    assert sum(split["test_class_counts"].values()) == split["test_size"]


def test_ga_diagnostic_replay_does_not_use_test_features(tmp_path):
    from src.diagnostics import replay_ga_with_diagnostics
    from src.data import split_indices

    rng = np.random.default_rng(94)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    y = (X[:, 0] - 0.2 * X[:, 1] > 0).astype(np.int64)
    selected = np.array([0, 1, 3], dtype=np.int64)
    artifact_dir = tmp_path / "mf"
    artifact_dir.mkdir(parents=True)
    np.savez_compressed(
        artifact_dir / "mf_DB2_seed0.npz",
        c_before=np.zeros((2, len(selected)), dtype=np.float32),
        sigma_before=np.ones((2, len(selected)), dtype=np.float32),
        c_after=np.zeros((2, len(selected)), dtype=np.float32),
        sigma_after=np.ones((2, len(selected)), dtype=np.float32),
        feature_idx=selected,
    )
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    train_idx, test_idx = split_indices(y, seed=0, test_size=0.30)
    np.savez_compressed(
        split_dir / "split_DB2_seed0.npz",
        train_idx=train_idx, test_idx=test_idx,
    )
    options = {
        "nPop": 4, "maxit": 2, "pc": 0.5, "pm": 0.7,
        "mu": 0.1, "beta": 8, "gamma": 0.7, "chunk_size": 2,
    }
    rows_a, summary_a = replay_ga_with_diagnostics(
        "DB2", X, y, tmp_path, seed=0, ga_options=options,
    )
    X_changed = X.copy()
    X_changed[test_idx] += 10000.0
    rows_b, summary_b = replay_ga_with_diagnostics(
        "DB2", X_changed, y, tmp_path, seed=0, ga_options=options,
    )
    assert summary_a["outer_test_rows_used"] == 0
    assert summary_a["test_data_used_for_fitting"] is False
    assert summary_a["train_rows_used"] == 42
    assert summary_a["total_crossover_events"] == options["maxit"] * (
        2 * round(options["pc"] * options["nPop"] / 2)
    ) // 2
    assert summary_a["mean_roulette_effective_parent_count"] >= 1.0
    assert summary_a["mean_mutated_genes_attempted_per_individual"] >= 0.0
    assert summary_a["mutation_target"] == "offspring"
    assert summary_a["ga_operator_revision"]
    np.testing.assert_array_equal(
        [row["best_train_rmse"] for row in rows_a],
        [row["best_train_rmse"] for row in rows_b],
    )
    assert summary_a["final_best_train_rmse"] == summary_b["final_best_train_rmse"]


def test_ablation_a3_uses_train_split_and_writes_contract_rows(tmp_path):
    rng = np.random.default_rng(120)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y = np.where(X[:, 0] > 0, 1, 0)
    rows = _a3_rows("DB2", X, y, np.array([0, 1]), 7, ExperimentConfig())
    assert [row["model"] for row in rows] == ["LogisticRegression", "SVM-RBF", "KNN-5"]
    assert all(row["experiment_id"] == "A3" and row["seed"] == 7 for row in rows)
    assert all(0 <= row["accuracy"] <= 1 for row in rows)
    _append_rows(tmp_path, rows)
    with (tmp_path / "ablation" / "ablation_summary.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ABLATION_COLUMNS
        assert len(list(reader)) == 3


def test_main_aggregate_export_preserves_ablation_rows(tmp_path):
    from src.ablations import _append_rows

    sample = {"experiment_id": "A3", "dataset": "DB2", "model": "KNN-5", "seed": 0,
              "MSE": 0.1, "RMSE": 0.316, "STD": 0.32, "R2": 0.8,
              "accuracy": 0.9, "precision_macro": 0.9, "recall_macro": 0.9,
              "f1_macro": 0.9, "note": "synthetic test"}
    _append_rows(tmp_path, [sample])
    export_aggregates([], tmp_path)
    with (tmp_path / "ablation" / "ablation_summary.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert len(list(reader)) == 1


def test_ablation_runner_a3_synthetic_smoke(tmp_path):
    rng = np.random.default_rng(812)
    X = rng.normal(size=(48, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    config = ExperimentConfig(
        anfis_epochs=2, woa_population_size=2, woa_max_iter=1,
        ga_options={"nPop": 4, "maxit": 1, "pc": 0.5, "pm": 0.5, "mu": 0.1},
        resume=False, make_plots=False,
    )
    rows = run_ablations({"DB2": (X, y)}, tmp_path, seed=0,
                         config=config, experiments=("A3",))
    assert len(rows) == 3
    with (tmp_path / "ablation" / "ablation_summary.csv").open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 3
    assert {row["model"] for row in saved} == {"LogisticRegression", "SVM-RBF", "KNN-5"}

