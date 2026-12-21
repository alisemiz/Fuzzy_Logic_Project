import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from src.anfis import ANFIS, flatten
from src.data import split_indices
from src.experiments import _cache_key
from src.ga import GA_OPERATOR_REVISION
from src.inference_bundle import load_model_bundle, verify_model_bundle
from src.inference_export import _experiment_config, export_model_bundle


def _write_prediction_csv(path, labels, raw_scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = np.clip(np.rint(raw_scores), int(labels.min()), int(labels.max())).astype(int)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y_true", "y_pred_raw", "y_pred_cls"])
        writer.writerows(zip(labels, raw_scores, classes, strict=True))


def _build_model(n_rules, n_features, variant, min_label):
    rng = np.random.default_rng(42 + variant)
    centers = rng.normal(0.0, 0.1, (n_rules, n_features)).astype(np.float32)
    scales = np.full_like(centers, 1.2)
    model = ANFIS(centers, scales)
    with torch.no_grad():
        model.P[:, 0] = 0.2 + 0.15 * variant
        model.P[:, 1] = -0.08
        model.P[:, -1] = torch.linspace(0.2 + variant + min_label, 0.4 + variant + min_label, n_rules)
    return model


def _archive_model_outputs(model, features, test_idx, feature_idx, mean, scale):
    inputs = ((features[test_idx].astype(np.float64) - mean) / scale)[:, feature_idx]
    return model.forward_double(torch.tensor(inputs, dtype=torch.float32)).detach().numpy()


def _config_dict():
    return {
        "real_kaggle_data_used": True,
        "pipeline_version": "paper-aligned-v1",
        "seeds": [0, 1, 2, 3, 4],
        "split": {"method": "stratified", "test_size": 0.30},
        "feature_extraction": {
            "model": "DenseNet201", "weights": "imagenet", "output": "1000-D pre-softmax logits",
            "preprocess": "div255", "image_size": [224, 224], "batch_size": 64,
        },
        "woa": {
            "population_size": 20, "max_iter": 100, "knn_k": 5,
            "selected_features": {"DB1": 143, "DB2": 96},
        },
        "fcm": {"m": 2.0, "error": 1e-5, "maxiter": 100},
        "anfis": {"rules": {"DB1": 3, "DB2": 2}, "epochs": 1000, "learning_rate": .01, "ridge": 1e-6},
        "ga": {
            "nPop": 25, "maxit": 1000, "pc": 0.4, "pm": 0.7, "mu": 0.1, "beta": 8, "gamma": 0.7,
            "chunk_size": 8, "crossover": "single-point", "operator_revision": GA_OPERATOR_REVISION,
        },
    }


def _archive_dataset(dataset, result_dir, features_dir, cache_dir, config):
    seed = 0
    rng = np.random.default_rng(83)
    logits = rng.normal(0.6, 0.4, (24, 1000)).astype(np.float32)
    classes = [1, 2, 3] if dataset == "DB1" else [0, 1]
    y = np.tile(classes, 24 // len(classes))
    train_idx, test_idx = split_indices(y, seed=seed)
    n_features = config.woa_selected_features[dataset]
    feature_idx = np.arange(3, 3 + n_features * 5, 5)
    logits[train_idx, feature_idx[1]] = 0.5
    logits[test_idx, feature_idx[1]] = 2.0
    train = logits[train_idx].astype(np.float64)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0

    np.save(features_dir / f"feat_{dataset}.npy", logits, allow_pickle=False)
    np.save(features_dir / f"labels_{dataset}.npy", y, allow_pickle=False)
    np.savez_compressed(result_dir / "splits" / f"split_{dataset}_seed{seed}.npz", train_idx=train_idx, test_idx=test_idx)
    np.savez_compressed(
        cache_dir / f"normalization_{dataset}_seed{seed}.npz",
        mean=np.full(1000, -2.0), scale=np.full(1000, 9.0),
    )

    n_rules = len(classes)
    base = _build_model(n_rules, n_features, 0, classes[0])
    ga = _build_model(n_rules, n_features, 1, classes[0])
    cache_id = _cache_key(dataset, seed, logits, y, n_rules, config, "cpu")
    stem = f"{dataset}_seed{seed}_{cache_id}"
    mask = np.zeros(1000, dtype=bool)
    mask[feature_idx] = True
    np.savez_compressed(
        result_dir / "mf" / f"mf_{dataset}_seed{seed}.npz", feature_idx=feature_idx,
        c_after=ga.c.detach().numpy(), sigma_after=torch.exp(ga.logsig).detach().numpy(),
    )
    np.savez_compressed(cache_dir / f"woa_{stem}.npz", mask=mask)
    hybrid_path = cache_dir / f"hybrid_{stem}.npz"
    ga_path = cache_dir / f"ga_{stem}_{GA_OPERATOR_REVISION}.npz"
    np.savez_compressed(
        hybrid_path, c=base.c.detach().numpy(), logsig=base.logsig.detach().numpy(), P=base.P.detach().numpy(),
    )
    np.savez_compressed(ga_path, theta=flatten(ga).numpy().astype(np.float64))

    scores = {}
    for name, model in (("ANFIS", base), ("ANFIS-GA", ga)):
        scores[name] = _archive_model_outputs(model, logits, test_idx, feature_idx, mean, scale)
        _write_prediction_csv(result_dir / "predictions" / f"{dataset}_{name}_seed{seed}_test.csv", y[test_idx], scores[name])

    return {
        "logits": logits, "classes": classes, "train_idx": train_idx, "test_idx": test_idx,
        "feature_idx": feature_idx, "mean": mean, "scale": scale,
        "ga_path": ga_path, "scores": scores,
    }


def _make_reference_zip(result_dir, reference_zip):
    with ZipFile(reference_zip, "w") as archive:
        for path in result_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(result_dir.parent).as_posix())


@pytest.fixture
def archived_run(tmp_path):
    """Store synthetic equivalents of both seed 0 runs and the reference ZIP."""
    project_dir = tmp_path / "drive" / "Fuzzy_Pro"
    features_dir = project_dir / "features"
    cache_dir = project_dir / "results_paper_aligned_offspring_mutation" / ".cache"
    result_dir = tmp_path / "results"
    for folder in (features_dir, cache_dir, result_dir / "mf", result_dir / "splits"):
        folder.mkdir(parents=True)
    config = _config_dict()
    (result_dir / "config.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    datasets = {
        dataset: _archive_dataset(dataset, result_dir, features_dir, cache_dir, _experiment_config(config))
        for dataset in ("DB1", "DB2")
    }
    reference_zip = tmp_path / "reference.zip"
    _make_reference_zip(result_dir, reference_zip)
    return {
        "project_dir": project_dir, "result_dir": result_dir, "datasets": datasets,
        "reference_zip": reference_zip, "output_zip": tmp_path / "model_bundle.zip",
    }


def _export(run):
    return export_model_bundle(run["project_dir"], run["reference_zip"], run["output_zip"])


def test_exported_bundle_replays_both_models_on_held_out_logits(archived_run):
    manifest = _export(archived_run)
    output_zip = archived_run["output_zip"]
    assert set(manifest["datasets"]) == {"DB1", "DB2"}
    assert set(verify_model_bundle(output_zip, archived_run["reference_zip"])) == {"DB1", "DB2"}

    for dataset, reference in archived_run["datasets"].items():
        model = load_model_bundle(output_zip, dataset)
        # The deliberately stale normalization cache and altered test-column values
        # must not affect train-only mean or scale, even in a constant train column.
        np.testing.assert_array_equal(model.mean, reference["mean"])
        np.testing.assert_array_equal(model.scale, reference["scale"])
        np.testing.assert_array_equal(model.feature_idx, reference["feature_idx"])

        predictions = model.predict_logits(reference["logits"][reference["test_idx"]])
        for name, expected in reference["scores"].items():
            np.testing.assert_allclose(predictions[name]["raw"], expected, rtol=0, atol=1e-10)
            lo, hi = reference["classes"][0], reference["classes"][-1]
            np.testing.assert_array_equal(predictions[name]["label"], np.clip(np.rint(expected), lo, hi))


def test_export_rejects_checkpoint_with_same_name_and_wrong_consequents(archived_run):
    ga_path = archived_run["datasets"]["DB2"]["ga_path"]
    with np.load(ga_path, allow_pickle=False) as arrays:
        altered_theta = arrays["theta"].copy()
    altered_theta[-1] += 10.0
    np.savez_compressed(ga_path, theta=altered_theta)
    with pytest.raises(ValueError, match="ham skorlar uyuşmuyor"):
        _export(archived_run)
    assert not archived_run["output_zip"].exists()


def test_export_requires_the_final_ga_checkpoint_revision(archived_run):
    ga_path = archived_run["datasets"]["DB2"]["ga_path"]
    legacy_name = ga_path.name.replace(GA_OPERATOR_REVISION, "legacy")
    ga_path.rename(ga_path.with_name(legacy_name))
    with pytest.raises(FileNotFoundError):
        _export(archived_run)
    assert not archived_run["output_zip"].exists()


def test_export_rejects_split_with_test_index_in_training(archived_run):
    reference = archived_run["datasets"]["DB2"]
    path = archived_run["result_dir"] / "splits" / "split_DB2_seed0.npz"
    np.savez_compressed(
        path, train_idx=np.sort(np.r_[reference["train_idx"], reference["test_idx"][0]]),
        test_idx=reference["test_idx"],
    )
    _make_reference_zip(archived_run["result_dir"], archived_run["reference_zip"])
    with pytest.raises(ValueError):
        _export(archived_run)
    assert not archived_run["output_zip"].exists()


def test_verification_rejects_wrong_normalization_even_with_matching_checksum(archived_run):
    _export(archived_run)
    original = archived_run["output_zip"]
    corrupted = original.with_name("wrong_normalization.zip")
    member = "models/DB2_seed0.npz"
    with ZipFile(original) as source, ZipFile(corrupted, "w") as target:
        manifest = json.loads(source.read("manifest.json"))
        with np.load(io.BytesIO(source.read(member)), allow_pickle=False) as arrays:
            model = {key: arrays[key] for key in arrays.files}
        model["mean"][model["feature_idx"][0]] += 9.0
        payload = io.BytesIO()
        np.savez_compressed(payload, **model)
        model_bytes = payload.getvalue()
        manifest["sha256"][member] = hashlib.sha256(model_bytes).hexdigest()
        target.writestr(member, model_bytes)
        target.writestr("manifest.json", json.dumps(manifest))
        for name in set(source.namelist()) - {"manifest.json", member}:
            target.writestr(name, source.read(name))

    with pytest.raises(ValueError, match="ham skorlar uyuşmuyor"):
        verify_model_bundle(corrupted, archived_run["reference_zip"])


@pytest.mark.parametrize("bad_input", [np.zeros((2, 999)), np.full((1, 1000), np.nan)])
def test_loaded_bundle_rejects_malformed_logits(archived_run, bad_input):
    _export(archived_run)
    model = load_model_bundle(archived_run["output_zip"], "DB1")
    with pytest.raises(ValueError):
        model.predict_logits(bad_input)
