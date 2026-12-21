"""Export the final seed-0 models after checking archived test predictions."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .data import normalize_from_train, split_indices
from .experiments import ExperimentConfig, _cache_key
from .ga import GA_OPERATOR_REVISION
from .inference_bundle import (
    BUNDLE_VERSION, DATASETS, INPUT_FEATURES, MODELS, RAW_ATOL, RAW_RTOL, SEED,
    InferenceBundle, check_predictions, file_sha256, read_prediction_csv,
    verify_model_bundle,
)

RESULTS_DIR = "results_paper_aligned_offspring_mutation"
FEATURE_SPEC = {
    "model": "DenseNet201", "weights": "imagenet", "output": "1000-D pre-softmax logits",
    "preprocess": "div255", "image_size": [224, 224],
}


def _experiment_config(run_config: dict) -> ExperimentConfig:
    if (run_config.get("real_kaggle_data_used") is not True
            or run_config.get("pipeline_version") != "paper-aligned-v1"
            or SEED not in run_config.get("seeds", [])):
        raise ValueError("Gerçek veriye ait son paper-aligned deney arşivi gerekli")
    if any(run_config["feature_extraction"].get(k) != v for k, v in FEATURE_SPEC.items()):
        raise ValueError("Arşiv ana koşunun DenseNet201 /255 konfigürasyonuna ait değil")
    split, woa, fcm, anfis, ga = (run_config[k] for k in ("split", "woa", "fcm", "anfis", "ga"))
    if split != {"method": "stratified", "test_size": 0.30}:
        raise ValueError("Ana deneyin %70/%30 katmanlı bölmesi gerekli")
    expected_features = {name: spec[0] for name, spec in DATASETS.items()}
    expected_rules = {name: spec[1] for name, spec in DATASETS.items()}
    if woa["selected_features"] != expected_features or anfis["rules"] != expected_rules:
        raise ValueError("Arşivdeki kural veya öznitelik sayıları ana koşuyla uyuşmuyor")
    if ga["operator_revision"] != GA_OPERATOR_REVISION or ga["crossover"] != "single-point":
        raise ValueError(f"GA operatör sürümü uyuşmuyor: {ga['operator_revision']}")
    ga_options = {key: ga[key] for key in ("nPop", "maxit", "pc", "pm", "mu", "beta", "gamma", "chunk_size")}
    # config.json describes the initialization in prose; FULL_CONFIG uses this literal.
    ga_options["init"] = "anfis"
    return ExperimentConfig(
        test_size=split["test_size"], anfis_epochs=anfis["epochs"], anfis_lr=anfis["learning_rate"],
        ridge=anfis["ridge"], fcm_m=fcm["m"], fcm_error=fcm["error"], fcm_maxiter=fcm["maxiter"],
        woa_population_size=woa["population_size"], woa_max_iter=woa["max_iter"],
        woa_knn_k=woa["knn_k"], woa_selected_features=woa["selected_features"],
        ga_options=ga_options, ga_initialization="fcm_lse", ga_operator_mode="paper_single_point",
        pipeline_version=run_config["pipeline_version"],
    )


def _read_npz(archive: ZipFile, name: str) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _checkpoint_paths(cache_dir: Path, dataset: str, cache_id: str) -> tuple[Path, Path, Path]:
    tag = f"{dataset}_seed{SEED}_{cache_id}"
    return (
        cache_dir / f"woa_{tag}.npz", cache_dir / f"hybrid_{tag}.npz",
        cache_dir / f"ga_{tag}_{GA_OPERATOR_REVISION}.npz",
    )


def _model_arrays(paths: tuple[Path, Path, Path], feature_idx, mean, scale, dataset: str) -> dict:
    woa_path, hybrid_path, ga_path = paths
    with np.load(woa_path, allow_pickle=False) as woa:
        mask = woa["mask"]
        if (mask.shape != (INPUT_FEATURES,) or mask.dtype != np.bool_
                or not np.array_equal(np.flatnonzero(mask), feature_idx)):
            raise ValueError(f"{dataset}: WOA maskesi arşivdeki öznitelik sırasıyla uyuşmuyor")
    with np.load(hybrid_path, allow_pickle=False) as hybrid:
        n_features, n_rules, _ = DATASETS[dataset]
        shape = (n_rules, n_features)
        if hybrid["c"].shape != shape or hybrid["logsig"].shape != shape or hybrid["P"].shape != (n_rules, n_features + 1):
            raise ValueError(f"{dataset}: hibrit ANFIS parametre boyutları hatalı")
        anfis_theta = np.concatenate([hybrid[key].ravel() for key in ("c", "logsig", "P")])
    with np.load(ga_path, allow_pickle=False) as ga:
        # GA stores its search vector in float64. Experiment evaluation calls
        # load_flattened, which copies it into the float32 model parameters.
        ga_theta = ga["theta"].astype(np.float32)
    return {"mean": mean, "scale": scale, "feature_idx": feature_idx,
            "anfis_theta": anfis_theta, "ga_theta": ga_theta}


def _prepare_dataset(project_dir: Path, archive: ZipFile, config: ExperimentConfig, dataset: str):
    features_dir = project_dir / "features"
    cache_dir = project_dir / RESULTS_DIR / ".cache"
    X = np.load(features_dir / f"feat_{dataset}.npy", allow_pickle=False, mmap_mode="r")
    y = np.load(features_dir / f"labels_{dataset}.npy", allow_pickle=False)
    n_features, n_rules, class_names = DATASETS[dataset]
    if (X.ndim != 2 or X.shape[1] != INPUT_FEATURES or X.dtype != np.float32 or not np.isfinite(X).all()
            or y.shape != (len(X),) or y.dtype.kind not in "iu" or list(np.unique(y)) != list(class_names)):
        raise ValueError(f"{dataset}: DenseNet veya etiket önbelleğinin biçimi hatalı")

    split = _read_npz(archive, f"results/splits/split_{dataset}_seed{SEED}.npz")
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    expected_train, expected_test = split_indices(y, seed=SEED, test_size=config.test_size)
    if (train_idx.dtype.kind not in "iu" or test_idx.dtype.kind not in "iu"
            or not np.array_equal(train_idx, expected_train) or not np.array_equal(test_idx, expected_test)):
        raise ValueError(f"{dataset}: kayıtlı eğitim/test indeksleri seed {SEED} bölmesiyle uyuşmuyor")
    expected = {name: read_prediction_csv(archive, dataset, name) for name in MODELS}
    if any(not np.array_equal(values["true"], y[test_idx]) for values in expected.values()):
        raise ValueError(f"{dataset}: önbellek etiketleri arşivdeki test satırlarıyla uyuşmuyor")
    feature_idx = _read_npz(archive, f"results/mf/mf_{dataset}_seed{SEED}.npz")["feature_idx"]
    # A6 can overwrite normalization_DB*_seed0.npz with Keras-preprocessed stats.
    # Recompute from the div255 training rows using the original fitting function.
    _, mean, scale, _ = normalize_from_train(X, train_idx, test_idx)

    checked = []
    matched = []
    mismatches = []
    for device in ("cuda", "cpu"):
        cache_id = _cache_key(dataset, SEED, X, y, n_rules, config, device, cache_tag="main")
        paths = _checkpoint_paths(cache_dir, dataset, cache_id)
        checked.extend(path.name for path in paths if not path.is_file())
        if not all(path.is_file() for path in paths):
            continue
        try:
            arrays = _model_arrays(paths, feature_idx, mean, scale, dataset)
            output = InferenceBundle(dataset, arrays).predict_logits(X[test_idx])
            differences = {name: check_predictions(output[name], expected[name], f"{dataset}/{name}") for name in MODELS}
            matched.append((arrays, differences, device, paths))
        except (ValueError, KeyError) as exc:
            mismatches.append(str(exc))
    if not matched:
        if mismatches:
            raise ValueError("Ana koşu test doğrulamasından geçmedi: " + " | ".join(mismatches))
        raise FileNotFoundError(f"{dataset}: {cache_dir} altında seed {SEED} main dosyaları eksik: " + ", ".join(checked))
    arrays, differences, device, paths = matched[0]
    if len(matched) > 1 and any(not np.array_equal(value, matched[1][0][key]) for key, value in arrays.items()):
        raise ValueError(f"{dataset}: iki farklı model aynı referans tahminleriyle eşleşti")

    # Select fixed archive positions by class order, independent of the predictions.
    positions = np.sort(np.concatenate([np.flatnonzero(y[test_idx] == label)[:2] for label in class_names]))
    fixture = {
        "logits": X[test_idx[positions]], "test_positions": positions,
        "raw": np.stack([expected[name]["raw"][positions] for name in MODELS]),
        "labels": np.stack([expected[name]["label"][positions].astype(np.int64) for name in MODELS]),
    }
    metadata = {
        "train_rows": len(train_idx), "test_rows": len(test_idx), "fixture_rows": len(positions),
        "class_names": class_names, "n_features": n_features, "n_rules": n_rules,
        "checkpoint_device": device, "checkpoints": [path.name for path in paths],
        "max_abs_difference": differences, "class_predictions_match": True,
    }
    return arrays, fixture, metadata


def _write_npz(archive: ZipFile, manifest: dict, name: str, arrays: dict) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data = buffer.getvalue()
    archive.writestr(name, data)
    manifest["sha256"][name] = hashlib.sha256(data).hexdigest()


def export_model_bundle(project_dir: Path, reference_zip: Path, output_zip: Path) -> dict:
    """Verify both datasets against every archived test prediction, then publish one ZIP."""
    project_dir, reference_zip, output_zip = map(Path, (project_dir, reference_zip, output_zip))
    if output_zip.resolve() == reference_zip.resolve():
        raise ValueError("Çıktı ve referans için farklı ZIP yolları gerekli")
    manifest = {
        "bundle_version": BUNDLE_VERSION, "seed": SEED, "ga_revision": GA_OPERATOR_REVISION,
        "reference_name": reference_zip.name, "reference_sha256": file_sha256(reference_zip),
        "feature_extraction": FEATURE_SPEC, "validation_input": "cached_densenet_logits",
        "raw_tolerance": {"atol": RAW_ATOL, "rtol": RAW_RTOL}, "datasets": {}, "sha256": {},
    }
    with ZipFile(reference_zip) as reference:
        config = _experiment_config(json.loads(reference.read("results/config.json"))["config"])
        prepared = {dataset: _prepare_dataset(project_dir, reference, config, dataset) for dataset in DATASETS}

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    # Publish the ZIP only after a read-back validation, including its archived CSV anchors.
    with NamedTemporaryFile(dir=output_zip.parent, suffix=".zip", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        with ZipFile(temporary_path, "w", ZIP_DEFLATED) as archive:
            for dataset, (arrays, fixture, metadata) in prepared.items():
                _write_npz(archive, manifest, f"models/{dataset}_seed{SEED}.npz", arrays)
                _write_npz(archive, manifest, f"verification/{dataset}_seed{SEED}.npz", fixture)
                manifest["datasets"][dataset] = metadata
            archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        verify_model_bundle(temporary_path, reference_zip)
        temporary_path.replace(output_zip)
    finally:
        temporary_path.unlink(missing_ok=True)
    return manifest
