from __future__ import annotations

import json
import os
import platform
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .common import deterministic_json, write_json
from .folds import sha256_path


LABEL_VALUES = [1, 2, 4]
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABEL_VALUES)}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}
T1_FEATURES = ["T1_z", "T1GD_z", "T2_z", "FLAIR_z", "DTI_FA_z", "DTI_AD_z", "DTI_RD_z", "DTI_TR_z"]
T2_FEATURES = T1_FEATURES + ["degree", "distance_sum"]
DENYLIST = {
    "seg_label",
    "seg_value",
    "source__seg_value",
    "module",
    "similarity_strength",
    "patient_id",
    "timepoint_id",
    "node_id",
    "voxel_i",
    "voxel_j",
    "voxel_k",
    "world_x_mm",
    "world_y_mm",
    "world_z_mm",
}


def run_tree_benchmark(
    cohort_dir: Path,
    bundle_dir: Path,
    output: Path,
    *,
    seed: int = 20260805,
    max_estimators: int = 200,
    early_stopping_rounds: int = 20,
    run_tiers: list[str] | None = None,
    weighting: str = "equal_patient",
) -> dict[str, Any]:
    cohort_dir = cohort_dir.expanduser().resolve()
    bundle_dir = bundle_dir.expanduser().resolve()
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib_cache"))
    (output / "models").mkdir(exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    (output / "calibration_plots").mkdir(exist_ok=True)
    (output / "neighbor_cache").mkdir(exist_ok=True)

    membership = pd.read_parquet(cohort_dir / "fold_membership.parquet")
    cohort = pd.read_parquet(cohort_dir / "cohort_manifest.parquet")
    run_tiers = run_tiers or ["T0", "T1", "T2", "T3"]
    config = {
        "schema_version": "0.1.0",
        "task_scope": "tumor-ROI-conditioned subregion classification within expert-defined tumor ROI",
        "seed": seed,
        "max_estimators": max_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "weighting": weighting,
        "tiers": run_tiers,
        "label_values": LABEL_VALUES,
        "feature_denylist": sorted(DENYLIST),
        "fold_plan_checksum": json.loads((cohort_dir / "fold_plan.json").read_text(encoding="utf-8"))["fold_plan_checksum"],
        "environment": environment_info(),
    }
    write_json(output / "config.json", config)
    shutil.copy2(cohort_dir / "fold_membership.parquet", output / "fold_membership.parquet")
    shutil.copy2(cohort_dir / "fold_plan.json", output / "fold_plan.json")

    cases = load_case_index(membership, cohort, bundle_dir)
    all_case_data = {
        case["raw_case_id"]: load_case_data(case, output / "neighbor_cache", need_t3="T3" in run_tiers)
        for case in cases
    }
    metrics_rows = []
    patient_metric_frames = []
    feature_importance_rows = []

    for tier in run_tiers:
        predictions = run_tier(
            tier,
            cases,
            all_case_data,
            output,
            seed=seed,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            weighting=weighting,
        )
        pred_path = output / "predictions" / f"oof_predictions_{tier}.parquet"
        predictions.to_parquet(pred_path, index=False)
        pooled, patient_metrics, confusion = evaluate_predictions(predictions, tier)
        metrics_rows.append(pooled)
        patient_metric_frames.append(patient_metrics)
        write_json(output / f"confusion_matrix_{tier}.json", confusion)
        calibration = calibration_table(predictions)
        calibration.to_csv(output / f"calibration_{tier}.csv", index=False)
        write_calibration_plot(calibration, output / "calibration_plots" / f"calibration_{tier}.png", title=tier)
        spatial = roi_conditioned_dice(predictions)
        spatial.to_csv(output / f"roi_conditioned_dice_{tier}.csv", index=False)
        if tier != "T0":
            feature_importance_rows.extend(read_feature_importance(output, tier))

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output / "benchmark_comparison.csv", index=False)
    patient_metrics_all = pd.concat(patient_metric_frames, ignore_index=True)
    patient_metrics_all.to_parquet(output / "patient_level_metrics.parquet", index=False)
    patient_metrics_all.to_csv(output / "patient_level_metrics.csv", index=False)
    pd.DataFrame(feature_importance_rows).to_csv(output / "feature_importance.csv", index=False)
    write_comparison_with_bootstrap(patient_metrics_all, output / "benchmark_comparison_with_ci.csv", seed=seed)
    write_failure_summaries(patient_metrics_all, output / "per_patient_failure_summaries.csv")
    write_shap_ready_samples(output, run_tiers)
    summary = {
        "output": output.as_posix(),
        "nodes_predicted_per_tier": int(len(iter_tier_predictions(output, run_tiers[0]))),
        "tiers": run_tiers,
        "benchmark_comparison": (output / "benchmark_comparison.csv").as_posix(),
    }
    write_json(output / "prediction_bundle_manifest.json", summary)
    return summary


def environment_info() -> dict[str, Any]:
    import lightgbm
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "lightgbm": lightgbm.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pid": os.getpid(),
    }


def load_case_index(membership: pd.DataFrame, cohort: pd.DataFrame, bundle_dir: Path) -> list[dict[str, Any]]:
    merged = membership.merge(
        cohort[["raw_case_id", "bundle_id", "reconstruction_status", "sampling_fraction"]],
        on=["raw_case_id", "bundle_id"],
        how="left",
    )
    return [
        {
            "raw_case_id": row.raw_case_id,
            "bundle_id": row.bundle_id,
            "verified_patient_id": row.verified_patient_id,
            "fold": int(row.fold),
            "bundle_path": bundle_dir / row.bundle_id,
            "reconstruction_status": row.reconstruction_status,
            "sampling_fraction": float(row.sampling_fraction),
        }
        for row in merged.itertuples(index=False)
    ]


def load_case_data(case: dict[str, Any], cache_dir: Path, *, need_t3: bool) -> dict[str, Any]:
    bundle = case["bundle_path"]
    source_feature_columns = [f"source__{feature}" for feature in T1_FEATURES]
    columns = [
        "patient_id",
        "node_id",
        "voxel_i",
        "voxel_j",
        "voxel_k",
        "seg_label",
        "degree",
        "distance_sum",
        *source_feature_columns,
    ]
    nodes = pd.read_parquet(bundle / "nodes.parquet", columns=columns)
    labels = nodes["seg_label"].astype(int).map(LABEL_TO_INDEX)
    if labels.isna().any():
        raise ValueError(f"Unexpected labels in {bundle}")
    data = {
        "meta": nodes[["patient_id", "node_id", "voxel_i", "voxel_j", "voxel_k", "seg_label"]].copy(),
        "features_T1": nodes[source_feature_columns].rename(
            columns={f"source__{feature}": feature for feature in T1_FEATURES}
        ).astype("float32"),
        "y": labels.astype("int8").to_numpy(),
    }
    data["features_T2"] = pd.concat(
        [data["features_T1"].reset_index(drop=True), nodes[["degree", "distance_sum"]].reset_index(drop=True)],
        axis=1,
    ).astype("float32")
    if need_t3:
        agg_path = cache_dir / f"{case['raw_case_id']}_neighbor_aggregates.parquet"
        if agg_path.exists():
            agg = pd.read_parquet(agg_path)
        else:
            agg = compute_neighbor_aggregates(bundle, data["features_T1"])
            agg.to_parquet(agg_path, index=False)
        data["features_T3"] = pd.concat([data["features_T2"].reset_index(drop=True), agg], axis=1).astype("float32")
    return data


def compute_neighbor_aggregates(bundle: Path, features: pd.DataFrame) -> pd.DataFrame:
    edges = pd.read_parquet(bundle / "edges.parquet", columns=["source_node_id", "target_node_id", "distance"])
    source = edges["source_node_id"].to_numpy(dtype=np.int64)
    target = edges["target_node_id"].to_numpy(dtype=np.int64)
    distance = edges["distance"].to_numpy(dtype=np.float32)
    x = features.to_numpy(dtype=np.float32)
    n, f = x.shape
    target_x = x[target]
    counts = np.zeros(n, dtype=np.float32)
    sums = np.zeros((n, f), dtype=np.float32)
    sumsq = np.zeros((n, f), dtype=np.float32)
    mins = np.full((n, f), np.inf, dtype=np.float32)
    maxs = np.full((n, f), -np.inf, dtype=np.float32)
    weighted = np.zeros((n, f), dtype=np.float32)
    weight_sum = np.zeros(n, dtype=np.float32)
    weights = 1.0 / (1.0 + distance)
    np.add.at(counts, source, 1.0)
    np.add.at(sums, source, target_x)
    np.add.at(sumsq, source, target_x * target_x)
    np.minimum.at(mins, source, target_x)
    np.maximum.at(maxs, source, target_x)
    np.add.at(weighted, source, target_x * weights[:, None])
    np.add.at(weight_sum, source, weights)
    safe_counts = np.maximum(counts[:, None], 1.0)
    mean = sums / safe_counts
    std = np.sqrt(np.maximum((sumsq / safe_counts) - (mean * mean), 0.0))
    weighted_mean = weighted / np.maximum(weight_sum[:, None], 1e-12)
    mins[~np.isfinite(mins)] = np.nan
    maxs[~np.isfinite(maxs)] = np.nan
    pieces = []
    names = []
    for prefix, arr in [
        ("nbr_mean", mean),
        ("nbr_std", std),
        ("nbr_min", mins),
        ("nbr_max", maxs),
        ("nbr_inv_distance_weighted_mean", weighted_mean),
    ]:
        pieces.append(arr)
        names.extend(f"{prefix}_{feature}" for feature in features.columns)
    return pd.DataFrame(np.hstack(pieces), columns=names)


def run_tier(
    tier: str,
    cases: list[dict[str, Any]],
    data: dict[str, dict[str, Any]],
    output: Path,
    *,
    seed: int,
    max_estimators: int,
    early_stopping_rounds: int,
    weighting: str,
) -> pd.DataFrame:
    predictions = []
    folds = sorted({case["fold"] for case in cases})
    for outer_fold in folds:
        test_cases = [case for case in cases if case["fold"] == outer_fold]
        train_cases_all = [case for case in cases if case["fold"] != outer_fold]
        validation_fold = sorted({case["fold"] for case in train_cases_all})[outer_fold % len(set(case["fold"] for case in train_cases_all))]
        validation_cases = [case for case in train_cases_all if case["fold"] == validation_fold]
        train_cases = [case for case in train_cases_all if case["fold"] != validation_fold]
        if tier == "T0":
            proba = class_frequency_predict(train_cases, test_cases, data, weighting=weighting)
            predictions.append(proba)
            continue
        feature_key = {"T1": "features_T1", "T2": "features_T2", "T3": "features_T3"}[tier]
        feature_names = list(data[train_cases[0]["raw_case_id"]][feature_key].columns)
        enforce_denylist(feature_names)
        x_train, y_train, w_train = stack_cases(train_cases, data, feature_key, weighting=weighting)
        x_val, y_val, w_val = stack_cases(validation_cases, data, feature_key, weighting=weighting)
        model = LGBMClassifier(
            objective="multiclass",
            num_class=len(LABEL_VALUES),
            n_estimators=max_estimators,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=seed + outer_fold,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            x_train,
            y_train,
            sample_weight=w_train,
            eval_set=[(x_val, y_val)],
            eval_sample_weight=[w_val],
            callbacks=[early_stopping(early_stopping_rounds, verbose=False), log_evaluation(period=0)],
        )
        joblib.dump(model, output / "models" / f"{tier}_fold{outer_fold}.joblib")
        pd.DataFrame(
            {
                "tier": tier,
                "fold": outer_fold,
                "feature": feature_names,
                "importance_gain": model.booster_.feature_importance(importance_type="gain"),
                "importance_split": model.booster_.feature_importance(importance_type="split"),
                "best_iteration": model.best_iteration_,
            }
        ).to_csv(output / "models" / f"{tier}_fold{outer_fold}_feature_importance.csv", index=False)
        for case in test_cases:
            x_test = data[case["raw_case_id"]][feature_key].to_numpy(dtype=np.float32)
            probabilities = model.predict_proba(x_test)
            predictions.append(prediction_frame(case, data[case["raw_case_id"]], probabilities, tier))
    return pd.concat(predictions, ignore_index=True)


def enforce_denylist(feature_names: list[str]) -> None:
    offenders = sorted(set(feature_names) & DENYLIST)
    if offenders:
        raise ValueError(f"Denied features in model matrix: {offenders}")


def stack_cases(
    cases: list[dict[str, Any]], data: dict[str, dict[str, Any]], feature_key: str, *, weighting: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    xs = []
    ys = []
    weights = []
    for case in cases:
        d = data[case["raw_case_id"]]
        xs.append(d[feature_key].to_numpy(dtype=np.float32))
        y = d["y"]
        ys.append(y)
        if weighting == "equal_patient":
            weights.append(np.full(len(y), 1.0 / len(y), dtype=np.float32))
        elif weighting == "ordinary_node":
            weights.append(np.ones(len(y), dtype=np.float32))
        else:
            raise ValueError(f"Unsupported weighting: {weighting}")
    x = np.vstack(xs)
    y = np.concatenate(ys)
    w = np.concatenate(weights)
    w = w * (len(w) / w.sum())
    return x, y, w


def class_frequency_predict(
    train_cases: list[dict[str, Any]], test_cases: list[dict[str, Any]], data: dict[str, dict[str, Any]], *, weighting: str
) -> pd.DataFrame:
    counts = np.zeros(len(LABEL_VALUES), dtype=np.float64)
    for case in train_cases:
        y = data[case["raw_case_id"]]["y"]
        if weighting == "equal_patient":
            patient_counts = np.bincount(y, minlength=len(LABEL_VALUES)).astype(float)
            if patient_counts.sum():
                counts += patient_counts / patient_counts.sum()
        else:
            counts += np.bincount(y, minlength=len(LABEL_VALUES))
    probabilities = counts / counts.sum()
    frames = []
    for case in test_cases:
        n = len(data[case["raw_case_id"]]["y"])
        frames.append(prediction_frame(case, data[case["raw_case_id"]], np.tile(probabilities, (n, 1)), "T0"))
    return pd.concat(frames, ignore_index=True)


def prediction_frame(case: dict[str, Any], data: dict[str, Any], probabilities: np.ndarray, tier: str) -> pd.DataFrame:
    meta = data["meta"].copy()
    pred_index = probabilities.argmax(axis=1)
    out = pd.DataFrame(
        {
            "tier": tier,
            "raw_case_id": case["raw_case_id"],
            "verified_patient_id": case["verified_patient_id"],
            "fold": case["fold"],
            "node_id": meta["node_id"].to_numpy(),
            "voxel_i": meta["voxel_i"].to_numpy(),
            "voxel_j": meta["voxel_j"].to_numpy(),
            "voxel_k": meta["voxel_k"].to_numpy(),
            "true_label": meta["seg_label"].astype(int).to_numpy(),
            "pred_label": [INDEX_TO_LABEL[int(index)] for index in pred_index],
            "proba_label_1": probabilities[:, 0].astype(np.float32),
            "proba_label_2": probabilities[:, 1].astype(np.float32),
            "proba_label_4": probabilities[:, 2].astype(np.float32),
            "reconstruction_status": case["reconstruction_status"],
            "sampling_fraction": case["sampling_fraction"],
        }
    )
    return out


def evaluate_predictions(predictions: pd.DataFrame, tier: str) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    y_true = predictions["true_label"].map(LABEL_TO_INDEX).to_numpy()
    y_pred = predictions["pred_label"].map(LABEL_TO_INDEX).to_numpy()
    proba = predictions[["proba_label_1", "proba_label_2", "proba_label_4"]].to_numpy()
    pooled = metric_dict(y_true, y_pred, proba)
    pooled["tier"] = tier
    pooled["metric_scope"] = "pooled_nodes"
    patient_rows = []
    for patient, group in predictions.groupby("verified_patient_id", sort=True):
        yt = group["true_label"].map(LABEL_TO_INDEX).to_numpy()
        yp = group["pred_label"].map(LABEL_TO_INDEX).to_numpy()
        pp = group[["proba_label_1", "proba_label_2", "proba_label_4"]].to_numpy()
        row = metric_dict(yt, yp, pp)
        row.update({"tier": tier, "verified_patient_id": patient, "n_nodes": len(group)})
        patient_rows.append(row)
    patient_metrics = pd.DataFrame(patient_rows)
    primary = patient_metrics.mean(numeric_only=True).to_dict()
    for key, value in primary.items():
        pooled[f"patient_macro_{key}"] = value
    confusion = {
        "labels": LABEL_VALUES,
        "matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).astype(int).tolist(),
    }
    return pooled, patient_metrics, confusion


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    result = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7), labels=[0, 1, 2]),
        "multiclass_brier": multiclass_brier(y_true, proba),
    }
    for idx, label in enumerate(LABEL_VALUES):
        result[f"precision_label_{label}"] = precision[idx]
        result[f"recall_label_{label}"] = recall[idx]
        result[f"f1_label_{label}"] = f1[idx]
        result[f"support_label_{label}"] = int(support[idx])
    onehot = np.eye(len(LABEL_VALUES))[y_true]
    try:
        result["macro_auroc_ovr"] = roc_auc_score(onehot, proba, average="macro", multi_class="ovr")
    except ValueError:
        result["macro_auroc_ovr"] = np.nan
    try:
        result["macro_auprc_ovr"] = average_precision_score(onehot, proba, average="macro")
    except ValueError:
        result["macro_auprc_ovr"] = np.nan
    return result


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    onehot = np.eye(len(LABEL_VALUES))[y_true]
    return float(np.mean(np.sum((onehot - proba) ** 2, axis=1)))


def calibration_table(predictions: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    proba = predictions[["proba_label_1", "proba_label_2", "proba_label_4"]].to_numpy()
    confidence = proba.max(axis=1)
    correct = predictions["true_label"].to_numpy() == predictions["pred_label"].to_numpy()
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        rows.append(
            {
                "bin": bin_id,
                "confidence_min": bin_id / bins,
                "confidence_max": (bin_id + 1) / bins,
                "n": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()) if mask.any() else np.nan,
                "accuracy": float(correct[mask].mean()) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_calibration_plot(calibration: pd.DataFrame, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    valid = calibration.dropna(subset=["mean_confidence", "accuracy"])
    plt.plot(valid["mean_confidence"], valid["accuracy"], marker="o")
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.title(f"Calibration {title}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def roi_conditioned_dice(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, group in predictions.groupby("raw_case_id", sort=True):
        valid_policy = group["reconstruction_status"].iloc[0] in {
            "voxel-exact reconstruction supported",
            "approximate reconstruction supported",
        }
        for label in LABEL_VALUES:
            true_mask = group["true_label"].to_numpy() == label
            pred_mask = group["pred_label"].to_numpy() == label
            denom = true_mask.sum() + pred_mask.sum()
            dice = (2 * np.logical_and(true_mask, pred_mask).sum() / denom) if denom else np.nan
            rows.append(
                {
                    "raw_case_id": case,
                    "label": label,
                    "roi_conditioned_dice": dice,
                    "reconstruction_status": group["reconstruction_status"].iloc[0],
                    "validity_note": "tumor-ROI-conditioned subregion classification; unsampled voxels preserved unknown; not whole-brain BraTS Dice"
                    if valid_policy
                    else "not_valid",
                }
            )
    return pd.DataFrame(rows)


def read_feature_importance(output: Path, tier: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((output / "models").glob(f"{tier}_fold*_feature_importance.csv")):
        fold_rows = pd.read_csv(path).to_dict(orient="records")
        rows.extend(fold_rows)
    return rows


def write_comparison_with_bootstrap(patient_metrics: pd.DataFrame, path: Path, *, seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = patient_metrics[patient_metrics["tier"] == "T1"][["verified_patient_id", "macro_f1"]].rename(columns={"macro_f1": "T1_macro_f1"})
    rows = []
    for tier in sorted(patient_metrics["tier"].unique()):
        tier_df = patient_metrics[patient_metrics["tier"] == tier]
        mean_f1 = float(tier_df["macro_f1"].mean())
        merged = tier_df[["verified_patient_id", "macro_f1"]].merge(base, on="verified_patient_id", how="inner")
        diffs = (merged["macro_f1"] - merged["T1_macro_f1"]).to_numpy()
        if len(diffs):
            samples = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(1000)]
            lo, hi = np.percentile(samples, [2.5, 97.5])
            paired = float(diffs.mean())
        else:
            lo = hi = paired = np.nan
        rows.append(
            {
                "tier": tier,
                "patient_macro_f1": mean_f1,
                "paired_difference_vs_T1_macro_f1": paired,
                "bootstrap95_low": lo,
                "bootstrap95_high": hi,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_failure_summaries(patient_metrics: pd.DataFrame, path: Path) -> None:
    rows = []
    for tier, group in patient_metrics.groupby("tier", sort=True):
        worst = group.sort_values("macro_f1", kind="mergesort").head(10)
        rows.extend(worst.assign(failure_rank=range(1, len(worst) + 1)).to_dict(orient="records"))
    pd.DataFrame(rows).to_csv(path, index=False)


def write_shap_ready_samples(output: Path, tiers: list[str], n_per_tier: int = 2000) -> None:
    frames = []
    for tier in tiers:
        if tier == "T0":
            continue
        pred_path = output / "predictions" / f"oof_predictions_{tier}.parquet"
        if pred_path.exists():
            df = pd.read_parquet(pred_path)
            frames.append(df.sample(min(n_per_tier, len(df)), random_state=20260805))
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(output / "shap_ready_samples.parquet", index=False)


def iter_tier_predictions(output: Path, tier: str):
    return pd.read_parquet(output / "predictions" / f"oof_predictions_{tier}.parquet")
