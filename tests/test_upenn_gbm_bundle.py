from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from upenn_gbm_bundle.build import normalize_edges
from upenn_gbm_bundle.cohort import (
    audit_modules,
    classify_feature,
    deterministic_fold_assignment,
    maybe_write_fold_plan,
    select_canonical_graph_runs,
)
from upenn_gbm_bundle.folds import assert_every_case_once, assert_no_patient_split
from upenn_gbm_bundle.tree_benchmark import compute_neighbor_aggregates, evaluate_predictions, enforce_denylist
from upenn_gbm_bundle.common import normalize_case_id, write_json
from upenn_gbm_bundle.table_detect import read_table
from upenn_gbm_bundle.validate import validate_bundle


def write_minimal_bundle(tmp_path: Path, nodes: pd.DataFrame, edges: pd.DataFrame) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    nodes.to_parquet(bundle / "nodes.parquet", index=False)
    edges.to_parquet(bundle / "edges.parquet", index=False)
    manifest = {
        "schema_version": "0.1.0",
        "bundle_id": "UPENN-GBM-00006_11__test",
        "dataset": {"name": "UPENN_GBM", "version": "test"},
        "patient_id": "UPENN-GBM-00006",
        "timepoints": [{"timepoint_id": "11", "source_case_id": "UPENN-GBM-00006_11"}],
        "mri_modalities": [{"modality": "T1", "path": "test.nii.gz"}],
        "expert_masks": [{"role": "expert_segmentation", "path": "seg.nii.gz"}],
        "spatial_geometry": {
            "geometry": {"available": True, "shape": [3, 3, 3], "spacing": [1.0, 1.0, 1.0]},
            "modality_geometry_consistency": [],
        },
        "node_table": {"path": "nodes.parquet", "format": "parquet"},
        "edge_table": {"path": "edges.parquet", "format": "parquet"},
        "edge_semantics": {"directed": True, "knn_k": 1},
        "target_label": {"field": "seg_label"},
        "preprocessing_provenance": {"node_selection": "synthetic"},
        "provenance": {"metrics": {"sampled_nodes": len(nodes), "tumor_voxels": len(nodes)}},
        "known_limitations": [],
        "unresolved_semantics": [],
    }
    write_json(bundle / "manifest.json", manifest)
    return bundle


def base_nodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["UPENN-GBM-00006", "UPENN-GBM-00006"],
            "timepoint_id": ["11", "11"],
            "node_id": [0, 1],
            "voxel_i": [0, 1],
            "voxel_j": [0, 1],
            "voxel_k": [0, 1],
            "world_x_mm": [0.0, 1.0],
            "world_y_mm": [0.0, 1.0],
            "world_z_mm": [0.0, 1.0],
            "region_id": [pd.NA, pd.NA],
            "seg_label": [2, 4],
            "module": [0, 1],
            "degree": [1, 0],
            "distance_sum": [1.5, 0.0],
            "similarity_strength": [np.nan, np.nan],
            "source__feature_z": [0.2, 0.4],
        }
    )


def base_edges() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["UPENN-GBM-00006"],
            "timepoint_id": ["11"],
            "source_node_id": [0],
            "target_node_id": [1],
            "distance": [1.5],
            "similarity_weight": [np.nan],
            "directed": [True],
            "knn_k": [1],
            "distance_metric": ["euclidean_in_z_scored_modality_feature_space"],
            "kernel_name": ["none"],
            "kernel_parameters": ["{}"],
        }
    )


def test_detects_semicolon_lookup_table(tmp_path: Path) -> None:
    table = tmp_path / "LookupTable_upenn_gbm.csv"
    table.write_text("label;case_id;node_id\n1;UPENN-GBM-00006_11;0\n", encoding="utf-8")

    df, evidence = read_table(table)

    assert evidence["delimiter"] == ";"
    assert df.columns.tolist() == ["label", "case_id", "node_id"]


def test_patient_id_normalization_preserves_timepoint() -> None:
    assert normalize_case_id("UPENN-GBM-00006_11") == ("UPENN-GBM-00006", "11")
    assert normalize_case_id("UPENN-GBM-00006") == ("UPENN-GBM-00006", None)


def test_validator_catches_dangling_edges(tmp_path: Path) -> None:
    edges = base_edges()
    edges.loc[0, "target_node_id"] = 99
    bundle = write_minimal_bundle(tmp_path, base_nodes(), edges)

    result = validate_bundle(bundle)

    assert any(issue["code"] == "dangling_edge_endpoints" for issue in result["issues"])


def test_distance_and_similarity_are_distinct() -> None:
    raw_edges = pd.DataFrame({"source": [0], "target": [1], "distance": [2.0]})

    no_similarity = normalize_edges(
        raw_edges,
        patient_id="UPENN-GBM-00006",
        timepoint_id="11",
        metrics={"k_effective": 1},
        edge_path=Path("edges_k1.csv"),
        similarity_kernel="none",
        similarity_sigma=None,
    )
    inverse = normalize_edges(
        raw_edges,
        patient_id="UPENN-GBM-00006",
        timepoint_id="11",
        metrics={"k_effective": 1},
        edge_path=Path("edges_k1.csv"),
        similarity_kernel="inverse_distance",
        similarity_sigma=None,
    )

    assert no_similarity["distance"].iloc[0] == 2.0
    assert pd.isna(no_similarity["similarity_weight"].iloc[0])
    assert inverse["distance"].iloc[0] == 2.0
    assert inverse["similarity_weight"].iloc[0] == 1 / 3


def test_validator_catches_spatial_bounds(tmp_path: Path) -> None:
    nodes = base_nodes()
    nodes.loc[1, "voxel_i"] = 5
    bundle = write_minimal_bundle(tmp_path, nodes, base_edges())

    result = validate_bundle(bundle)

    assert any(issue["code"] == "coordinates_outside_image_bounds" for issue in result["issues"])


def test_unverified_suffix_is_not_fold_grouping_assumption(tmp_path: Path) -> None:
    cohort = pd.DataFrame(
        {
            "raw_case_id": ["UPENN-GBM-00006_11"],
            "group_patient_id": ["UPENN-GBM-00006_11"],
        }
    )

    status = maybe_write_fold_plan(tmp_path, cohort, identity_verified=False)

    assert status["status"] == "blocked"
    assert (tmp_path / "fold_plan_blocked.json").exists()
    assert not (tmp_path / "fold_plan.json").exists()


def test_feature_denylist_enforcement_for_target_copies() -> None:
    seg = classify_feature("source__seg_value")
    label = classify_feature("seg_label")

    assert seg["allowed_feature_set"] == "DENYLIST"
    assert label["allowed_feature_set"] == "DENYLIST"
    assert seg["fold_safe"] is False


def test_module_eligibility_classification_excludes_current_kmeans() -> None:
    audit = audit_modules(Path("."), pd.DataFrame())

    assert audit["classification"] == "prohibited leakage feature"
    assert audit["allowed_as_model_feature"] is False
    assert "seg_value" in audit["labels_entered"]


def test_fold_generation_is_deterministic_and_grouped() -> None:
    cohort = pd.DataFrame(
        {
            "group_patient_id": [
                "UPENN-GBM-00006_11",
                "UPENN-GBM-00009_11",
                "UPENN-GBM-00013_11",
            ]
        }
    )

    left = deterministic_fold_assignment(cohort, n_splits=2, seed=7)["membership"]
    right = deterministic_fold_assignment(cohort, n_splits=2, seed=7)["membership"]

    assert left.equals(right)
    assert left["group_patient_id"].is_unique


def test_unsampled_voxel_policy_is_explicit(tmp_path: Path) -> None:
    nodes = base_nodes()
    bundle = write_minimal_bundle(tmp_path, nodes, base_edges())
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["provenance"]["metrics"] = {"sampled_nodes": 2, "tumor_voxels": 3}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_bundle(bundle)

    assert result["spatial_reconstructability"]["status"] == "approximate reconstruction supported"
    assert any(issue["code"] == "dense_metrics_not_supported" for issue in result["issues"])


def test_canonical_selection_is_explicit_and_deterministic() -> None:
    inventory = pd.DataFrame(
        [
            {
                "raw_case_id": "UPENN-GBM-00006_11",
                "status": "ok",
                "max_nodes": 64000,
                "seed": 0,
                "knn_k": 20,
                "backend": "cuda",
                "nodes_exists": True,
                "edges_exists": True,
                "module_c16_s0_exists": True,
                "source_priority": 1,
                "run_dir": "b",
            },
            {
                "raw_case_id": "UPENN-GBM-00006_11",
                "status": "ok",
                "max_nodes": 64000,
                "seed": 0,
                "knn_k": 20,
                "backend": "cuda",
                "nodes_exists": True,
                "edges_exists": True,
                "module_c16_s0_exists": True,
                "source_priority": 0,
                "run_dir": "a",
            },
        ]
    )

    selected = select_canonical_graph_runs(inventory)

    assert selected.iloc[0]["run_dir"] == "a"
    assert selected.iloc[0]["duplicate_canonical_candidates_for_case"] == 2


def test_fold_disjointness_assertions() -> None:
    membership = pd.DataFrame(
        {
            "raw_case_id": ["A_11", "B_11"],
            "bundle_id": ["ba", "bb"],
            "verified_patient_id": ["A", "B"],
            "group_patient_id": ["A", "B"],
            "node_count": [10, 20],
            "edge_count": [20, 40],
            "fold": [0, 1],
        }
    )
    cohort = pd.DataFrame({"raw_case_id": ["A_11", "B_11"]})

    assert_no_patient_split(membership)
    assert_every_case_once(cohort, membership)


def test_feature_denylist_blocks_primary_matrix() -> None:
    try:
        enforce_denylist(["T1_z", "seg_label"])
    except ValueError as exc:
        assert "seg_label" in str(exc)
    else:
        raise AssertionError("denylist was not enforced")


def test_neighbor_aggregation_uses_features_not_labels(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame(
        {
            "source_node_id": [0, 0, 1],
            "target_node_id": [1, 2, 2],
            "distance": [1.0, 3.0, 1.0],
        }
    ).to_parquet(bundle / "edges.parquet", index=False)
    features = pd.DataFrame({"T1_z": [10.0, 20.0, 40.0], "T2_z": [1.0, 2.0, 4.0]})

    agg = compute_neighbor_aggregates(bundle, features)

    assert "seg_label" not in agg.columns
    assert agg.loc[0, "nbr_mean_T1_z"] == 30.0
    assert agg.loc[1, "nbr_mean_T1_z"] == 40.0


def test_patient_macro_metric_is_equal_patient_average() -> None:
    predictions = pd.DataFrame(
        {
            "tier": ["T"] * 4,
            "verified_patient_id": ["A", "A", "A", "B"],
            "true_label": [1, 1, 2, 4],
            "pred_label": [1, 2, 2, 2],
            "proba_label_1": [0.8, 0.2, 0.1, 0.2],
            "proba_label_2": [0.1, 0.7, 0.8, 0.7],
            "proba_label_4": [0.1, 0.1, 0.1, 0.1],
        }
    )

    pooled, patient_metrics, _confusion = evaluate_predictions(predictions, "T")

    assert len(patient_metrics) == 2
    assert pooled["patient_macro_macro_f1"] == patient_metrics["macro_f1"].mean()
