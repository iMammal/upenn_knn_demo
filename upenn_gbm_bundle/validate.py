from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import write_json


def validate_bundle(bundle: Path, *, output_path: Path | None = None) -> dict[str, Any]:
    bundle_dir = bundle.expanduser().resolve()
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    nodes = pd.read_parquet(bundle_dir / manifest["node_table"]["path"])
    edges = pd.read_parquet(bundle_dir / manifest["edge_table"]["path"])
    issues: list[dict[str, Any]] = []

    issues.extend(validate_identifiers(nodes, edges, manifest))
    issues.extend(validate_edges(nodes, edges, manifest))
    issues.extend(validate_labels_and_features(nodes, manifest))
    issues.extend(validate_spatial(nodes, manifest))
    issues.extend(validate_graph_stats(nodes, edges))
    issues.extend(validate_leakage(manifest, nodes))
    spatial = spatial_reconstructability(nodes, manifest)
    issues.extend(spatial["issues"])

    payload = {
        "bundle": bundle_dir.as_posix(),
        "status": "failed" if any(issue["severity"] == "error" for issue in issues) else "passed_with_findings",
        "issue_count": len(issues),
        "issues": sorted(issues, key=lambda issue: (severity_rank(issue["severity"]), issue["code"])),
        "spatial_reconstructability": {
            key: value for key, value in spatial.items() if key != "issues"
        },
    }
    if output_path is not None:
        write_json(output_path, payload)
    return payload


def issue(
    severity: str,
    code: str,
    message: str,
    *,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "message": message,
        "evidence": evidence or {},
    }


def severity_rank(severity: str) -> int:
    return {"error": 0, "warning": 1, "info": 2}.get(severity, 3)


def validate_identifiers(
    nodes: pd.DataFrame, edges: pd.DataFrame, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    issues = []
    key_cols = ["patient_id", "timepoint_id", "node_id"]
    duplicate_nodes = int(nodes.duplicated(key_cols).sum()) if all(c in nodes for c in key_cols) else 0
    if duplicate_nodes:
        issues.append(
            issue(
                "error",
                "duplicate_node_identifiers",
                "Node identifiers are not unique within patient/timepoint.",
                evidence={"duplicate_count": duplicate_nodes},
            )
        )
    for table_name, df in [("nodes", nodes), ("edges", edges)]:
        if "patient_id" in df and set(df["patient_id"].dropna().astype(str)) != {manifest["patient_id"]}:
            issues.append(
                issue(
                    "error",
                    "inconsistent_patient_mapping",
                    f"{table_name} patient_id values do not match manifest patient_id.",
                    evidence={
                        "manifest_patient_id": manifest["patient_id"],
                        "table_values": sorted(set(df["patient_id"].dropna().astype(str))),
                    },
                )
            )
    return issues


def validate_edges(
    nodes: pd.DataFrame, edges: pd.DataFrame, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    issues = []
    node_ids = set(nodes["node_id"].astype("int64").tolist())
    endpoints = set(edges["source_node_id"].dropna().astype("int64")).union(
        set(edges["target_node_id"].dropna().astype("int64"))
    )
    dangling = sorted(endpoints - node_ids)
    if dangling:
        issues.append(
            issue(
                "error",
                "dangling_edge_endpoints",
                "Edges reference node identifiers absent from nodes.parquet.",
                evidence={"count": len(dangling), "examples": dangling[:10]},
            )
        )
    self_loops = int((edges["source_node_id"] == edges["target_node_id"]).sum())
    if self_loops:
        issues.append(
            issue(
                "warning",
                "self_loops",
                "Self-loop edges are present.",
                evidence={"count": self_loops},
            )
        )
    pairs = set(
        zip(
            edges["source_node_id"].dropna().astype("int64"),
            edges["target_node_id"].dropna().astype("int64"),
        )
    )
    asymmetric = sum(1 for source, target in pairs if source != target and (target, source) not in pairs)
    if asymmetric:
        severity = "info" if manifest.get("edge_semantics", {}).get("directed") else "warning"
        issues.append(
            issue(
                severity,
                "asymmetric_edges",
                "Some edges do not have a reverse counterpart.",
                evidence={"count": int(asymmetric), "directed": manifest.get("edge_semantics", {}).get("directed")},
            )
        )
    if "knn_k" in edges and edges["knn_k"].notna().any():
        expected = int(edges["knn_k"].dropna().iloc[0])
        outgoing = edges.groupby("source_node_id").size()
        inconsistent = int((outgoing != expected).sum())
        missing_sources = len(node_ids - set(outgoing.index.astype("int64")))
        if inconsistent or missing_sources:
            issues.append(
                issue(
                    "warning",
                    "inconsistent_k",
                    "Outgoing edge counts differ from declared knn_k for at least one node.",
                    evidence={
                        "expected_knn_k": expected,
                        "inconsistent_sources": inconsistent,
                        "missing_sources": missing_sources,
                    },
                )
            )
    if "patient_id" in edges and edges["patient_id"].nunique(dropna=True) > 1:
        issues.append(
            issue(
                "error",
                "cross_patient_edges",
                "Edge table contains more than one patient_id.",
                evidence={"patient_ids": sorted(edges["patient_id"].dropna().astype(str).unique())},
            )
        )
    return issues


def validate_labels_and_features(nodes: pd.DataFrame, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    issues = []
    if "seg_label" not in nodes or nodes["seg_label"].isna().any():
        issues.append(
            issue(
                "warning",
                "missing_labels",
                "At least one node lacks seg_label, or the field is absent.",
                evidence={"missing": int(nodes.get("seg_label", pd.Series(dtype=float)).isna().sum())},
            )
        )
    elif (pd.to_numeric(nodes["seg_label"], errors="coerce") < 0).any():
        issues.append(issue("warning", "invalid_labels", "Negative seg_label values are present."))
    numeric = nodes.select_dtypes(include=[np.number])
    nonfinite_counts = {
        column: int((~np.isfinite(numeric[column].astype(float))).sum())
        for column in numeric.columns
        if (~np.isfinite(numeric[column].astype(float))).any()
    }
    allowed_nonfinite = {"world_x_mm", "world_y_mm", "world_z_mm", "similarity_strength", "module"}
    actionable = {k: v for k, v in nonfinite_counts.items() if k not in allowed_nonfinite}
    if actionable:
        issues.append(
            issue(
                "error",
                "non_finite_feature_values",
                "Non-finite numeric values are present outside allowed unavailable geometry/similarity fields.",
                evidence=actionable,
            )
        )
    if "module" in nonfinite_counts:
        issues.append(
            issue(
                "warning",
                "missing_module_assignments",
                "Some nodes lack KMeans module assignments; module is quarantined from model features.",
                evidence={"missing_count": nonfinite_counts["module"]},
            )
        )
    if "seg_label" in nodes:
        label = pd.to_numeric(nodes["seg_label"], errors="coerce")
        proxy_columns = []
        for column in numeric.columns:
            if column == "seg_label":
                continue
            values = pd.to_numeric(nodes[column], errors="coerce")
            valid = label.notna() & values.notna()
            if valid.any() and values[valid].equals(label[valid]):
                proxy_columns.append(column)
            elif valid.sum() > 3 and values[valid].nunique() <= label[valid].nunique():
                grouped = pd.DataFrame({"value": values[valid], "label": label[valid]})
                if grouped.groupby("value")["label"].nunique().max() == 1:
                    proxy_columns.append(column)
        if proxy_columns:
            issues.append(
                issue(
                    "warning",
                    "suspicious_label_proxies",
                    "One or more numeric columns are exact or deterministic proxies for seg_label.",
                    evidence={"columns": proxy_columns[:20]},
                )
            )
    return issues


def validate_spatial(nodes: pd.DataFrame, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    issues = []
    geometry = manifest.get("spatial_geometry", {}).get("geometry", {})
    shape = geometry.get("shape")
    coord_cols = ["voxel_i", "voxel_j", "voxel_k"]
    if not all(column in nodes for column in coord_cols):
        issues.append(issue("warning", "nodes_lacking_spatial_mappings", "Voxel coordinate columns are absent."))
        return issues
    missing_coords = int(nodes[coord_cols].isna().any(axis=1).sum())
    if missing_coords:
        issues.append(
            issue(
                "warning",
                "nodes_lacking_spatial_mappings",
                "Some nodes lack complete voxel coordinates.",
                evidence={"count": missing_coords},
            )
        )
    if shape:
        bounds = []
        for column, limit in zip(coord_cols, shape):
            values = pd.to_numeric(nodes[column], errors="coerce")
            out = int(((values < 0) | (values >= int(limit))).sum())
            if out:
                bounds.append({"column": column, "limit": int(limit), "out_of_bounds": out})
        if bounds:
            issues.append(
                issue(
                    "error",
                    "coordinates_outside_image_bounds",
                    "Node voxel coordinates fall outside the reference image shape.",
                    evidence={"bounds": bounds},
                )
            )
    else:
        issues.append(
            issue(
                "warning",
                "missing_reference_geometry",
                "Reference image geometry is unavailable, so coordinate bounds cannot be validated.",
            )
        )
    inconsistencies = [
        item
        for item in manifest.get("spatial_geometry", {}).get("modality_geometry_consistency", [])
        if item.get("shape_matches_reference") is False or item.get("spacing_matches_reference") is False
    ]
    if inconsistencies:
        issues.append(
            issue(
                "warning",
                "affine_spacing_inconsistencies",
                "At least one modality shape or spacing differs from the reference mask.",
                evidence={"modalities": inconsistencies},
            )
        )
    if not manifest.get("mri_modalities"):
        issues.append(issue("warning", "patient_lacking_images", "Manifest contains no MRI modality references."))
    if not manifest.get("expert_masks"):
        issues.append(issue("warning", "patient_lacking_expert_masks", "Manifest contains no expert mask references."))
    return issues


def validate_graph_stats(nodes: pd.DataFrame, edges: pd.DataFrame) -> list[dict[str, Any]]:
    issues = []
    stats = edges.groupby("source_node_id", dropna=False).agg(
        degree=("target_node_id", "count"),
        distance_sum=("distance", "sum"),
        similarity_strength=("similarity_weight", "sum"),
    )
    merged = nodes[["node_id", "degree", "distance_sum", "similarity_strength"]].merge(
        stats,
        left_on="node_id",
        right_index=True,
        how="left",
        suffixes=("_supplied", "_computed"),
    )
    merged[["degree_computed", "distance_sum_computed", "similarity_strength_computed"]] = merged[
        ["degree_computed", "distance_sum_computed", "similarity_strength_computed"]
    ].fillna(0)
    degree_bad = int((merged["degree_supplied"].astype(int) != merged["degree_computed"].astype(int)).sum())
    distance_bad = int(
        (~np.isclose(merged["distance_sum_supplied"].astype(float), merged["distance_sum_computed"].astype(float))).sum()
    )
    if degree_bad or distance_bad:
        issues.append(
            issue(
                "error",
                "graph_statistics_mismatch",
                "Supplied degree or distance_sum differs from values recomputed from edges.",
                evidence={"degree_mismatches": degree_bad, "distance_sum_mismatches": distance_bad},
            )
        )
    supplied_similarity = merged["similarity_strength_supplied"].astype(float)
    if np.isfinite(supplied_similarity).any():
        sim_bad = int(
            (~np.isclose(supplied_similarity.fillna(0), merged["similarity_strength_computed"].astype(float))).sum()
        )
        if sim_bad:
            issues.append(
                issue(
                    "error",
                    "similarity_statistics_mismatch",
                    "Supplied similarity_strength differs from values recomputed from edges.",
                    evidence={"mismatches": sim_bad},
                )
            )
    return issues


def validate_leakage(manifest: dict[str, Any], nodes: pd.DataFrame) -> list[dict[str, Any]]:
    issues = []
    provenance = manifest.get("preprocessing_provenance", {})
    node_selection = str(provenance.get("node_selection", "")).lower()
    if "segmentation" in node_selection or "seg > 0" in node_selection:
        issues.append(
            issue(
                "warning",
                "graph_inclusion_depends_on_expert_mask",
                "Graph node inclusion appears to depend on the expert segmentation mask.",
                evidence={"node_selection": provenance.get("node_selection")},
            )
        )
    module_generation = str(provenance.get("module_generation", "")).lower()
    if "kmeans" in module_generation:
        issues.append(
            issue(
                "info",
                "modules_fold_scope_unresolved",
                "KMeans module fitting scope is per graph artifact here, but fold-safety must be enforced by downstream CV code.",
                evidence={"module_generation": provenance.get("module_generation")},
            )
        )
    feature_cols = [column for column in nodes.columns if column.startswith("source__") and column.endswith("_z")]
    if feature_cols and "seg_label" in nodes:
        issues.append(
            issue(
                "info",
                "features_sampled_inside_expert_mask",
                "Feature values are sampled only at expert-mask-positive graph nodes; downstream models must not treat this as full-image sampling.",
                evidence={"feature_columns": feature_cols[:20]},
            )
        )
    return issues


def spatial_reconstructability(nodes: pd.DataFrame, manifest: dict[str, Any]) -> dict[str, Any]:
    issues = []
    geometry = manifest.get("spatial_geometry", {}).get("geometry", {})
    shape = geometry.get("shape")
    has_voxels = all(column in nodes for column in ["voxel_i", "voxel_j", "voxel_k"]) and not nodes[
        ["voxel_i", "voxel_j", "voxel_k"]
    ].isna().any().any()
    metrics = manifest.get("provenance", {}).get("metrics", {})
    sampled = int(metrics.get("sampled_nodes", len(nodes)))
    tumor_voxels = metrics.get("tumor_voxels")
    if has_voxels and shape and tumor_voxels is not None and sampled == int(tumor_voxels):
        status = "voxel-exact reconstruction supported"
        reason = "Every expert-mask-positive voxel appears represented by one graph node, and reference geometry is available."
    elif has_voxels and shape:
        status = "approximate reconstruction supported"
        reason = "Node predictions can be placed back at sampled voxel coordinates, but sampled nodes do not cover every mask voxel."
        issues.append(
            issue(
                "warning",
                "dense_metrics_not_supported",
                "Dice/HD95 should not be reported as dense metrics for this bundle without a full voxel or region mapping.",
                evidence={"sampled_nodes": sampled, "tumor_voxels": tumor_voxels},
            )
        )
    else:
        status = "reconstruction not supported by current files"
        reason = "Reference geometry or node voxel coordinates are unavailable."
    return {
        "status": status,
        "evidence": {
            "has_voxel_coordinates": bool(has_voxels),
            "reference_shape": shape,
            "sampled_nodes": sampled,
            "tumor_voxels": tumor_voxels,
        },
        "dice_hd95_note": "HD95 must be computed in physical millimeters only after dense/reference mask alignment is supported.",
        "reason": reason,
        "issues": issues,
    }
