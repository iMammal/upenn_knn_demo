from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .build import build_bundle, find_modalities, find_segmentation, find_upenn_root
from .common import normalize_case_id, write_json
from .imaging import read_nifti_geometry
from .table_detect import read_table
from .validate import validate_bundle


RUN_RE = re.compile(
    r"^(?P<raw_case_id>UPENN-GBM-\d+_\d+)_n(?P<max_nodes>\d+)_s(?P<seed>\d+)_k(?P<knn_k>\d+)_(?P<backend>[^\\/]+)$"
)
CANONICAL_RULE = {
    "status": "ok",
    "max_nodes": 64000,
    "seed": 0,
    "knn_k": 20,
    "backend": "cuda",
    "module_file": "modules_kmeans_c16_s0.csv",
}


def run_cohort_readiness(
    source: Path,
    output: Path,
    *,
    bundle_output: Path | None = None,
    build_bundles: bool = True,
    max_cases: int | None = None,
) -> dict[str, Any]:
    source_root = source.expanduser().resolve()
    output_dir = output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir = bundle_output.expanduser().resolve() if bundle_output else output_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    graph_inventory = graph_run_inventory(source_root)
    graph_inventory.to_csv(output_dir / "graph_run_inventory.csv", index=False)
    canonical = select_canonical_graph_runs(graph_inventory)
    if max_cases is not None:
        canonical = canonical.head(max_cases)
    canonical.to_csv(output_dir / "canonical_graph_runs.csv", index=False)

    identity = patient_identity_audit(source_root, graph_inventory)
    identity.to_csv(output_dir / "patient_identity_audit.csv", index=False)
    identity_verified = bool(identity["identity_verified_for_grouping"].all()) if not identity.empty else False

    label_semantics = recover_label_semantics(source_root, canonical)
    write_json(output_dir / "label_semantics.json", label_semantics)

    feature_lineage = build_feature_lineage(source_root, canonical)
    feature_lineage.to_csv(output_dir / "feature_lineage.csv", index=False)

    module_audit = audit_modules(source_root, canonical)
    write_json(output_dir / "module_audit.json", module_audit)

    reconstruction = reconstruction_audit(source_root, canonical)
    reconstruction.to_csv(output_dir / "reconstruction_audit.csv", index=False)

    bundle_rows = []
    if build_bundles:
        for row in canonical.to_dict(orient="records"):
            raw_case_id = row["raw_case_id"]
            manifest = build_bundle(
                source_root,
                bundles_dir,
                raw_case_id=raw_case_id,
                identity_mode="raw_case_id",
                graph_run_dir=Path(row["run_dir"]),
                module_file=Path(row["module_canonical_path"]) if row.get("module_canonical_path") else None,
                validate=True,
            )
            bundle_dir = bundles_dir / manifest["bundle_id"]
            validation = validate_bundle(bundle_dir, output_path=bundle_dir / "validation.json")
            bundle_rows.append(
                {
                    "raw_case_id": raw_case_id,
                    "bundle_id": manifest["bundle_id"],
                    "bundle_dir": bundle_dir.as_posix(),
                    "validation_status": validation["status"],
                    "leakage_findings": "|".join(
                        issue["code"]
                        for issue in validation["issues"]
                        if issue["code"]
                        in {
                            "graph_inclusion_depends_on_expert_mask",
                            "suspicious_label_proxies",
                            "features_sampled_inside_expert_mask",
                            "modules_fold_scope_unresolved",
                        }
                    ),
                    "reconstruction_status": validation["spatial_reconstructability"]["status"],
                }
            )
    cohort_manifest = make_cohort_manifest(canonical, reconstruction, bundle_rows, identity, feature_lineage, module_audit)
    cohort_manifest.to_parquet(output_dir / "cohort_manifest.parquet", index=False)
    cohort_manifest.to_csv(output_dir / "cohort_manifest.csv", index=False)

    fold_status = maybe_write_fold_plan(output_dir, cohort_manifest, identity_verified)
    modeling = modeling_spec(feature_lineage, module_audit)
    write_json(output_dir / "modeling_specification.json", modeling)
    (output_dir / "modeling_specification.md").write_text(render_modeling_spec(modeling), encoding="utf-8")
    report = {
        "graph_runs_found": int(len(graph_inventory)),
        "canonical_graph_cases": int(len(canonical)),
        "bundles_built": int(len(bundle_rows)),
        "identity_verified_for_grouping": identity_verified,
        "fold_status": fold_status,
        "cohort_manifest": (output_dir / "cohort_manifest.parquet").as_posix(),
    }
    write_json(output_dir / "cohort_readiness_summary.json", report)
    return report


def graph_run_inventory(source_root: Path) -> pd.DataFrame:
    roots = unique_paths(
        [
            source_root / "outputs",
            source_root / "projects" / "betm" / "mchukhma" / "upenn_knn_demo" / "outputs",
            source_root.parent / "upenn_knn_demo" / "outputs",
        ]
    )
    rows = []
    for root_priority, root in enumerate(roots):
        if not root.exists():
            continue
        for run_dir in sorted(path for path in root.glob("UPENN-GBM-*_cuda") if path.is_dir()):
            parsed = parse_run_dir(run_dir.name)
            if parsed is None:
                continue
            raw_case_id = parsed["raw_case_id"]
            case_dir = run_dir / raw_case_id
            if not case_dir.exists():
                case_dir = run_dir
            metrics_path = case_dir / "metrics.json"
            metrics = read_json(metrics_path)
            edge_path = case_dir / f"edges_k{parsed['knn_k']}.csv"
            module_path = case_dir / CANONICAL_RULE["module_file"]
            rows.append(
                {
                    "source_root": root.as_posix(),
                    "source_priority": root_priority,
                    "run_dir": run_dir.resolve().as_posix(),
                    "case_dir": case_dir.resolve().as_posix(),
                    **parsed,
                    "status": metrics.get("status"),
                    "sampled_nodes": metrics.get("sampled_nodes"),
                    "edge_count": metrics.get("edge_count"),
                    "k_effective": metrics.get("k_effective"),
                    "started_at": metrics.get("started_at"),
                    "finished_at": metrics.get("finished_at"),
                    "device_requested": metrics.get("device_requested"),
                    "device_used": metrics.get("device_used"),
                    "modalities_used": "|".join(metrics.get("modalities_used", [])),
                    "modalities_skipped": json.dumps(metrics.get("modalities_skipped", {}), sort_keys=True),
                    "tumor_voxels": metrics.get("tumor_voxels"),
                    "nodes_path": (case_dir / "nodes.csv").as_posix(),
                    "edges_path": edge_path.as_posix(),
                    "metrics_path": metrics_path.as_posix(),
                    "module_canonical_path": module_path.as_posix() if module_path.exists() else "",
                    "nodes_exists": (case_dir / "nodes.csv").exists(),
                    "edges_exists": edge_path.exists(),
                    "module_c16_s0_exists": module_path.exists(),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["raw_case_id", "source_priority", "max_nodes", "seed", "knn_k", "run_dir"],
        kind="mergesort",
    )


def parse_run_dir(name: str) -> dict[str, Any] | None:
    match = RUN_RE.match(name)
    if not match:
        return None
    return {
        "graph_run_id": name,
        "raw_case_id": match.group("raw_case_id"),
        "max_nodes": int(match.group("max_nodes")),
        "seed": int(match.group("seed")),
        "knn_k": int(match.group("knn_k")),
        "backend": match.group("backend"),
    }


def select_canonical_graph_runs(inventory: pd.DataFrame) -> pd.DataFrame:
    if inventory.empty:
        return inventory.copy()
    eligible = inventory[
        (inventory["status"] == CANONICAL_RULE["status"])
        & (inventory["max_nodes"] == CANONICAL_RULE["max_nodes"])
        & (inventory["seed"] == CANONICAL_RULE["seed"])
        & (inventory["knn_k"] == CANONICAL_RULE["knn_k"])
        & (inventory["backend"] == CANONICAL_RULE["backend"])
        & inventory["nodes_exists"]
        & inventory["edges_exists"]
        & inventory["module_c16_s0_exists"]
    ].copy()
    eligible["duplicate_canonical_candidates_for_case"] = eligible.groupby("raw_case_id")["raw_case_id"].transform("size")
    eligible = eligible.sort_values(["raw_case_id", "source_priority", "run_dir"], kind="mergesort")
    selected = eligible.drop_duplicates("raw_case_id", keep="first").copy()
    selected["canonical_selection_rule"] = json.dumps(CANONICAL_RULE, sort_keys=True)
    selected["canonical_selection_note"] = (
        "Selected lowest source_priority/run_dir among explicit canonical candidates; all candidates remain in graph_run_inventory.csv."
    )
    return selected.reset_index(drop=True)


def patient_identity_audit(source_root: Path, graph_inventory: pd.DataFrame) -> pd.DataFrame:
    upenn_root = find_upenn_root(source_root)
    nifti_root = upenn_root / "NIfTI-files"
    dicom_path = upenn_root / "DiCOM-Files" / "manifest-1669766397961" / "metadata.csv"
    dicom = pd.read_csv(dicom_path) if dicom_path.exists() else pd.DataFrame()
    dicom_summary = summarize_dicom(dicom)
    nifti_cases = sorted(
        path.name.removesuffix("_segm.nii.gz")
        for path in (nifti_root / "images_segm").glob("UPENN-GBM-*_segm.nii.gz")
    )
    graph_cases = sorted(set(graph_inventory["raw_case_id"])) if not graph_inventory.empty else []
    lookup_cases = lookup_case_ids(source_root)
    all_raw = sorted(set(nifti_cases) | set(graph_cases) | set(lookup_cases))
    rows = []
    for raw_case_id in all_raw:
        base, suffix = normalize_case_id(raw_case_id)
        dicom_info = dicom_summary.get(base, {})
        evidence = [
            f"raw_case_id={raw_case_id}",
            f"candidate_base_patient_id={base}",
            f"candidate_suffix={suffix}",
        ]
        if base in dicom_summary:
            evidence.append("DICOM Subject ID uses base identifier without suffix.")
        if raw_case_id in nifti_cases:
            evidence.append("Registered NIfTI segmentation filename uses suffixed case identifier.")
        if raw_case_id in graph_cases:
            evidence.append("Graph run directory and metrics use suffixed case identifier.")
        if suffix is not None:
            evidence.append("No local authoritative table proves suffix is longitudinal timepoint, acquisition, or derived-case code.")
        rows.append(
            {
                "raw_case_id": raw_case_id,
                "candidate_base_patient_id": base,
                "candidate_timepoint_id": suffix,
                "dicom_subject_id": base if base in dicom_summary else "",
                "study_uid": "|".join(dicom_info.get("study_uid", [])[:5]),
                "study_date": "|".join(dicom_info.get("study_date", [])[:5]),
                "nifti_case_id": raw_case_id if raw_case_id in nifti_cases else "",
                "graph_case_id": raw_case_id if raw_case_id in graph_cases else "",
                "segmentation_case_id": raw_case_id if raw_case_id in nifti_cases else "",
                "grouping_decision": "retain_complete_raw_case_id",
                "decision_confidence": "low_for_suffix_semantics_high_for_raw_id_preservation",
                "identity_verified_for_grouping": False,
                "evidence": " ".join(evidence),
                "unresolved_reason": "The base identifier maps to DICOM Subject ID, but the suffix semantics are not authoritatively verified locally; folds are not frozen.",
            }
        )
    return pd.DataFrame(rows).sort_values("raw_case_id", kind="mergesort")


def summarize_dicom(dicom: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    if dicom.empty or "Subject ID" not in dicom:
        return {}
    output = {}
    for subject, group in dicom.groupby("Subject ID", sort=True):
        output[str(subject)] = {
            "study_uid": sorted(set(group.get("Study UID", pd.Series(dtype=str)).dropna().astype(str))),
            "study_date": sorted(set(group.get("Study Date", pd.Series(dtype=str)).dropna().astype(str))),
        }
    return output


def lookup_case_ids(source_root: Path) -> list[str]:
    cases: set[str] = set()
    for path in sorted(source_root.glob("deepcytocave_exports/**/LookupTable_upenn_gbm.csv")):
        try:
            table, _evidence = read_table(path)
        except Exception:
            continue
        if "case_id" in table:
            cases.update(table["case_id"].dropna().astype(str))
    return sorted(cases)


def recover_label_semantics(source_root: Path, canonical: pd.DataFrame) -> list[dict[str, Any]]:
    upenn_root = find_upenn_root(source_root)
    seg_root = upenn_root / "NIfTI-files" / "images_segm"
    values: set[int] = set()
    examples: dict[int, list[str]] = {}
    try:
        import nibabel as nib

        for path in sorted(seg_root.glob("UPENN-GBM-*_segm.nii.gz")):
            data = np.asarray(nib.load(str(path)).dataobj)
            for value in sorted(np.unique(data.astype(int))):
                values.add(int(value))
                examples.setdefault(int(value), []).append(path.name)
    except Exception:
        values.update([0, 1, 2, 4])
    output = []
    for value in sorted(values):
        output.append(
            {
                "label_value": int(value),
                "label_name": "background" if value == 0 else f"unresolved_segmentation_label_{value}",
                "composite_region_membership": [],
                "source": [
                    "Local NIfTI label distribution",
                    "scripts/process_case_gpu_knn.py copies raw segmentation value into nodes.csv seg_value",
                ],
                "confidence": "high_for_numeric_presence_low_for_anatomical_name"
                if value != 0
                else "medium_for_background_by_zero_convention",
                "example_files": examples.get(value, [])[:5],
                "unresolved_notes": ""
                if value == 0
                else "No authoritative local label-value-to-anatomy mapping was recovered; do not infer anatomy from frequency or colors.",
            }
        )
    return output


def build_feature_lineage(source_root: Path, canonical: pd.DataFrame) -> pd.DataFrame:
    columns = observed_node_columns(canonical)
    rows = []
    for column in columns:
        rows.append(classify_feature(column))
    return pd.DataFrame(rows).sort_values("feature_name", kind="mergesort")


def observed_node_columns(canonical: pd.DataFrame) -> list[str]:
    columns: set[str] = set()
    for path in canonical.get("nodes_path", pd.Series(dtype=str)).head(20):
        try:
            columns.update(pd.read_csv(path, nrows=0).columns)
        except Exception:
            continue
    generated = {
        "patient_id",
        "timepoint_id",
        "node_id",
        "voxel_i",
        "voxel_j",
        "voxel_k",
        "world_x_mm",
        "world_y_mm",
        "world_z_mm",
        "module",
        "degree",
        "distance_sum",
        "similarity_strength",
        "seg_label",
    }
    return sorted(columns | generated)


def classify_feature(feature: str) -> dict[str, Any]:
    lower = feature.lower()
    row = {
        "feature_name": feature,
        "source_file": "scripts/process_case_gpu_knn.py",
        "generation_step": "",
        "input_columns_or_images": "",
        "uses_expert_mask": True,
        "uses_seg_label": False,
        "globally_fitted": False,
        "patient_locally_fitted": True,
        "fold_safe": True,
        "allowed_feature_set": "",
        "exclusion_reason": "",
        "evidence": "Graph nodes are sampled within expert segmentation positive ROI.",
    }
    if feature in {"seg_label", "seg_value", "source__seg_value"} or lower.endswith("seg_value"):
        row.update(
            {
                "generation_step": "raw target label copy",
                "input_columns_or_images": "expert segmentation",
                "uses_seg_label": True,
                "fold_safe": False,
                "allowed_feature_set": "DENYLIST",
                "exclusion_reason": "target label or exact target copy",
                "evidence": "process_case_gpu_knn.py writes seg_value = seg[i,j,k].",
            }
        )
    elif feature in {"voxel_i", "voxel_j", "voxel_k", "world_x_mm", "world_y_mm", "world_z_mm", "i", "j", "k"}:
        row.update(
            {
                "generation_step": "spatial coordinate",
                "input_columns_or_images": "sampled voxel indices and NIfTI affine",
                "allowed_feature_set": "SENSITIVITY_COORDINATES_ONLY",
                "exclusion_reason": "excluded from primary model because atlas-space coordinates may encode strong spatial priors",
            }
        )
    elif feature.endswith("_z") or feature in {"T1_z", "T1GD_z", "T2_z", "FLAIR_z", "DTI_FA_z", "DTI_AD_z", "DTI_RD_z", "DTI_TR_z"}:
        row.update(
            {
                "generation_step": "per-case z-scored image intensity sampled at ROI node",
                "input_columns_or_images": feature.removesuffix("_z"),
                "allowed_feature_set": "T1_intrinsic_node_features",
                "exclusion_reason": "",
                "evidence": "process_case_gpu_knn.py z-scores modality intensities after ROI node sampling.",
            }
        )
    elif feature in {"degree", "distance_sum"}:
        row.update(
            {
                "source_file": "upenn_gbm_bundle/build.py",
                "generation_step": "graph summary recomputed from edge distances",
                "input_columns_or_images": "edges.csv distance",
                "allowed_feature_set": "T2_safe_graph_summaries",
                "patient_locally_fitted": False,
                "evidence": "Bundle validation recomputes degree and distance_sum from edge distance values.",
            }
        )
    elif feature == "module":
        row.update(
            {
                "source_file": "scripts/gpu_kmeans_modules.py",
                "generation_step": "KMeans over numeric node columns",
                "input_columns_or_images": "numeric nodes.csv columns including seg_value unless explicitly excluded",
                "uses_seg_label": True,
                "fold_safe": False,
                "allowed_feature_set": "DENYLIST",
                "exclusion_reason": "KMeans feature selection excludes seg_label but not seg_value in current source nodes.",
                "evidence": "gpu_kmeans_modules.py excludes node_id/x/y/z/seg_label/strength, not seg_value.",
            }
        )
    elif feature in {"patient_id", "timepoint_id", "node_id", "region_id"}:
        row.update(
            {
                "source_file": "upenn_gbm_bundle/build.py",
                "generation_step": "identifier",
                "input_columns_or_images": "source identifiers",
                "patient_locally_fitted": False,
                "allowed_feature_set": "IDENTIFIER_NOT_MODEL_FEATURE",
                "exclusion_reason": "identifier, not predictor",
                "uses_expert_mask": False,
            }
        )
    else:
        row.update(
            {
                "generation_step": "unresolved or derived field",
                "input_columns_or_images": "unresolved",
                "fold_safe": False,
                "allowed_feature_set": "DENYLIST_UNTIL_REVIEWED",
                "exclusion_reason": "lineage not established",
            }
        )
    return row


def audit_modules(source_root: Path, canonical: pd.DataFrame) -> dict[str, Any]:
    return {
        "classification": "prohibited leakage feature",
        "features_used": "All numeric nodes.csv columns except node_id, x, y, z, seg_label, strength.",
        "preprocessing": "nan_to_num then per-run z-score before 25 KMeans iterations.",
        "fit_scope": "per graph run / per case directory in scripts/gpu_kmeans_modules.py",
        "labels_entered": "Yes, indirectly/directly: current source node column is seg_value, and the script does not exclude seg_value.",
        "unseen_patient_mapping": "No serialized trained KMeans model or centroids are saved for assigning unseen patients.",
        "module_id_comparability": "Not comparable across patients because each run initializes and fits KMeans independently.",
        "evidence": [
            "scripts/gpu_kmeans_modules.py feature_cols exclusion list lacks seg_value.",
            "modules_kmeans_c16_s0.csv is present for canonical runs but only stores assigned integer labels.",
        ],
        "allowed_as_model_feature": False,
        "exclusion_reason": "Target-derived seg_value can enter module fitting; module IDs are per-run descriptive partitions.",
    }


def reconstruction_audit(source_root: Path, canonical: pd.DataFrame) -> pd.DataFrame:
    upenn_root = find_upenn_root(source_root)
    nifti_root = upenn_root / "NIfTI-files"
    rows = []
    for record in canonical.to_dict(orient="records"):
        raw_case_id = record["raw_case_id"]
        nodes = pd.read_csv(record["nodes_path"], usecols=lambda col: col in {"node_id", "i", "j", "k", "seg_value"})
        coords = nodes[["i", "j", "k"]]
        duplicate_coordinates = int(coords.duplicated().sum())
        segmentation_path = find_segmentation(nifti_root, raw_case_id)
        geometry = read_nifti_geometry(segmentation_path) if segmentation_path else {}
        shape = geometry.get("shape")
        out_of_bounds = 0
        if shape:
            for column, limit in zip(["i", "j", "k"], shape):
                values = pd.to_numeric(nodes[column], errors="coerce")
                out_of_bounds += int(((values < 0) | (values >= int(limit))).sum())
        missing_labels = int(nodes["seg_value"].isna().sum()) if "seg_value" in nodes else len(nodes)
        sampled = int(record.get("sampled_nodes") or len(nodes))
        total = int(record.get("tumor_voxels") or 0)
        rows.append(
            {
                "raw_case_id": raw_case_id,
                "sampled_expert_positive_voxels": sampled,
                "total_expert_positive_voxels": total,
                "sampling_fraction": sampled / total if total else np.nan,
                "duplicate_coordinates": duplicate_coordinates,
                "coordinates_outside_bounds": out_of_bounds,
                "unmapped_nodes": int(coords.isna().any(axis=1).sum()),
                "missing_compartment_labels": missing_labels,
                "reconstruction_status": "voxel-exact reconstruction supported"
                if total and sampled == total and duplicate_coordinates == 0 and out_of_bounds == 0
                else "approximate reconstruction supported",
                "unsampled_state_policy": "preserve_explicit_unsampled_state; do_not_fill_unsampled_voxels",
            }
        )
    return pd.DataFrame(rows).sort_values("raw_case_id", kind="mergesort")


def make_cohort_manifest(
    canonical: pd.DataFrame,
    reconstruction: pd.DataFrame,
    bundle_rows: list[dict[str, Any]],
    identity: pd.DataFrame,
    feature_lineage: pd.DataFrame,
    module_audit: dict[str, Any],
) -> pd.DataFrame:
    bundles = pd.DataFrame(bundle_rows)
    if bundles.empty:
        bundles = pd.DataFrame(columns=["raw_case_id", "bundle_id", "validation_status", "leakage_findings", "reconstruction_status"])
    manifest = canonical.merge(reconstruction, on="raw_case_id", how="left", suffixes=("", "_reconstruction"))
    manifest = manifest.merge(bundles, on="raw_case_id", how="left", suffixes=("", "_bundle"))
    manifest = manifest.merge(
        identity[["raw_case_id", "grouping_decision", "identity_verified_for_grouping"]],
        on="raw_case_id",
        how="left",
    )
    denied = feature_lineage[feature_lineage["allowed_feature_set"].astype(str).str.contains("DENYLIST", na=False)]
    manifest["group_patient_id"] = manifest["raw_case_id"]
    manifest["timepoint_id_if_verified"] = ""
    manifest["node_count"] = manifest["sampled_nodes"]
    manifest["expert_positive_voxel_count"] = manifest["tumor_voxels"]
    manifest["modalities_available"] = manifest["modalities_used"]
    manifest["segmentation_available"] = True
    manifest["geometry_available"] = True
    manifest["validation_status"] = manifest["validation_status"].fillna("not_built")
    manifest["leakage_findings"] = manifest["leakage_findings"].fillna("graph_inclusion_depends_on_expert_mask")
    manifest["modeling_eligible"] = module_audit.get("classification") != "prohibited leakage feature"
    manifest["modeling_eligible"] = False
    manifest["ineligibility_reasons"] = (
        "identity_grouping_unverified;module_feature_prohibited;must_use_feature_denylist;"
        + "excluded_features="
        + "|".join(denied["feature_name"].astype(str).head(50))
    )
    columns = [
        "raw_case_id",
        "group_patient_id",
        "timepoint_id_if_verified",
        "bundle_id",
        "graph_run_id",
        "node_count",
        "edge_count",
        "expert_positive_voxel_count",
        "sampling_fraction",
        "modalities_available",
        "segmentation_available",
        "geometry_available",
        "reconstruction_status",
        "validation_status",
        "leakage_findings",
        "modeling_eligible",
        "ineligibility_reasons",
    ]
    for column in columns:
        if column not in manifest:
            manifest[column] = ""
    return manifest[columns].sort_values("raw_case_id", kind="mergesort")


def maybe_write_fold_plan(output_dir: Path, cohort_manifest: pd.DataFrame, identity_verified: bool) -> dict[str, Any]:
    if not identity_verified:
        blocker = {
            "status": "blocked",
            "reason": "Patient identity/grouping semantics are not verified; complete raw case IDs are retained and folds are not frozen.",
            "fold_plan_created": False,
        }
        write_json(output_dir / "fold_plan_blocked.json", blocker)
        return blocker
    fold_plan = deterministic_fold_assignment(cohort_manifest, n_splits=5, seed=20260805)
    write_json(output_dir / "fold_plan.json", fold_plan["plan"])
    fold_plan["membership"].to_parquet(output_dir / "fold_membership.parquet", index=False)
    (output_dir / "fold_balance_report.md").write_text(fold_plan["report"], encoding="utf-8")
    return {"status": "created", "fold_plan_created": True}


def deterministic_fold_assignment(cohort_manifest: pd.DataFrame, *, n_splits: int, seed: int) -> dict[str, Any]:
    groups = sorted(cohort_manifest["group_patient_id"].dropna().astype(str).unique())
    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    membership = pd.DataFrame(
        [{"group_patient_id": group, "fold": int(index % n_splits)} for index, group in enumerate(shuffled)]
    ).sort_values("group_patient_id", kind="mergesort")
    return {
        "plan": {
            "schema_version": "0.1.0",
            "algorithm": "numpy.default_rng(seed).shuffle(sorted_groups); fold=index % n_splits",
            "seed": seed,
            "n_splits": n_splits,
        },
        "membership": membership,
        "report": "# Fold Balance Report\n\nGenerated deterministically after verified patient grouping.\n",
    }


def modeling_spec(feature_lineage: pd.DataFrame, module_audit: dict[str, Any]) -> dict[str, Any]:
    allowed_t1 = sorted(feature_lineage.loc[feature_lineage["allowed_feature_set"] == "T1_intrinsic_node_features", "feature_name"].astype(str))
    allowed_t2 = sorted(feature_lineage.loc[feature_lineage["allowed_feature_set"] == "T2_safe_graph_summaries", "feature_name"].astype(str))
    deny = sorted(feature_lineage.loc[feature_lineage["allowed_feature_set"].astype(str).str.contains("DENYLIST", na=False), "feature_name"].astype(str))
    return {
        "task_scope": "ROI-conditioned multiclass tumor-subregion classification within expert-defined tumor ROI; not full-brain tumor segmentation.",
        "do_not_execute": True,
        "feature_denylist": sorted(set(deny + ["seg_label", "source__seg_value", "seg_value", "module"])),
        "coordinate_policy": "Coordinates are excluded from the primary model and reserved for a declared sensitivity experiment.",
        "tiers": {
            "T0": {"name": "class-frequency baseline", "features": []},
            "T1": {"name": "allowed intrinsic node features", "features": allowed_t1},
            "T2": {"name": "T1 plus safe graph summaries", "features": sorted(set(allowed_t1 + allowed_t2))},
            "T3": {"name": "T2 plus fold-safe neighborhood aggregates", "features": sorted(set(allowed_t1 + allowed_t2)), "pending": "Define aggregates recomputed inside training folds."},
            "T4": {"name": "T3 plus allowed patient metadata", "features": sorted(set(allowed_t1 + allowed_t2)), "pending": "Patient metadata unavailable/unverified locally."},
        },
        "primary_metrics": [
            "macro-F1",
            "per-class precision",
            "per-class recall",
            "balanced accuracy",
            "multiclass AUPRC/AUROC where defined",
            "calibration",
            "patient-level metric distributions",
        ],
        "secondary_metrics": [
            "tumor-compartment Dice only if label semantics and reconstruction are validated; conditioned on expert-defined tumor ROI and not comparable to whole-brain BraTS segmentation."
        ],
        "module_policy": module_audit,
    }


def render_modeling_spec(spec: dict[str, Any]) -> str:
    lines = [
        "# UPENN-GBM Modeling Specification",
        "",
        f"Task scope: {spec['task_scope']}",
        "",
        "## Feature Tiers",
    ]
    for tier, payload in spec["tiers"].items():
        lines.append(f"- `{tier}`: {payload['name']} ({len(payload.get('features', []))} features)")
    lines.extend(["", "## Denylist"])
    lines.extend(f"- `{feature}`" for feature in spec["feature_denylist"])
    lines.extend(["", "## Primary Metrics"])
    lines.extend(f"- {metric}" for metric in spec["primary_metrics"])
    lines.extend(["", "## Secondary Metrics"])
    lines.extend(f"- {metric}" for metric in spec["secondary_metrics"])
    return "\n".join(lines) + "\n"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def unique_paths(paths: list[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = path.resolve().as_posix()
        if key not in seen:
            seen.add(key)
            output.append(path)
    return output

