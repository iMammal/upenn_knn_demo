from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    DATASET_NAME,
    SCHEMA_VERSION,
    normalize_case_id,
    relative_path,
    sha256_file,
    source_case_id,
    utc_now,
    write_json,
)
from .imaging import read_nifti_geometry, voxel_to_world
from .validate import validate_bundle


MODALITY_FOLDERS = {
    "T1": "images_structural",
    "T1GD": "images_structural",
    "T2": "images_structural",
    "FLAIR": "images_structural",
    "DTI_FA": "images_DTI",
    "DTI_AD": "images_DTI",
    "DTI_RD": "images_DTI",
    "DTI_TR": "images_DTI",
    "DSC_ap-rCBV": "images_DSC",
    "DSC_PH": "images_DSC",
    "DSC_PSR": "images_DSC",
}
RUN_RE = re.compile(
    r"^(?P<case_id>UPENN-GBM-\d+_\d+)_n(?P<max_nodes>\d+)_s(?P<seed>\d+)_k(?P<k>\d+)"
)


def build_bundle(
    source: Path,
    output: Path,
    *,
    patient_id: str | None = None,
    timepoint_id: str | None = None,
    raw_case_id: str | None = None,
    identity_mode: str = "raw_case_id",
    graph_root: Path | None = None,
    graph_run_dir: Path | None = None,
    edge_file: Path | None = None,
    module_file: Path | None = None,
    similarity_kernel: str = "none",
    similarity_sigma: float | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    source_root = source.expanduser().resolve()
    upenn_root = find_upenn_root(source_root)
    nifti_root = upenn_root / "NIfTI-files"
    if raw_case_id is not None:
        case_id = raw_case_id
        candidate_patient_id, candidate_timepoint_id = normalize_case_id(case_id)
        if identity_mode == "raw_case_id":
            patient_id = case_id
            timepoint_id = None
        elif identity_mode == "split_verified":
            patient_id = candidate_patient_id
            timepoint_id = timepoint_id or candidate_timepoint_id
        else:
            raise ValueError(f"Unsupported identity_mode: {identity_mode}")
    elif patient_id is None:
        case_id = choose_case_id(nifti_root)
        candidate_patient_id, candidate_timepoint_id = normalize_case_id(case_id)
        if identity_mode == "raw_case_id":
            patient_id = case_id
            timepoint_id = None
        elif identity_mode == "split_verified":
            patient_id = candidate_patient_id
            timepoint_id = timepoint_id or candidate_timepoint_id
        else:
            raise ValueError(f"Unsupported identity_mode: {identity_mode}")
    else:
        normalized_patient, inferred_timepoint = normalize_case_id(patient_id)
        case_id = source_case_id(normalized_patient, timepoint_id or inferred_timepoint)
        if identity_mode == "raw_case_id":
            patient_id = case_id
            timepoint_id = None
        elif identity_mode == "split_verified":
            patient_id = normalized_patient
            timepoint_id = timepoint_id or inferred_timepoint
        else:
            raise ValueError(f"Unsupported identity_mode: {identity_mode}")

    selected_run = select_graph_run(
        case_id=case_id,
        source_root=source_root,
        explicit_graph_root=graph_root,
        explicit_graph_run_dir=graph_run_dir,
    )
    case_run_dir = find_case_run_dir(selected_run, case_id)
    metrics = read_json(case_run_dir / "metrics.json")
    nodes_path = case_run_dir / "nodes.csv"
    edge_path = edge_file.expanduser().resolve() if edge_file else choose_edge_file(case_run_dir, metrics)
    module_path = module_file.expanduser().resolve() if module_file else choose_module_file(case_run_dir)

    bundle_dir = output.expanduser().resolve() / f"{case_id}__{selected_run.name}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    seg_path = find_segmentation(nifti_root, case_id)
    modality_refs = find_modalities(nifti_root, case_id)
    seg_geometry = read_nifti_geometry(seg_path) if seg_path else {}
    modality_geometry = [
        {**ref, "geometry": read_nifti_geometry(ref["absolute_path"])}
        for ref in modality_refs
    ]

    raw_nodes = pd.read_csv(nodes_path)
    raw_edges = pd.read_csv(edge_path)
    modules = pd.read_csv(module_path) if module_path and module_path.exists() else None
    normalized_edges = normalize_edges(
        raw_edges,
        patient_id=patient_id,
        timepoint_id=timepoint_id,
        metrics=metrics,
        edge_path=edge_path,
        similarity_kernel=similarity_kernel,
        similarity_sigma=similarity_sigma,
    )
    normalized_nodes = normalize_nodes(
        raw_nodes,
        modules=modules,
        edges=normalized_edges,
        patient_id=patient_id,
        timepoint_id=timepoint_id,
        affine=seg_geometry.get("affine") if seg_geometry.get("available") else None,
    )

    write_parquet(normalized_nodes, bundle_dir / "nodes.parquet")
    write_parquet(normalized_edges, bundle_dir / "edges.parquet")
    patient_metadata = pd.DataFrame(
        [
            {
                "patient_id": patient_id,
                "timepoint_id": timepoint_id,
                "source_case_id": case_id,
                "source_subject_id": patient_id,
                "graph_run_id": selected_run.name,
                "n_nodes": int(len(normalized_nodes)),
                "n_edges": int(len(normalized_edges)),
            }
        ]
    )
    write_parquet(patient_metadata, bundle_dir / "patient_metadata.parquet")

    manifest = make_manifest(
        source_root=source_root,
        bundle_dir=bundle_dir,
        patient_id=patient_id,
        timepoint_id=timepoint_id,
        case_id=case_id,
        identity_mode=identity_mode,
        selected_run=selected_run,
        nodes_path=nodes_path,
        edge_path=edge_path,
        module_path=module_path,
        seg_path=seg_path,
        modality_refs=modality_geometry,
        seg_geometry=seg_geometry,
        metrics=metrics,
        similarity_kernel=similarity_kernel,
        similarity_sigma=similarity_sigma,
        raw_node_columns=list(raw_nodes.columns),
        raw_edge_columns=list(raw_edges.columns),
    )
    write_json(bundle_dir / "manifest.json", manifest)
    provenance = make_provenance(
        source_root=source_root,
        selected_run=selected_run,
        nodes_path=nodes_path,
        edge_path=edge_path,
        module_path=module_path,
    )
    write_json(bundle_dir / "provenance.json", provenance)
    if validate:
        validate_bundle(bundle_dir, output_path=bundle_dir / "validation.json")
    return manifest


def find_upenn_root(source: Path) -> Path:
    if (source / "NIfTI-files").exists() and (source / "DiCOM-Files").exists():
        return source
    matches = sorted(path for path in source.rglob("UPENN-GBM") if (path / "NIfTI-files").exists())
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find UPENN-GBM root under {source}")


def choose_case_id(nifti_root: Path) -> str:
    segs = sorted((nifti_root / "images_segm").glob("UPENN-GBM-*_segm.nii.gz"))
    if not segs:
        raise FileNotFoundError(f"No segmentations found under {nifti_root / 'images_segm'}")
    return segs[0].name.removesuffix("_segm.nii.gz")


def select_graph_run(
    *,
    case_id: str,
    source_root: Path,
    explicit_graph_root: Path | None,
    explicit_graph_run_dir: Path | None,
) -> Path:
    if explicit_graph_run_dir is not None:
        return explicit_graph_run_dir.expanduser().resolve()
    roots = []
    if explicit_graph_root is not None:
        roots.append(explicit_graph_root.expanduser().resolve())
    roots.extend(
        [
            source_root / "outputs",
            source_root / "projects" / "betm" / "mchukhma" / "upenn_knn_demo" / "outputs",
            source_root.parent / "upenn_knn_demo" / "outputs",
        ]
    )
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        candidates.extend(
            path
            for path in root.glob(f"{case_id}_n*_s*_k*_cuda")
            if path.is_dir()
        )
    ok = []
    for run in sorted(set(candidates), key=lambda path: path.as_posix()):
        case_dir = find_case_run_dir(run, case_id, required=False)
        if case_dir and (case_dir / "nodes.csv").exists() and (case_dir / "metrics.json").exists():
            ok.append(run)
    if not ok:
        raise FileNotFoundError(f"No graph run found for {case_id}")
    preferred = [
        run
        for run in ok
        if "_s0_" in run.name and "_k20_" in run.name
    ]
    return sorted(preferred or ok, key=lambda path: path.as_posix())[0]


def find_case_run_dir(run_dir: Path, case_id: str, *, required: bool = True) -> Path | None:
    if (run_dir / "nodes.csv").exists():
        return run_dir
    nested = run_dir / case_id
    if nested.exists():
        return nested
    dirs = sorted(path for path in run_dir.iterdir() if path.is_dir()) if run_dir.exists() else []
    if len(dirs) == 1:
        return dirs[0]
    if required:
        raise FileNotFoundError(f"Could not locate case directory for {case_id} under {run_dir}")
    return None


def choose_edge_file(case_run_dir: Path, metrics: dict[str, Any]) -> Path:
    k = metrics.get("k_requested") or metrics.get("k_effective")
    if k is not None:
        exact = case_run_dir / f"edges_k{int(k)}.csv"
        if exact.exists():
            return exact
    matches = sorted(case_run_dir.glob("edges_k*.csv"))
    if not matches:
        raise FileNotFoundError(f"No edges_k*.csv found under {case_run_dir}")
    return matches[0]


def choose_module_file(case_run_dir: Path) -> Path | None:
    preferred = sorted(case_run_dir.glob("modules_kmeans_c16_s0.csv"))
    matches = preferred or sorted(case_run_dir.glob("modules_kmeans_c*_s*.csv"))
    return matches[0] if matches else None


def find_segmentation(nifti_root: Path, case_id: str) -> Path | None:
    path = nifti_root / "images_segm" / f"{case_id}_segm.nii.gz"
    return path if path.exists() else None


def find_modalities(nifti_root: Path, case_id: str) -> list[dict[str, Any]]:
    refs = []
    for modality, folder in sorted(MODALITY_FOLDERS.items()):
        path = nifti_root / folder / case_id / f"{case_id}_{modality}.nii.gz"
        if path.exists():
            checksum, checksum_status = sha256_file(path)
            refs.append(
                {
                    "modality": modality,
                    "absolute_path": path,
                    "path": path.as_posix(),
                    "sha256": checksum,
                    "checksum_status": checksum_status,
                }
            )
    return refs


def normalize_nodes(
    nodes: pd.DataFrame,
    *,
    modules: pd.DataFrame | None,
    edges: pd.DataFrame,
    patient_id: str,
    timepoint_id: str | None,
    affine: list[list[float]] | None,
) -> pd.DataFrame:
    raw = nodes.copy()
    node_id = raw["node_id"] if "node_id" in raw.columns else pd.Series(range(len(raw)))
    out = pd.DataFrame(
        {
            "patient_id": patient_id,
            "timepoint_id": timepoint_id,
            "node_id": node_id.astype("int64"),
            "voxel_i": pick_numeric(raw, ("i", "x")),
            "voxel_j": pick_numeric(raw, ("j", "y")),
            "voxel_k": pick_numeric(raw, ("k", "z")),
            "region_id": pd.Series([pd.NA] * len(raw), dtype="object"),
            "seg_label": pick_numeric(raw, ("seg_label", "seg_value")),
        }
    )
    voxels = out[["voxel_i", "voxel_j", "voxel_k"]]
    if affine is not None and not voxels.isna().any().any():
        world = voxel_to_world(np.asarray(affine), voxels.to_numpy(dtype=float))
        out["world_x_mm"] = world[:, 0]
        out["world_y_mm"] = world[:, 1]
        out["world_z_mm"] = world[:, 2]
    else:
        out["world_x_mm"] = np.nan
        out["world_y_mm"] = np.nan
        out["world_z_mm"] = np.nan
    out["module"] = module_series(raw, modules)
    stats = edges.groupby("source_node_id", dropna=False).agg(
        degree=("target_node_id", "count"),
        distance_sum=("distance", "sum"),
        similarity_strength=("similarity_weight", "sum"),
    )
    out = out.merge(stats, left_on="node_id", right_index=True, how="left")
    out["degree"] = out["degree"].fillna(0).astype("int64")
    out["distance_sum"] = out["distance_sum"].fillna(0.0)
    if edges["similarity_weight"].notna().any():
        out["similarity_strength"] = out["similarity_strength"].fillna(0.0)
    else:
        out["similarity_strength"] = np.nan
    for column in raw.columns:
        out[f"source__{column}"] = raw[column]
    return out[normalized_node_columns(out)]


def pick_numeric(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for column in candidates:
        if column in df.columns:
            return pd.to_numeric(df[column], errors="coerce")
    return pd.Series([np.nan] * len(df))


def module_series(nodes: pd.DataFrame, modules: pd.DataFrame | None) -> pd.Series:
    if modules is None:
        return pd.Series([pd.NA] * len(nodes), dtype="object")
    module_cols = [
        column
        for column in modules.columns
        if column != "node_id" and ("module" in column.lower() or "cluster" in column.lower())
    ]
    if not module_cols:
        module_cols = [column for column in modules.columns if column != "node_id"]
    if not module_cols:
        return pd.Series([pd.NA] * len(nodes), dtype="object")
    column = module_cols[0]
    if "node_id" in nodes.columns and "node_id" in modules.columns:
        merged = nodes[["node_id"]].merge(modules[["node_id", column]], on="node_id", how="left")
        return merged[column]
    if len(nodes) == len(modules):
        return modules[column]
    return pd.Series([pd.NA] * len(nodes), dtype="object")


def normalized_node_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "patient_id",
        "timepoint_id",
        "node_id",
        "voxel_i",
        "voxel_j",
        "voxel_k",
        "world_x_mm",
        "world_y_mm",
        "world_z_mm",
        "region_id",
        "seg_label",
        "module",
        "degree",
        "distance_sum",
        "similarity_strength",
    ]
    return preferred + [column for column in df.columns if column not in preferred]


def normalize_edges(
    edges: pd.DataFrame,
    *,
    patient_id: str,
    timepoint_id: str | None,
    metrics: dict[str, Any],
    edge_path: Path,
    similarity_kernel: str,
    similarity_sigma: float | None,
) -> pd.DataFrame:
    source_col = first_existing(edges, ("source", "src", "source_node_id", "source_node"))
    target_col = first_existing(edges, ("target", "dst", "target_node_id", "target_node"))
    distance_col = first_existing(edges, ("distance",))
    weight_col = first_existing(edges, ("weight", "similarity_weight"))
    if source_col is None or target_col is None:
        raise ValueError(f"{edge_path} lacks source/target columns")
    distance = (
        pd.to_numeric(edges[distance_col], errors="coerce")
        if distance_col
        else pd.Series([np.nan] * len(edges))
    )
    similarity = derive_similarity(distance, similarity_kernel, similarity_sigma)
    if similarity_kernel == "none" and weight_col:
        similarity = pd.to_numeric(edges[weight_col], errors="coerce")
    k = metrics.get("k_effective") or metrics.get("k_requested") or infer_k_from_name(edge_path)
    out = pd.DataFrame(
        {
            "patient_id": patient_id,
            "timepoint_id": timepoint_id,
            "source_node_id": pd.to_numeric(edges[source_col], errors="coerce").astype("Int64"),
            "target_node_id": pd.to_numeric(edges[target_col], errors="coerce").astype("Int64"),
            "distance": distance,
            "similarity_weight": similarity,
            "directed": True,
            "knn_k": int(k) if k is not None else pd.NA,
            "distance_metric": "euclidean_in_z_scored_modality_feature_space",
            "kernel_name": similarity_kernel,
            "kernel_parameters": json.dumps(
                {"sigma": similarity_sigma} if similarity_sigma is not None else {},
                sort_keys=True,
            ),
        }
    )
    for column in edges.columns:
        out[f"source__{column}"] = edges[column]
    return out


def first_existing(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    return next((column for column in candidates if column in df.columns), None)


def infer_k_from_name(path: Path) -> int | None:
    match = re.search(r"k(\d+)", path.name)
    return int(match.group(1)) if match else None


def derive_similarity(distance: pd.Series, kernel: str, sigma: float | None) -> pd.Series:
    if kernel == "none":
        return pd.Series([np.nan] * len(distance))
    if kernel == "inverse_distance":
        return 1.0 / (1.0 + distance)
    if kernel == "rbf":
        scale = float(sigma) if sigma is not None else float(distance[distance > 0].median())
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        return np.exp(-(distance.astype(float) ** 2) / (2.0 * scale * scale))
    raise ValueError(f"Unsupported similarity kernel: {kernel}")


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def make_manifest(
    *,
    source_root: Path,
    bundle_dir: Path,
    patient_id: str,
    timepoint_id: str | None,
    case_id: str,
    identity_mode: str,
    selected_run: Path,
    nodes_path: Path,
    edge_path: Path,
    module_path: Path | None,
    seg_path: Path | None,
    modality_refs: list[dict[str, Any]],
    seg_geometry: dict[str, Any],
    metrics: dict[str, Any],
    similarity_kernel: str,
    similarity_sigma: float | None,
    raw_node_columns: list[str],
    raw_edge_columns: list[str],
) -> dict[str, Any]:
    source_refs = []
    for role, path in [
        ("source_nodes", nodes_path),
        ("source_edges", edge_path),
        ("source_modules", module_path),
        ("expert_segmentation", seg_path),
        ("metrics", selected_run / case_id / "metrics.json"),
    ]:
        if path and path.exists():
            checksum, status = sha256_file(path)
            source_refs.append(
                {
                    "role": role,
                    "path": path.as_posix(),
                    "relative_to_source_root": relative_path(source_root, path),
                    "sha256": checksum,
                    "checksum_status": status,
                }
            )
    for ref in modality_refs:
        source_refs.append(
            {
                "role": f"mri_modality_{ref['modality']}",
                "path": ref["path"],
                "relative_to_source_root": relative_path(source_root, Path(ref["path"])),
                "sha256": ref["sha256"],
                "checksum_status": ref["checksum_status"],
            }
        )
    modality_payload = [
        {
            "modality": ref["modality"],
            "path": ref["path"],
            "sha256": ref["sha256"],
            "geometry": ref["geometry"],
        }
        for ref in modality_refs
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": f"{case_id}__{selected_run.name}",
        "dataset": {
            "name": DATASET_NAME,
            "version": "local_available_files",
        },
        "patient_id": patient_id,
        "source_identifiers": {
            "source_subject_id": case_id,
            "source_case_id": case_id,
            "candidate_base_patient_id": normalize_case_id(case_id)[0],
            "candidate_timepoint_id": normalize_case_id(case_id)[1],
            "identity_mode": identity_mode,
        },
        "timepoints": [
            {
                "timepoint_id": timepoint_id,
                "source_case_id": case_id,
                "graph_run_id": selected_run.name,
            }
        ],
        "source_file_references": source_refs,
        "mri_modalities": modality_payload,
        "expert_masks": [
            {
                "role": "expert_segmentation",
                "path": seg_path.as_posix() if seg_path else None,
                "geometry": seg_geometry,
            }
        ],
        "spatial_geometry": {
            "reference": "expert_segmentation",
            "geometry": seg_geometry,
            "modality_geometry_consistency": geometry_consistency(seg_geometry, modality_payload),
        },
        "node_table": {
            "path": "nodes.parquet",
            "format": "parquet",
            "normalized_columns": normalized_node_columns(pd.DataFrame()),
            "raw_source_columns": raw_node_columns,
            "raw_source_column_prefix": "source__",
        },
        "edge_table": {
            "path": "edges.parquet",
            "format": "parquet",
            "raw_source_columns": raw_edge_columns,
            "raw_source_column_prefix": "source__",
        },
        "target_label": {
            "field": "seg_label",
            "source": "expert_segmentation_sampled_at_node_voxel",
            "definition": "Raw segmentation value at sampled graph node voxel; not converted to clinical target semantics.",
            "confidence": "high_for_source_column_low_for_clinical_semantics",
        },
        "edge_semantics": {
            "distance_field": "distance",
            "distance_source": "source edge CSV distance column",
            "distance_metric": "euclidean_in_z_scored_modality_feature_space",
            "similarity_field": "similarity_weight",
            "similarity_derivation": similarity_description(similarity_kernel, similarity_sigma),
            "directed": True,
            "knn_k": metrics.get("k_effective") or metrics.get("k_requested"),
            "do_not_call_distance_sum_strength": True,
        },
        "preprocessing_provenance": {
            "graph_generation_script": "scripts/process_case_gpu_knn.py",
            "node_selection": "sampled voxels where expert segmentation value was greater than zero",
            "feature_preprocessing": "per-case z-score of available modality intensities",
            "module_generation": "KMeans over node features when module file is present",
            "task_scope": "ROI-conditioned tumor-subregion classification within expert-defined tumor mask; not end-to-end tumor segmentation.",
        },
        "provenance": {
            "created_at": utc_now(),
            "source_root": source_root.as_posix(),
            "graph_run_dir": selected_run.as_posix(),
            "metrics": metrics,
        },
        "known_limitations": [
            "Graph nodes are sampled from expert segmentation positive voxels, so graph inclusion depends on the reference mask.",
            "KMeans module assignments are feature partitions for visualization, not graph communities or anatomical regions.",
            "Dense Dice/HD95 evaluation is not valid unless predictions can be mapped to aligned dense masks.",
        ],
        "unresolved_semantics": unresolved_semantics(),
    }


def geometry_consistency(seg_geometry: dict[str, Any], modalities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    seg_shape = seg_geometry.get("shape")
    seg_spacing = seg_geometry.get("spacing")
    for modality in modalities:
        geometry = modality.get("geometry", {})
        results.append(
            {
                "modality": modality["modality"],
                "shape_matches_reference": geometry.get("shape") == seg_shape,
                "spacing_matches_reference": geometry.get("spacing") == seg_spacing,
                "evidence": {
                    "reference_shape": seg_shape,
                    "modality_shape": geometry.get("shape"),
                    "reference_spacing": seg_spacing,
                    "modality_spacing": geometry.get("spacing"),
                },
            }
        )
    return results


def similarity_description(kernel: str, sigma: float | None) -> dict[str, Any]:
    if kernel == "none":
        return {"kernel_name": "none", "formula": None, "parameters": {}}
    if kernel == "inverse_distance":
        return {"kernel_name": kernel, "formula": "1 / (1 + distance)", "parameters": {}}
    if kernel == "rbf":
        return {
            "kernel_name": kernel,
            "formula": "exp(-(distance ** 2) / (2 * sigma ** 2))",
            "parameters": {"sigma": sigma},
        }
    return {"kernel_name": kernel, "formula": "unrecognized", "parameters": {}}


def unresolved_semantics() -> list[dict[str, str]]:
    return [
        {
            "field": "data_availability_per_subject_csv",
            "question": "The task references this CSV, but it was not found under the inspected UPENN-GBM source root.",
        },
        {
            "field": "image_acquisition_parameters_csv",
            "question": "The task references this CSV, but only DICOM metadata.csv was found locally.",
        },
        {
            "field": "registration_provenance",
            "question": "The exact DICOM-to-registered-NIfTI transform/provenance was not recovered from local files.",
        },
        {
            "field": "seg_label_clinical_semantics",
            "question": "Segmentation numeric labels are preserved raw; authoritative clinical label mapping was not recovered.",
        },
    ]


def make_provenance(
    *,
    source_root: Path,
    selected_run: Path,
    nodes_path: Path,
    edge_path: Path,
    module_path: Path | None,
) -> dict[str, Any]:
    return {
        "created_at": utc_now(),
        "source_root": source_root.as_posix(),
        "transformations": [
            {
                "name": "normalize_nodes",
                "input": nodes_path.as_posix(),
                "output": "nodes.parquet",
                "description": "Copied source node columns with source__ prefix and added patient/timepoint, voxel/world, label, module, degree, and distance aggregate fields when supported.",
            },
            {
                "name": "normalize_edges",
                "input": edge_path.as_posix(),
                "output": "edges.parquet",
                "description": "Copied source edge columns with source__ prefix and normalized distance/similarity fields without conflating distance with strength.",
            },
            {
                "name": "join_modules",
                "input": module_path.as_posix() if module_path else None,
                "description": "Joined KMeans labels by node_id when available; semantics remain visualization partition.",
            },
        ],
        "source_graph_run": selected_run.as_posix(),
    }
