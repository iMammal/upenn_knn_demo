from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import write_json
from .inventory import inventory_source


def audit_source(
    source: Path,
    output: Path,
    *,
    max_inventory_files: int | None = None,
) -> dict[str, Any]:
    source_root = source.expanduser().resolve()
    output_dir = output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = inventory_source(
        source_root,
        output_dir / "inventory.json",
        max_files=max_inventory_files,
    )
    layout = discovered_layout(source_root)
    unresolved = unresolved_questions(layout)
    leakage = leakage_risks()
    spatial = spatial_audit(layout)
    payload = {
        "source_root": source_root.as_posix(),
        "layout": layout,
        "inventory_file": (output_dir / "inventory.json").as_posix(),
        "inventory_file_count": inventory["file_count"],
        "spatial_reconstructability": spatial,
        "leakage_risks": leakage,
        "unresolved_questions": unresolved,
    }
    write_json(output_dir / "audit.json", payload)
    write_json(output_dir / "unresolved_questions.json", unresolved)
    (output_dir / "UPENN_GBM_audit_report.md").write_text(
        render_markdown_report(payload),
        encoding="utf-8",
    )
    return payload


def discovered_layout(root: Path) -> dict[str, Any]:
    upenn_root = root if (root / "NIfTI-files").exists() else first_existing(root, "UPENN-GBM")
    nifti = upenn_root / "NIfTI-files" if upenn_root else None
    dicom = upenn_root / "DiCOM-Files" if upenn_root else None
    graph_roots = unique_paths([
        root / "outputs",
        root / "projects" / "betm" / "mchukhma" / "upenn_knn_demo" / "outputs",
        root.parent / "upenn_knn_demo" / "outputs",
    ])
    return {
        "upenn_root": upenn_root.as_posix() if upenn_root else None,
        "nifti_root": nifti.as_posix() if nifti and nifti.exists() else None,
        "dicom_root": dicom.as_posix() if dicom and dicom.exists() else None,
        "nifti_folders": sorted(path.name for path in nifti.iterdir() if path.is_dir()) if nifti and nifti.exists() else [],
        "segmentation_count": count_files(nifti / "images_segm", "*_segm.nii.gz") if nifti else 0,
        "dicom_metadata_csv": first_file(dicom, "metadata.csv").as_posix() if dicom and first_file(dicom, "metadata.csv") else None,
        "graph_roots": [path.as_posix() for path in graph_roots if path.exists()],
        "graph_run_count": sum(count_files(path, "UPENN-GBM-*_cuda", dirs=True) for path in graph_roots if path.exists()),
        "deepcytocave_lookup_tables": [path.as_posix() for path in sorted(root.glob("deepcytocave_exports/**/LookupTable_upenn_gbm.csv"))],
        "data_availability_csv_candidates": [path.as_posix() for path in find_named(root, ["availability", "subject"], ".csv")],
        "acquisition_parameter_csv_candidates": [path.as_posix() for path in find_named(root, ["acquisition", "parameter"], ".csv")],
    }


def first_existing(root: Path, name: str) -> Path | None:
    matches = sorted(path for path in root.rglob(name) if path.is_dir())
    return matches[0] if matches else None


def unique_paths(paths: list[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = path.resolve().as_posix()
        if key not in seen:
            output.append(path)
            seen.add(key)
    return output


def count_files(root: Path, pattern: str, *, dirs: bool = False) -> int:
    if not root.exists():
        return 0
    matches = root.glob(pattern)
    return sum(1 for path in matches if path.is_dir() if dirs) if dirs else sum(1 for path in matches if path.is_file())


def first_file(root: Path, name: str) -> Path | None:
    if not root.exists():
        return None
    matches = sorted(root.rglob(name))
    return matches[0] if matches else None


def find_named(root: Path, tokens: list[str], suffix: str) -> list[Path]:
    output = []
    for path in sorted(root.rglob(f"*{suffix}")):
        lower = path.name.lower()
        if all(token in lower for token in tokens):
            output.append(path)
    return output


def unresolved_questions(layout: dict[str, Any]) -> list[dict[str, str]]:
    questions = []
    if not layout["data_availability_csv_candidates"]:
        questions.append(
            {
                "id": "data_availability_per_subject_csv_missing",
                "question": "Where is the authoritative data-availability-per-subject CSV?",
                "impact": "Patient metadata completeness and missing-modality semantics remain unresolved.",
            }
        )
    if not layout["acquisition_parameter_csv_candidates"]:
        questions.append(
            {
                "id": "image_acquisition_parameters_csv_missing",
                "question": "Where is the authoritative image-acquisition-parameters CSV?",
                "impact": "Acquisition parameters must be derived from DICOM metadata or left unresolved.",
            }
        )
    questions.extend(
        [
            {
                "id": "seg_label_mapping",
                "question": "What are the authoritative clinical meanings of segmentation numeric values?",
                "impact": "The bundle preserves raw seg_label values but does not name targets clinically.",
            },
            {
                "id": "registration_transform_provenance",
                "question": "What exact transforms produced the registered NIfTI files from DICOM?",
                "impact": "Affine consistency can be checked, but transform provenance is not recovered.",
            },
            {
                "id": "module_fold_scope",
                "question": "Will KMeans modules be fitted within each training fold if used as model features?",
                "impact": "Modules fitted across validation patients would create target or distribution leakage.",
            },
        ]
    )
    return questions


def leakage_risks() -> list[dict[str, str]]:
    return [
        {
            "risk": "graph_node_inclusion_depends_on_expert_mask",
            "evidence": "Existing process_case_gpu_knn.py samples voxels where seg > 0.",
            "mitigation": "Keep patient-grouped CV and avoid treating graph existence or node sampling as available at inference unless segmentation is also available.",
        },
        {
            "risk": "seg_label_proxy_features",
            "evidence": "Node tables preserve seg_label and sampled-mask-only features.",
            "mitigation": "Exclude seg_label and deterministic proxies from predictors; validation reports suspicious exact proxies.",
        },
        {
            "risk": "module_fitting_scope",
            "evidence": "KMeans module files are derived artifacts; fold scope is not encoded in source outputs.",
            "mitigation": "Refit or validate module generation inside training folds before using modules as features.",
        },
        {
            "risk": "distance_as_strength_in_legacy_export",
            "evidence": "DeepCytoCave exporter can read source distance as a weight-like field and sums it into a column named strength.",
            "mitigation": "The Patient Bundle uses distance_sum and similarity_strength separately.",
        },
    ]


def spatial_audit(layout: dict[str, Any]) -> dict[str, str]:
    if layout.get("segmentation_count", 0) > 0:
        return {
            "status": "approximate reconstruction supported",
            "evidence": "NIfTI segmentation files and graph node voxel coordinates are available, but current graph nodes are sampled from mask-positive voxels and may not cover the full mask.",
            "dice_hd95": "Do not compute meaningful dense Dice/HD95 until predictions map to an aligned dense mask; HD95 must be in physical millimeters.",
        }
    return {
        "status": "reconstruction not supported by current files",
        "evidence": "No expert segmentation NIfTI was found in the discovered layout.",
        "dice_hd95": "Not supported.",
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    layout = payload["layout"]
    lines = [
        "# UPENN-GBM Patient Bundle Audit",
        "",
        "## Discovered Layout",
        f"- Source root: `{payload['source_root']}`",
        f"- UPENN root: `{layout.get('upenn_root')}`",
        f"- NIfTI root: `{layout.get('nifti_root')}`",
        f"- DICOM root: `{layout.get('dicom_root')}`",
        f"- Segmentations found: `{layout.get('segmentation_count')}`",
        f"- Graph run roots: `{', '.join(layout.get('graph_roots', []))}`",
        f"- Graph run count: `{layout.get('graph_run_count')}`",
        "",
        "## Spatial Reconstructability",
        f"- Status: `{payload['spatial_reconstructability']['status']}`",
        f"- Evidence: {payload['spatial_reconstructability']['evidence']}",
        f"- Dice/HD95: {payload['spatial_reconstructability']['dice_hd95']}",
        "",
        "## Leakage Risks",
    ]
    lines.extend(f"- `{risk['risk']}`: {risk['evidence']}" for risk in payload["leakage_risks"])
    lines.extend(["", "## Unresolved Questions"])
    lines.extend(f"- `{item['id']}`: {item['question']} Impact: {item['impact']}" for item in payload["unresolved_questions"])
    return "\n".join(lines) + "\n"
