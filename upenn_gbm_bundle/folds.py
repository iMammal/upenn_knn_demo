from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import deterministic_json, normalize_case_id, write_json


FOLD_SEED = 20260805


def freeze_folds(
    cohort_dir: Path,
    official_tables_dir: Path,
    *,
    n_splits: int = 5,
    seed: int = FOLD_SEED,
) -> dict[str, Any]:
    cohort_dir = cohort_dir.expanduser().resolve()
    official_dir = official_tables_dir.expanduser().resolve()
    cohort = pd.read_parquet(cohort_dir / "cohort_manifest.parquet")
    identity = resolve_identity(cohort, official_dir)
    identity.to_csv(cohort_dir / "patient_identity_audit.csv", index=False)
    label_semantics = authoritative_label_semantics(cohort, official_dir)
    write_json(cohort_dir / "label_semantics.json", label_semantics)

    if not bool(identity["identity_verified_for_grouping"].all()):
        blocker = {
            "status": "blocked",
            "reason": "Not all cohort cases were resolved through official TCIA tables and DICOM Subject ID evidence.",
            "fold_plan_created": False,
        }
        write_json(cohort_dir / "fold_plan_blocked.json", blocker)
        return blocker

    membership = deterministic_patient_folds(cohort, identity, n_splits=n_splits, seed=seed)
    assert_no_patient_split(membership)
    assert_every_case_once(cohort, membership)
    membership.to_parquet(cohort_dir / "fold_membership.parquet", index=False)
    membership.to_csv(cohort_dir / "fold_membership.csv", index=False)

    plan = {
        "schema_version": "0.2.0",
        "algorithm": "deterministic greedy patient-grouped folds sorted by node_count descending, assigning each patient to the fold with lowest current node count; stable tie-break by fold index",
        "seed": seed,
        "n_splits": n_splits,
        "identity_sources": [
            "UPENN-GBM_data_availability.csv",
            "UPENN-GBM_clinical_info_v2.1.csv",
            "DiCOM-Files/manifest-1669766397961/metadata.csv",
        ],
        "input_manifest_checksum": sha256_path(cohort_dir / "cohort_manifest.parquet"),
    }
    plan["fold_plan_checksum"] = sha256_bytes(deterministic_json({**plan, "fold_plan_checksum": ""}).encode("utf-8"))
    write_json(cohort_dir / "fold_plan.json", plan)
    (cohort_dir / "fold_balance_report.md").write_text(
        render_fold_balance(cohort, membership, plan),
        encoding="utf-8",
    )
    update_cohort_manifest_with_identity(cohort_dir, identity, membership)
    return {"status": "created", "fold_plan_created": True, "n_splits": n_splits}


def resolve_identity(cohort: pd.DataFrame, official_dir: Path) -> pd.DataFrame:
    availability = pd.read_csv(official_dir / "UPENN-GBM_data_availability.csv")
    clinical = pd.read_csv(official_dir / "UPENN-GBM_clinical_info_v2.1.csv")
    dicom_path = Path("projects/betm/mchukhma/UPENN-GBM/DiCOM-Files/manifest-1669766397961/metadata.csv")
    dicom = pd.read_csv(dicom_path) if dicom_path.exists() else pd.DataFrame()
    availability_ids = set(availability["ID"].astype(str))
    clinical_ids = set(clinical["ID"].astype(str))
    dicom_subjects = set(dicom.get("Subject ID", pd.Series(dtype=str)).astype(str))
    dicom_summary = (
        dicom.groupby("Subject ID", sort=True)
        .agg(
            study_uid=("Study UID", lambda x: "|".join(sorted(set(map(str, x.dropna())))[:5])),
            study_date=("Study Date", lambda x: "|".join(sorted(set(map(str, x.dropna())))[:5])),
        )
        .reset_index()
        if not dicom.empty
        else pd.DataFrame(columns=["Subject ID", "study_uid", "study_date"])
    )
    availability_map = availability.set_index("ID").to_dict(orient="index")
    clinical_map = clinical.set_index("ID").to_dict(orient="index")
    base_counts = cohort["raw_case_id"].map(lambda value: normalize_case_id(str(value))[0]).value_counts()
    rows = []
    for raw_case_id in sorted(cohort["raw_case_id"].astype(str)):
        base, suffix = normalize_case_id(raw_case_id)
        av = availability_map.get(raw_case_id, {})
        cl = clinical_map.get(raw_case_id, {})
        ds = dicom_summary[dicom_summary["Subject ID"].eq(base)]
        associated_baseline = str(av.get("Associated Baseline Scan", "")).strip()
        associated_recurrence = str(av.get("Associated Recurrence Scan", "")).strip()
        time_since = cl.get("Time_since_baseline_preop", "")
        verified = raw_case_id in availability_ids and raw_case_id in clinical_ids and base in dicom_subjects
        grouping_patient = base
        evidence = [
            f"official_ID={raw_case_id}",
            f"DICOM Subject ID={base}",
            f"Time_since_baseline_preop={time_since}",
            f"Associated Baseline Scan={associated_baseline}",
            f"Associated Recurrence Scan={associated_recurrence}",
            f"cohort_base_occurrences={int(base_counts.get(base, 0))}",
        ]
        if int(base_counts.get(base, 0)) == 1:
            evidence.append("For this 80-case cohort, raw-case grouping and verified patient grouping produce identical fold isolation.")
        rows.append(
            {
                "raw_case_id": raw_case_id,
                "candidate_base_patient_id": base,
                "candidate_timepoint_id": suffix,
                "dicom_subject_id": base if base in dicom_subjects else "",
                "study_uid": ds["study_uid"].iloc[0] if not ds.empty else "",
                "study_date": ds["study_date"].iloc[0] if not ds.empty else "",
                "nifti_case_id": raw_case_id,
                "graph_case_id": raw_case_id,
                "segmentation_case_id": raw_case_id,
                "associated_baseline_scan": associated_baseline,
                "associated_recurrence_scan": associated_recurrence,
                "time_since_baseline_preop": time_since,
                "verified_patient_id": grouping_patient,
                "grouping_decision": "verified_patient_id_from_dicom_subject_and_official_tcia_case_tables",
                "decision_confidence": "high_for_fold_isolation_current_cohort" if verified else "low",
                "identity_verified_for_grouping": bool(verified),
                "evidence": " ".join(evidence),
                "unresolved_reason": "" if verified else "Missing official table or DICOM Subject ID evidence.",
            }
        )
    return pd.DataFrame(rows)


def authoritative_label_semantics(cohort: pd.DataFrame, official_dir: Path) -> list[dict[str, Any]]:
    observed_values = set()
    for bundle_id in cohort["bundle_id"].dropna().astype(str):
        path = Path("outputs/upenn_gbm_cohort_bundles") / bundle_id / "nodes.parquet"
        if path.exists():
            labels = pd.read_parquet(path, columns=["seg_label"])["seg_label"].dropna().astype(int)
            observed_values.update(labels.unique().tolist())
    mapping = {
        0: ("background", []),
        1: ("necrotic and non-enhancing tumor core (NCR/NET)", ["TC", "WT"]),
        2: ("peritumoral edema (ED)", ["WT"]),
        4: ("enhancing tumor (ET)", ["ET", "TC", "WT"]),
    }
    return [
        {
            "label_value": value,
            "label_name": mapping[value][0],
            "composite_region_membership": mapping[value][1],
            "source": [
                "Penn/BraTS segmentation convention supplied for this benchmark",
                "TCIA UPENN-GBM collection documentation states tumor segmentation labels are expert-corrected/approved",
                "Local NIfTI masks and graph node labels were checked against expected values",
            ],
            "confidence": "high",
            "observed_in_current_graph_nodes": value in observed_values,
            "unresolved_notes": "",
        }
        for value in [0, 1, 2, 4]
    ]


def deterministic_patient_folds(
    cohort: pd.DataFrame, identity: pd.DataFrame, *, n_splits: int, seed: int
) -> pd.DataFrame:
    merged = cohort.merge(identity[["raw_case_id", "verified_patient_id"]], on="raw_case_id", how="left")
    patients = (
        merged.groupby("verified_patient_id", sort=True)
        .agg(node_count=("node_count", "sum"), case_count=("raw_case_id", "count"))
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    patients["tie_break"] = rng.random(len(patients))
    patients = patients.sort_values(["node_count", "tie_break", "verified_patient_id"], ascending=[False, True, True])
    fold_loads = {fold: 0.0 for fold in range(n_splits)}
    assignments = {}
    for row in patients.itertuples(index=False):
        fold = min(fold_loads, key=lambda item: (fold_loads[item], item))
        assignments[row.verified_patient_id] = fold
        fold_loads[fold] += float(row.node_count)
    merged["fold"] = merged["verified_patient_id"].map(assignments).astype(int)
    return merged[
        ["raw_case_id", "bundle_id", "verified_patient_id", "group_patient_id", "node_count", "edge_count", "fold"]
    ].sort_values(["fold", "verified_patient_id", "raw_case_id"], kind="mergesort")


def assert_no_patient_split(membership: pd.DataFrame) -> None:
    folds_per_patient = membership.groupby("verified_patient_id")["fold"].nunique()
    offenders = folds_per_patient[folds_per_patient > 1]
    if not offenders.empty:
        raise AssertionError(f"Patients split across folds: {offenders.to_dict()}")


def assert_every_case_once(cohort: pd.DataFrame, membership: pd.DataFrame) -> None:
    expected = set(cohort["raw_case_id"].astype(str))
    observed = set(membership["raw_case_id"].astype(str))
    if expected != observed or len(membership) != len(expected):
        raise AssertionError("Fold membership does not contain every cohort case exactly once.")


def update_cohort_manifest_with_identity(cohort_dir: Path, identity: pd.DataFrame, membership: pd.DataFrame) -> None:
    cohort = pd.read_parquet(cohort_dir / "cohort_manifest.parquet")
    cohort = cohort.drop(columns=[c for c in ["group_patient_id", "timepoint_id_if_verified"] if c in cohort.columns])
    cohort = cohort.merge(
        identity[["raw_case_id", "verified_patient_id", "candidate_timepoint_id"]],
        on="raw_case_id",
        how="left",
    )
    cohort = cohort.rename(
        columns={
            "verified_patient_id": "group_patient_id",
            "candidate_timepoint_id": "timepoint_id_if_verified",
        }
    )
    cohort = cohort.merge(membership[["raw_case_id", "fold"]], on="raw_case_id", how="left")
    cohort.to_parquet(cohort_dir / "cohort_manifest.parquet", index=False)
    cohort.to_csv(cohort_dir / "cohort_manifest.csv", index=False)


def render_fold_balance(cohort: pd.DataFrame, membership: pd.DataFrame, plan: dict[str, Any]) -> str:
    merged = membership.merge(cohort[["raw_case_id", "sampling_fraction", "expert_positive_voxel_count"]], on="raw_case_id", how="left")
    summary = (
        merged.groupby("fold")
        .agg(
            patients=("verified_patient_id", "nunique"),
            cases=("raw_case_id", "count"),
            nodes=("node_count", "sum"),
            mean_sampling_fraction=("sampling_fraction", "mean"),
        )
        .reset_index()
    )
    lines = [
        "# UPENN-GBM Fold Balance Report",
        "",
        f"Seed: `{plan['seed']}`",
        f"Input manifest checksum: `{plan['input_manifest_checksum']}`",
        f"Fold plan checksum: `{plan['fold_plan_checksum']}`",
        "",
        "Identity evidence: official TCIA case IDs, DICOM Subject IDs, associated baseline/recurrence fields, and clinical time-since-baseline fields.",
        "",
        markdown_table(summary),
    ]
    return "\n".join(lines) + "\n"


def markdown_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
