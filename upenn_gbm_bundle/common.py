from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "0.1.0"
DATASET_NAME = "UPENN_GBM"
CASE_ID_RE = re.compile(r"^(?P<patient>UPENN-GBM-\d+)(?:_(?P<timepoint>\d+))?$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def deterministic_json(payload: Any) -> str:
    return json.dumps(sort_json_value(payload), indent=2, sort_keys=True) + "\n"


def sort_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sort_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [sort_json_value(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(deterministic_json(payload), encoding="utf-8")
    return path


def relative_path(root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_file(path: Path, *, size_limit: int | None = None) -> tuple[str | None, str]:
    size = path.stat().st_size
    if size_limit is not None and size > size_limit:
        return None, f"skipped_size_gt_{size_limit}"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest(), "computed"


def normalize_case_id(value: str) -> tuple[str, str | None]:
    match = CASE_ID_RE.match(str(value))
    if not match:
        return str(value), None
    return match.group("patient"), match.group("timepoint")


def source_case_id(patient_id: str, timepoint_id: str | None) -> str:
    return f"{patient_id}_{timepoint_id}" if timepoint_id else patient_id


def infer_file_type(path: Path) -> str:
    name = path.name.lower()
    suffix = "".join(path.suffixes).lower()
    if suffix == ".nii.gz" or name.endswith(".nii"):
        return "nifti"
    if suffix in {".csv", ".tsv"}:
        return "table"
    if suffix == ".json":
        return "json"
    if suffix in {".txt", ".md"}:
        return "text"
    if suffix == ".dcm" or "dicom-files" in path.as_posix().lower():
        return "dicom_or_dicom_related"
    if suffix in {".png", ".jpg", ".jpeg"}:
        return "image"
    return suffix.lstrip(".") or "unknown"

