from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import infer_file_type, relative_path, sha256_file, write_json
from .imaging import read_nifti_geometry
from .table_detect import table_profile


DEFAULT_CHECKSUM_LIMIT = 64 * 1024 * 1024
TEXT_SUFFIXES = {".csv", ".tsv", ".txt", ".json", ".md"}


def inventory_source(
    source: Path,
    output: Path | None = None,
    *,
    checksum_size_limit: int = DEFAULT_CHECKSUM_LIMIT,
    max_files: int | None = None,
) -> dict[str, Any]:
    root = source.expanduser().resolve()
    records = []
    for index, path in enumerate(iter_files(root)):
        if max_files is not None and index >= max_files:
            break
        records.append(inventory_file(root, path, checksum_size_limit=checksum_size_limit))
    payload = {
        "source_root": root.as_posix(),
        "file_count": len(records),
        "files": records,
    }
    if output is not None:
        write_json(output, payload)
    return payload


def iter_files(root: Path):
    skip_dirs = {".git", "__pycache__", ".pytest_cache"}
    try:
        entries = sorted(root.iterdir(), key=lambda path: path.name.lower())
    except PermissionError:
        return
    for entry in entries:
        if entry.is_dir():
            if entry.name in skip_dirs or entry.name.startswith(".pytest_tmp"):
                continue
            yield from iter_files(entry)
        elif entry.is_file():
            yield entry


def inventory_file(root: Path, path: Path, *, checksum_size_limit: int) -> dict[str, Any]:
    file_type = infer_file_type(path)
    stat = path.stat()
    checksum, checksum_status = sha256_file(path, size_limit=checksum_size_limit)
    record: dict[str, Any] = {
        "relative_source_path": relative_path(root, path),
        "file_type": file_type,
        "size_bytes": int(stat.st_size),
        "sha256": checksum,
        "checksum_status": checksum_status,
    }
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        try:
            record["table"] = table_profile(path)
        except Exception as exc:
            record["table_error"] = str(exc)
    elif suffix in TEXT_SUFFIXES:
        try:
            from .table_detect import detect_delimiter, detect_text_encoding

            encoding, sample = detect_text_encoding(path)
            delimiter, confidence, method = detect_delimiter(sample)
            record["text"] = {
                "encoding": encoding,
                "detected_delimiter": delimiter,
                "delimiter_confidence": confidence,
                "delimiter_method": method,
            }
        except Exception as exc:
            record["text_error"] = str(exc)
    if file_type == "nifti":
        record["image_geometry"] = read_nifti_geometry(path)
    lower = path.name.lower()
    candidates = []
    if lower.endswith(".nii.gz") or lower.endswith(".nii"):
        if "segm" in lower or "mask" in lower:
            candidates.append("candidate_mask_file")
        else:
            candidates.append("candidate_image_file")
    if "transform" in lower or "affine" in lower:
        candidates.append("candidate_transform_file")
    if candidates:
        record["file_candidates"] = candidates
    return record
