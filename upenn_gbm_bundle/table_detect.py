from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd


DELIMITER_CANDIDATES = [",", ";", "\t", "|"]
ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]


def detect_text_encoding(path: Path, sample_size: int = 65536) -> tuple[str | None, str]:
    raw = path.read_bytes()[:sample_size]
    for encoding in ENCODINGS:
        try:
            return encoding, raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None, raw.decode("latin-1", errors="replace")


def detect_delimiter(sample: str) -> tuple[str | None, float, str]:
    nonempty = "\n".join(line for line in sample.splitlines() if line.strip())
    if not nonempty:
        return None, 0.0, "empty_sample"
    try:
        dialect = csv.Sniffer().sniff(nonempty, delimiters="".join(DELIMITER_CANDIDATES))
        delimiter = dialect.delimiter
    except csv.Error:
        scores = {
            delimiter: nonempty.splitlines()[0].count(delimiter)
            for delimiter in DELIMITER_CANDIDATES
        }
        delimiter = max(scores, key=scores.get)
        if scores[delimiter] == 0:
            return None, 0.0, "no_candidate_delimiter"
    confidence = delimiter_confidence(nonempty, delimiter)
    return delimiter, confidence, "sniffed"


def delimiter_confidence(sample: str, delimiter: str) -> float:
    counts = [line.count(delimiter) for line in sample.splitlines()[:20] if line.strip()]
    if not counts:
        return 0.0
    positive = [count for count in counts if count > 0]
    if not positive:
        return 0.0
    mode_count = max(set(positive), key=positive.count)
    return positive.count(mode_count) / len(counts)


def read_table(path: Path, *, nrows: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    encoding, sample = detect_text_encoding(path)
    delimiter, confidence, method = detect_delimiter(sample)
    if delimiter is None:
        delimiter = "," if path.suffix.lower() == ".csv" else "\t"
        confidence = 0.1
        method = "fallback_by_extension"
    df = pd.read_csv(path, sep=delimiter, encoding=encoding or "latin-1", nrows=nrows)
    evidence = {
        "encoding": encoding,
        "delimiter": delimiter,
        "delimiter_confidence": confidence,
        "delimiter_method": method,
    }
    return df, evidence


def table_profile(path: Path, *, sample_rows_for_types: int | None = None) -> dict[str, Any]:
    df, evidence = read_table(path, nrows=sample_rows_for_types)
    row_count = int(len(df))
    if sample_rows_for_types is not None:
        full_columns = pd.read_csv(
            path,
            sep=evidence["delimiter"],
            encoding=evidence["encoding"] or "latin-1",
            nrows=0,
        )
        columns = list(full_columns.columns)
    else:
        columns = list(df.columns)
    missing = {
        column: {
            "missing_count": int(df[column].isna().sum()),
            "missing_fraction": float(df[column].isna().mean()) if len(df) else 0.0,
        }
        for column in df.columns
    }
    return {
        **evidence,
        "row_count": row_count,
        "column_count": int(len(columns)),
        "columns": columns,
        "storage_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missingness": missing,
        "candidates": candidate_columns(columns),
    }


def candidate_columns(columns: list[str]) -> dict[str, list[dict[str, str | float]]]:
    patterns = {
        "patient_identifiers": ["patient", "subject", "case_id", "case", "subject id"],
        "node_identifiers": ["node_id", "node", "label"],
        "edge_identifiers": ["source", "target", "src", "dst"],
        "coordinate_columns": ["voxel", "world", "x", "y", "z", "i", "j", "k"],
        "label_columns": ["seg", "label", "target", "class"],
        "image_files": ["image", "volume", "modality", "nii", "dicom"],
        "mask_files": ["mask", "segm", "segmentation"],
        "transform_files": ["affine", "transform", "registration"],
    }
    output: dict[str, list[dict[str, str | float]]] = {}
    for group, tokens in patterns.items():
        hits = []
        for column in columns:
            lowered = column.lower()
            matched = [token for token in tokens if token in lowered]
            if matched:
                hits.append(
                    {
                        "column": column,
                        "confidence": min(1.0, 0.45 + 0.15 * len(matched)),
                        "evidence": ",".join(matched),
                    }
                )
        output[group] = hits
    return output

