from __future__ import annotations

from typing import Any

from .common import SCHEMA_VERSION


def manifest_json_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://cytocave.local/schemas/upenn_gbm_patient_bundle_manifest.schema.json",
        "title": "UPENN-GBM Patient Bundle manifest",
        "type": "object",
        "required": [
            "schema_version",
            "bundle_id",
            "dataset",
            "patient_id",
            "timepoints",
            "node_table",
            "edge_table",
            "edge_semantics",
            "target_label",
            "provenance",
            "known_limitations",
            "unresolved_semantics",
        ],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "bundle_id": {"type": "string"},
            "dataset": {
                "type": "object",
                "required": ["name", "version"],
                "properties": {
                    "name": {"type": "string"},
                    "version": {"type": "string"},
                },
                "additionalProperties": True,
            },
            "patient_id": {"type": "string"},
            "source_identifiers": {"type": "object"},
            "timepoints": {"type": "array", "items": {"type": "object"}},
            "source_file_references": {"type": "array", "items": {"type": "object"}},
            "mri_modalities": {"type": "array", "items": {"type": "object"}},
            "expert_masks": {"type": "array", "items": {"type": "object"}},
            "spatial_geometry": {"type": "object"},
            "node_table": {"type": "object", "required": ["path", "format"]},
            "edge_table": {"type": "object", "required": ["path", "format"]},
            "target_label": {"type": "object"},
            "edge_semantics": {"type": "object"},
            "preprocessing_provenance": {"type": "object"},
            "provenance": {"type": "object"},
            "known_limitations": {"type": "array", "items": {"type": "string"}},
            "unresolved_semantics": {"type": "array", "items": {"type": "object"}},
        },
        "additionalProperties": True,
    }

