"""Typed live CytoCave integration helpers for constrained planner execution."""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

try:  # Pydantic v2
    from pydantic import ConfigDict, field_validator

    PYDANTIC_V2 = True
except ImportError:  # Pydantic v1
    from pydantic import validator as field_validator

    ConfigDict = None  # type: ignore[assignment]
    PYDANTIC_V2 = False

from exporters.deepcytocave.catalog import (
    ComparisonResult,
    VariantRecord,
    deterministic_json,
    is_absolute_path_string,
    model_to_data,
)


CYTOCAVE_BASE_URL_ENV_VAR = "CYTOCAVE_BASE_URL"
DEFAULT_CYTOCAVE_BASE_URL = "http://localhost:3273"


class CytoCaveIntegrationError(Exception):
    """Base error for live CytoCave integration failures."""


class CytoCaveMappingError(CytoCaveIntegrationError):
    """Raised when a catalog variant cannot be mapped to a CytoCave subject."""


class CytoCaveResponseError(CytoCaveIntegrationError):
    """Raised when a live CytoCave response violates the expected contract."""


class TopologyComparisonError(CytoCaveIntegrationError):
    """Raised when topology/LUT comparison inputs are missing or malformed."""


class LiveModel(BaseModel):
    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid", frozen=True)
    else:

        class Config:
            extra = "forbid"
            allow_mutation = False


class CytoCaveVariantReference(LiveModel):
    dataset_folder: str = Field(..., description="CytoCave dataset folder under data/.")
    lookup_table_id: str = Field(..., description="CytoCave lookup table suffix without LookupTable_ prefix.")
    subject_id: str = Field(..., description="Subject ID as listed in the CytoCave dataset index.")
    topology_file: str = Field(..., description="Topology filename relative to the CytoCave dataset folder.")
    network_file: str = Field(..., description="Network filename relative to the CytoCave dataset folder.")
    export_root: str = Field(..., description="DeepCytoCave export root containing data/.")


class CytoCaveSubject(LiveModel):
    subjectID: str


class CytoCaveCompareRequest(LiveModel):
    datasetFolder: str
    lookupTableId: str
    left: CytoCaveSubject
    right: CytoCaveSubject
    layout: str = "side-by-side"
    syncOrientation: bool = True
    orientationSource: str = "left"

    @field_validator("layout")
    def _layout_must_be_side_by_side(cls, value: str) -> str:
        if value != "side-by-side":
            raise ValueError("layout must be 'side-by-side'")
        return value

    @field_validator("orientationSource")
    def _orientation_source_is_known(cls, value: str) -> str:
        if value not in {"left", "right"}:
            raise ValueError("orientationSource must be 'left' or 'right'")
        return value


class CytoCaveStateResponse(LiveModel):
    ok: bool = True
    revision: str | None = None
    state: dict[str, Any]
    variants: dict[str, Any] | None = None


class CytoCaveCompareResponse(LiveModel):
    ok: bool
    revision: str | None = None
    state: dict[str, Any] | None = None
    variants: dict[str, Any] | None = None


class CytoCaveExportDescriptor(LiveModel):
    type: str
    fileName: str
    path: str | None = None
    url: str | None = None


class CytoCaveExportResponse(LiveModel):
    ok: bool
    revision: str | None = None
    export: CytoCaveExportDescriptor
    state: dict[str, Any] | None = None


class TopologyMetricComparison(LiveModel):
    metric: str
    left_value: float | int | str | None = None
    right_value: float | int | str | None = None
    absolute_difference: float | int | None = None
    relative_difference: float | None = None
    status: str
    notes: str = ""


class TopologyComparisonArtifact(LiveModel):
    left_variant_id: str
    right_variant_id: str
    dataset_folder: str
    lookup_table_id: str
    left_subject_id: str
    right_subject_id: str
    topology_file: str
    lookup_table_file: str | None
    metrics: list[TopologyMetricComparison]


@dataclass(frozen=True)
class ResolvedCytoCaveComparison:
    left: CytoCaveVariantReference
    right: CytoCaveVariantReference

    @property
    def dataset_folder(self) -> str:
        return self.left.dataset_folder

    @property
    def lookup_table_id(self) -> str:
        return self.left.lookup_table_id


class ApprovedCytoCaveClient:
    """Small localhost-only HTTP client for the fixed live CytoCave endpoint set."""

    def __init__(self, base_url: str = DEFAULT_CYTOCAVE_BASE_URL, *, timeout_seconds: float = 15.0) -> None:
        self.base_url = validate_base_url(base_url)
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_NoCrossHostRedirectHandler(self.base_url))

    def request(self, method: str, endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if method not in {"GET", "POST"}:
            raise CytoCaveResponseError(f"unsupported method {method!r}")
        if endpoint not in {"/session/state", "/variants/compare", "/export/session"}:
            raise CytoCaveResponseError(f"endpoint is not allow-listed for live integration: {endpoint!r}")
        if not endpoint.startswith("/") or "://" in endpoint:
            raise CytoCaveResponseError(f"endpoint must be a fixed path, got {endpoint!r}")

        data = None
        headers = {"Accept": "application/json"}
        if method == "POST":
            data = json.dumps(payload or {}, sort_keys=True).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise CytoCaveResponseError(
                f"{method} {endpoint} returned HTTP {exc.code}: {extract_server_error(body)}"
            ) from exc
        except urllib.error.URLError as exc:
            raise CytoCaveResponseError(f"{method} {endpoint} failed: {exc}") from exc

        if status < 200 or status >= 300:
            raise CytoCaveResponseError(f"{method} {endpoint} returned HTTP {status}")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise CytoCaveResponseError(f"{method} {endpoint} returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise CytoCaveResponseError(f"{method} {endpoint} returned non-object JSON")
        if parsed.get("ok") is False:
            raise CytoCaveResponseError(f"{method} {endpoint} returned ok=false: {parsed.get('error', '')}")
        if parsed.get("ok") is not True and endpoint != "/session/state":
            raise CytoCaveResponseError(f"{method} {endpoint} response is missing ok=true")
        return parsed

    def get_session_state(self) -> CytoCaveStateResponse:
        return parse_session_state_response(self.request("GET", "/session/state"))

    def compare_variants(self, request: CytoCaveCompareRequest) -> CytoCaveCompareResponse:
        return parse_compare_response(self.request("POST", "/variants/compare", model_to_data(request)))

    def export_session(self) -> CytoCaveExportResponse:
        return parse_export_response(self.request("POST", "/export/session", {}))


class _NoCrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, base_url: str) -> None:
        super().__init__()
        parsed = urllib.parse.urlparse(base_url)
        self._allowed = (parsed.scheme, parsed.hostname, parsed.port)

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        target = (parsed.scheme, parsed.hostname, parsed.port)
        if target != self._allowed:
            raise CytoCaveResponseError(f"redirect to unapproved host rejected: {parsed.scheme}://{parsed.netloc}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_base_url(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("CytoCave base URL must use http or https")
    if parsed.username or parsed.password:
        raise ValueError("CytoCave base URL must not embed credentials")
    if parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError("CytoCave base URL must point to localhost or 127.0.0.1")
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        raise ValueError("CytoCave base URL must not include path, query, or fragment")
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "", "", "", "")).rstrip("/")


def parse_session_state_response(payload: dict[str, Any]) -> CytoCaveStateResponse:
    if payload.get("ok") is False:
        raise CytoCaveResponseError(f"session state response returned ok=false: {payload.get('error', '')}")
    if "ok" not in payload and "state" not in payload:
        payload = {
            "ok": True,
            "revision": payload.get("revision"),
            "state": payload,
            "variants": payload.get("viewports"),
        }
    response = _parse_model(CytoCaveStateResponse, payload, "session state response")
    if response.ok is not True:
        raise CytoCaveResponseError("session state response ok must be true")
    if not isinstance(response.state, dict):
        raise CytoCaveResponseError("session state response must include object state")
    return response


def parse_compare_response(payload: dict[str, Any]) -> CytoCaveCompareResponse:
    response = _parse_model(CytoCaveCompareResponse, payload, "compare response")
    if response.ok is not True:
        raise CytoCaveResponseError("compare response ok must be true")
    return response


def parse_export_response(payload: dict[str, Any]) -> CytoCaveExportResponse:
    response = _parse_model(CytoCaveExportResponse, payload, "export response")
    if response.ok is not True:
        raise CytoCaveResponseError("export response ok must be true")
    if response.export.type != "session":
        raise CytoCaveResponseError("export response type must be 'session'")
    if not response.export.fileName:
        raise CytoCaveResponseError("export response missing fileName")
    return response


def _parse_model(model: type[LiveModel], payload: dict[str, Any], label: str):
    try:
        if hasattr(model, "model_validate"):
            return model.model_validate(payload)
        return model.parse_obj(payload)
    except Exception as exc:
        raise CytoCaveResponseError(f"malformed {label}: {exc}") from exc


def extract_server_error(body: str) -> str:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return body[:500]
    if isinstance(parsed, dict):
        return str(parsed.get("error") or parsed.get("message") or "")[:500]
    return str(parsed)[:500]


def resolve_cytocave_comparison(
    comparison: ComparisonResult,
    *,
    export_roots: tuple[Path, ...] = (Path("deepcytocave_exports"),),
) -> ResolvedCytoCaveComparison:
    left = resolve_cytocave_variant(comparison.left_variant, export_roots=export_roots)
    right = resolve_cytocave_variant(comparison.right_variant, export_roots=export_roots)
    if left.dataset_folder != right.dataset_folder:
        raise CytoCaveMappingError("left and right variants resolve to different CytoCave dataset folders")
    if left.lookup_table_id != right.lookup_table_id:
        raise CytoCaveMappingError("left and right variants resolve to different CytoCave lookup table IDs")
    if left.topology_file != right.topology_file:
        raise CytoCaveMappingError("left and right variants resolve to different topology files")
    return ResolvedCytoCaveComparison(left=left, right=right)


def resolve_cytocave_variant(
    variant: VariantRecord,
    *,
    export_roots: tuple[Path, ...] = (Path("deepcytocave_exports"),),
) -> CytoCaveVariantReference:
    expected_subject = expected_cytocave_subject_id(variant)
    searched_roots: list[str] = []
    inspected_index_files: list[str] = []
    inspected_datasets: list[str] = []
    for export_root in export_roots:
        searched_roots.append(export_root.as_posix())
        if not export_root.exists():
            continue
        for index_path in sorted(export_root.glob("*/data/*/index.txt")):
            inspected_index_files.append(index_path.as_posix())
            data_dir = index_path.parents[1]
            dataset_folder = index_path.parent.name
            lookup_table_id = lookup_table_id_for_diagnostics(data_dir)
            inspected_datasets.append(
                f"{dataset_folder} (lookupTableId={lookup_table_id})"
            )
            rows = read_index_rows(index_path)
            for row in rows:
                if row["subjectID"] != expected_subject:
                    continue
                lookup_table_id = resolve_lookup_table_id(data_dir)
                return CytoCaveVariantReference(
                    dataset_folder=dataset_folder,
                    lookup_table_id=lookup_table_id,
                    subject_id=row["subjectID"],
                    topology_file=row["topology"],
                    network_file=row["network"],
                    export_root=index_path.parents[2].as_posix(),
                )
    raise_cytocave_mapping_error(
        variant=variant,
        expected_subject=expected_subject,
        searched_roots=searched_roots,
        inspected_index_files=inspected_index_files,
        inspected_datasets=inspected_datasets,
    )


def expected_cytocave_subject_id(variant: VariantRecord) -> str:
    params = variant.parameters
    return f"{params.case_id}__n{params.node_count}_s{params.seed}_k{params.knn_k}"


def raise_cytocave_mapping_error(
    *,
    variant: VariantRecord,
    expected_subject: str,
    searched_roots: list[str],
    inspected_index_files: list[str],
    inspected_datasets: list[str],
) -> None:
    roots = ", ".join(searched_roots) if searched_roots else "(none)"
    indexes = ", ".join(inspected_index_files) if inspected_index_files else "(none)"
    datasets = ", ".join(inspected_datasets) if inspected_datasets else "(none)"
    raise CytoCaveMappingError(
        "Could not resolve CytoCave mapping. "
        f"canonical_variant_id={variant.variant_id!r}; "
        f"expected_subject_id={expected_subject!r}; "
        f"export_roots_searched=[{roots}]; "
        f"index_files_inspected=[{indexes}]; "
        f"datasets_inspected=[{datasets}]. "
        "Check that the notebook or script passes repo_root/deepcytocave_exports, "
        "that the export root contains */data/*/index.txt, and that the index has the expected subjectID."
    )


def read_index_rows(index_path: Path) -> list[dict[str, str]]:
    with index_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["subjectID", "network", "topology"]:
            raise CytoCaveMappingError(f"{index_path} has unsupported index header")
        return list(reader)


def resolve_lookup_table_id(data_dir: Path) -> str:
    candidates = sorted(data_dir.glob("LookupTable_*.csv"))
    if len(candidates) != 1:
        raise CytoCaveMappingError(f"{data_dir} must contain exactly one LookupTable_*.csv")
    name = candidates[0].name
    return name[len("LookupTable_") : -len(".csv")]


def lookup_table_id_for_diagnostics(data_dir: Path) -> str:
    try:
        return resolve_lookup_table_id(data_dir)
    except CytoCaveMappingError as exc:
        return f"unresolved: {exc}"


def build_compare_request(resolved: ResolvedCytoCaveComparison) -> CytoCaveCompareRequest:
    return CytoCaveCompareRequest(
        datasetFolder=resolved.dataset_folder,
        lookupTableId=resolved.lookup_table_id,
        left=CytoCaveSubject(subjectID=resolved.left.subject_id),
        right=CytoCaveSubject(subjectID=resolved.right.subject_id),
        layout="side-by-side",
        syncOrientation=True,
        orientationSource="left",
    )


def compute_topology_comparison(
    comparison: ComparisonResult,
    resolved: ResolvedCytoCaveComparison,
    output_dir: Path,
) -> TopologyComparisonArtifact:
    output_dir.mkdir(parents=True, exist_ok=True)
    topology_path = Path(resolved.left.export_root) / "data" / resolved.dataset_folder / resolved.left.topology_file
    lookup_path = (
        Path(resolved.left.export_root)
        / "data"
        / f"LookupTable_{resolved.lookup_table_id}.csv"
    )
    topology_rows = read_topology_rows(topology_path)
    header = topology_rows[0]
    data_rows = topology_rows[1:]
    metrics: list[TopologyMetricComparison] = [
        compare_scalar_metric("node_count", len(data_rows), len(data_rows), "available", ""),
    ]

    left_cluster = cluster_column_name(comparison.left_variant)
    right_cluster = cluster_column_name(comparison.right_variant)
    if left_cluster in header and right_cluster in header:
        left_idx = header.index(left_cluster)
        right_idx = header.index(right_cluster)
        changed = sum(1 for row in data_rows if row[left_idx] != row[right_idx])
        metrics.append(compare_scalar_metric("cluster_changed_node_count", changed, 0, "available", "right value is no-change baseline"))
        fraction = changed / len(data_rows) if data_rows else 0.0
        metrics.append(compare_scalar_metric("cluster_changed_fraction", fraction, 0.0, "available", "right value is no-change baseline"))
    else:
        metrics.append(
            TopologyMetricComparison(
                metric="cluster_assignment_delta",
                status="unavailable",
                notes=f"missing {left_cluster!r} or {right_cluster!r} in topology header",
            )
        )

    if lookup_path.exists():
        lut_rows = read_lut_rows(lookup_path)
        for base in ("degree_export", "strength_export"):
            left_col = f"{base}_k{comparison.left_variant.parameters.knn_k}"
            right_col = f"{base}_k{comparison.right_variant.parameters.knn_k}"
            metrics.extend(compare_numeric_lut_column_pair(lut_rows, left_col, right_col))
    else:
        metrics.append(
            TopologyMetricComparison(
                metric="lut_metrics",
                status="unavailable",
                notes=f"missing lookup table {lookup_path}",
            )
        )

    artifact = TopologyComparisonArtifact(
        left_variant_id=comparison.left_variant.variant_id,
        right_variant_id=comparison.right_variant.variant_id,
        dataset_folder=resolved.dataset_folder,
        lookup_table_id=resolved.lookup_table_id,
        left_subject_id=resolved.left.subject_id,
        right_subject_id=resolved.right.subject_id,
        topology_file=resolved.left.topology_file,
        lookup_table_file=lookup_path.as_posix() if lookup_path.exists() else None,
        metrics=metrics,
    )
    write_topology_comparison(artifact, output_dir)
    return artifact


def read_topology_rows(path: Path) -> list[list[str]]:
    if not path.exists():
        raise TopologyComparisonError(f"missing topology file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise TopologyComparisonError(f"{path} must contain a header and at least one node row")
    header = rows[0]
    if len(header) < 5 or header[0] != "label" or header[1] == "" or header[2] != "" or header[3] != "":
        raise TopologyComparisonError(f"{path} does not match expected DeepCytoCave topology header")
    width = len(header)
    for row_number, row in enumerate(rows[1:], start=2):
        if len(row) != width:
            raise TopologyComparisonError(f"{path} row {row_number} has {len(row)} fields, expected {width}")
        int(row[0])
        for value in row[1:4]:
            float(value)
    return rows


def read_lut_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if not reader.fieldnames or "label" not in reader.fieldnames:
            raise TopologyComparisonError(f"{path} must be a semicolon LUT with label column")
        return list(reader)


def cluster_column_name(variant: VariantRecord) -> str:
    params = variant.parameters
    return f"KMeans_k{params.knn_k}_c{params.kmeans_cluster_count}_s{variant.kmeans_seed}_Clustering"


def compare_numeric_lut_column_pair(
    rows: list[dict[str, str]], left_col: str, right_col: str
) -> list[TopologyMetricComparison]:
    if not rows or left_col not in rows[0] or right_col not in rows[0]:
        return [
            TopologyMetricComparison(
                metric=f"{left_col}_vs_{right_col}",
                status="unavailable",
                notes="one or both LUT columns are missing",
            )
        ]
    left_values = parse_float_column(rows, left_col)
    right_values = parse_float_column(rows, right_col)
    if left_values is None or right_values is None:
        return [
            TopologyMetricComparison(
                metric=f"{left_col}_vs_{right_col}",
                status="incompatible",
                notes="one or both LUT columns contain non-numeric values",
            )
        ]
    return [
        compare_scalar_metric(f"mean_{left_col}_vs_{right_col}", mean(left_values), mean(right_values), "available", ""),
        compare_scalar_metric(f"sum_{left_col}_vs_{right_col}", sum(left_values), sum(right_values), "available", ""),
    ]


def parse_float_column(rows: list[dict[str, str]], column: str) -> list[float] | None:
    values: list[float] = []
    for row in rows:
        raw = row.get(column)
        if raw in (None, ""):
            return None
        try:
            value = float(raw)
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def compare_scalar_metric(
    metric: str,
    left_value: float | int,
    right_value: float | int,
    status: str,
    notes: str,
) -> TopologyMetricComparison:
    absolute = float(right_value) - float(left_value)
    relative = None if float(left_value) == 0 else absolute / float(left_value)
    return TopologyMetricComparison(
        metric=metric,
        left_value=left_value,
        right_value=right_value,
        absolute_difference=absolute,
        relative_difference=relative,
        status=status,
        notes=notes,
    )


def write_topology_comparison(artifact: TopologyComparisonArtifact, output_dir: Path) -> None:
    (output_dir / "comparison.json").write_text(
        deterministic_json(model_to_data(artifact)),
        encoding="utf-8",
    )
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "metric",
                "left_value",
                "right_value",
                "absolute_difference",
                "relative_difference",
                "status",
                "notes",
            ],
        )
        writer.writeheader()
        for metric in artifact.metrics:
            writer.writerow(model_to_data(metric))


def response_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def reject_path_outside_roots(path: Path, roots: tuple[Path, ...]) -> None:
    if is_absolute_path_string(path.as_posix()):
        raise ValueError(f"path must be relative, got {path}")
    if ".." in path.parts:
        raise ValueError(f"path must not traverse parent directories: {path}")
    if not any(is_relative_to(path, root) for root in roots):
        raise ValueError(f"path {path} is outside approved output roots")


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
