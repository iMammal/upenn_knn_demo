"""Dataset catalog and controlled-comparison validation for UPENN-GBM graph runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

try:  # Pydantic v2
    from pydantic import ConfigDict, field_validator

    PYDANTIC_V2 = True
except ImportError:  # Pydantic v1
    from pydantic import validator as field_validator

    ConfigDict = None  # type: ignore[assignment]
    PYDANTIC_V2 = False


CATALOG_SCHEMA_VERSION = 1
KMEANS_ASSIGNMENT_SEMANTICS = "kmeans_cluster_assignments_not_graph_communities"

EXPERIMENTAL_PARAMETERS = {
    "case_id",
    "node_count",
    "requested_max_nodes",
    "seed",
    "knn_k",
    "kmeans_cluster_count",
}

PARAMETER_ALIASES = {
    "case": "case_id",
    "case_id": "case_id",
    "node_count": "node_count",
    "nodes": "node_count",
    "sample": "node_count",
    "sampled_nodes": "node_count",
    "requested_max_nodes": "requested_max_nodes",
    "max_nodes": "requested_max_nodes",
    "seed": "seed",
    "random_seed": "seed",
    "knn_k": "knn_k",
    "k": "knn_k",
    "kmeans_cluster_count": "kmeans_cluster_count",
    "cluster_count": "kmeans_cluster_count",
    "clusters": "kmeans_cluster_count",
}

RUN_DIR_RE = re.compile(
    r"^(?P<case_id>UPENN-GBM-[A-Za-z0-9]+(?:_\d+)?)"
    r"_n(?P<requested_max_nodes>\d+)"
    r"_s(?P<seed>\d+)"
    r"_k(?P<knn_k>\d+)"
    r"(?:_|$)"
)
EDGE_FILE_RE = re.compile(r"(?:^|_)k(?P<knn_k>\d+)(?:_|\.|$)")
CLUSTER_FILE_RE = re.compile(
    r"^modules_kmeans_c(?P<kmeans_cluster_count>\d+)_s(?P<kmeans_seed>\d+)\.csv$"
)


class CatalogError(Exception):
    """Base class for catalog build and comparison errors."""


class MissingMetadataError(CatalogError):
    """Raised when required metadata is absent."""


class MetadataConflictError(CatalogError):
    """Raised when filename and metadata values disagree."""


class DuplicateVariantError(CatalogError):
    """Raised when two files describe the same variant ID."""


class InvalidComparisonParameterError(CatalogError):
    """Raised when a comparison parameter is not a supported experimental variable."""


class VariantNotFoundError(CatalogError):
    """Raised when no catalog variant matches a requested comparison side."""


class AmbiguousComparisonError(CatalogError):
    """Raised when a comparison request matches multiple controlled pairs."""


class ConfoundedComparisonError(CatalogError):
    """Raised when a comparison changes variables other than the requested one."""

    def __init__(self, message: str, confounds: dict[str, tuple[Any, Any]]) -> None:
        super().__init__(message)
        self.confounds = confounds


class CatalogModel(BaseModel):
    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid", frozen=True)
    else:
        class Config:
            extra = "forbid"
            allow_mutation = False


class ExperimentalParameters(CatalogModel):
    case_id: str
    node_count: int = Field(..., ge=1)
    requested_max_nodes: int = Field(..., ge=1)
    seed: int = Field(..., ge=0)
    knn_k: int = Field(..., ge=1)
    kmeans_cluster_count: int = Field(..., ge=1)


class SourcePaths(CatalogModel):
    run_dir: str
    case_dir: str
    nodes_file: str
    edges_file: str
    cluster_file: str
    metrics_file: str
    module_metrics_file: str | None = None


class GraphVariant(CatalogModel):
    variant_id: str
    parameters: ExperimentalParameters
    paths: SourcePaths
    status: str
    edge_count: int | None = Field(default=None, ge=0)
    k_effective: int
    k_requested: int
    kmeans_seed: int
    cluster_assignment_semantics: str = KMEANS_ASSIGNMENT_SEMANTICS

    @property
    def case_id(self) -> str:
        return self.parameters.case_id

    def parameter_map(self) -> dict[str, int | str]:
        return {
            "case_id": self.parameters.case_id,
            "node_count": self.parameters.node_count,
            "requested_max_nodes": self.parameters.requested_max_nodes,
            "seed": self.parameters.seed,
            "knn_k": self.parameters.knn_k,
            "kmeans_cluster_count": self.parameters.kmeans_cluster_count,
        }


class MatchedComparison(CatalogModel):
    case_id: str
    differing_parameter: str
    left_value: int | str
    right_value: int | str
    left_variant: GraphVariant
    right_variant: GraphVariant
    fixed_parameters: dict[str, int | str]
    confounds: dict[str, tuple[int | str, int | str]] = Field(default_factory=dict)

    @field_validator("confounds")
    def _sort_confounds(
        cls, value: dict[str, tuple[int | str, int | str]]
    ) -> dict[str, tuple[int | str, int | str]]:
        return {key: value[key] for key in sorted(value)}


class DatasetCatalog(CatalogModel):
    schema_version: int = CATALOG_SCHEMA_VERSION
    corpus_root: str
    variants: list[GraphVariant]
    experimental_parameters: list[str] = Field(
        default_factory=lambda: sorted(EXPERIMENTAL_PARAMETERS)
    )

    def list_cases(self) -> list[str]:
        return sorted({variant.case_id for variant in self.variants})

    def list_variants(self, case_id: str) -> list[GraphVariant]:
        resolved_case_id = self.resolve_case_id(case_id)
        return [variant for variant in self.variants if variant.case_id == resolved_case_id]

    def describe_variant(self, variant_id: str) -> GraphVariant:
        for variant in self.variants:
            if variant.variant_id == variant_id:
                return variant
        raise VariantNotFoundError(f"No catalog variant found for variant_id={variant_id!r}")

    def find_matched_comparison(
        self,
        case_id: str,
        differing_parameter: str,
        left_value: int | str,
        right_value: int | str,
        fixed_parameters: dict[str, int | str],
        *,
        allow_confounded: bool = False,
    ) -> MatchedComparison:
        resolved_case_id = self.resolve_case_id(case_id)
        differing = normalize_parameter_name(differing_parameter)
        fixed = normalize_fixed_parameters(fixed_parameters)
        if differing in fixed:
            raise InvalidComparisonParameterError(
                f"fixed_parameters must not include the differing parameter {differing!r}"
            )
        fixed_case_id = fixed.pop("case_id", None)
        if fixed_case_id is not None and self.resolve_case_id(str(fixed_case_id)) != resolved_case_id:
            raise InvalidComparisonParameterError(
                f"fixed_parameters case_id={fixed_case_id!r} does not match {case_id!r}"
            )

        left_value = normalize_parameter_value(differing, left_value)
        right_value = normalize_parameter_value(differing, right_value)
        candidates = [variant for variant in self.variants if variant.case_id == resolved_case_id]
        if not candidates:
            raise VariantNotFoundError(f"No variants found for case_id={case_id!r}")

        candidates = [
            variant
            for variant in candidates
            if all(variant.parameter_map()[name] == value for name, value in fixed.items())
        ]
        left = [
            variant
            for variant in candidates
            if variant.parameter_map()[differing] == left_value
        ]
        right = [
            variant
            for variant in candidates
            if variant.parameter_map()[differing] == right_value
        ]
        if not left:
            raise VariantNotFoundError(
                f"No {case_id!r} variant found with {differing}={left_value!r} "
                f"and fixed parameters {fixed!r}"
            )
        if not right:
            raise VariantNotFoundError(
                f"No {case_id!r} variant found with {differing}={right_value!r} "
                f"and fixed parameters {fixed!r}"
            )

        pairs: list[MatchedComparison] = []
        confounded_pairs: list[tuple[GraphVariant, GraphVariant, dict[str, tuple[Any, Any]]]] = []
        for left_variant in left:
            for right_variant in right:
                confounds = changed_parameters(left_variant, right_variant, excluding=differing)
                if confounds:
                    confounded_pairs.append((left_variant, right_variant, confounds))
                    if not allow_confounded:
                        continue
                pair_fixed = common_fixed_parameters(left_variant, right_variant, excluding=differing)
                pairs.append(
                    MatchedComparison(
                        case_id=resolved_case_id,
                        differing_parameter=differing,
                        left_value=left_value,
                        right_value=right_value,
                        left_variant=left_variant,
                        right_variant=right_variant,
                        fixed_parameters=pair_fixed,
                        confounds=confounds,
                    )
                )

        if not pairs:
            left_variant, right_variant, confounds = confounded_pairs[0]
            raise ConfoundedComparisonError(
                "Comparison is confounded: "
                f"{left_variant.variant_id!r} and {right_variant.variant_id!r} also differ by "
                + ", ".join(
                    f"{name} ({values[0]!r} vs {values[1]!r})"
                    for name, values in sorted(confounds.items())
                ),
                confounds,
            )
        if len(pairs) > 1:
            raise AmbiguousComparisonError(
                f"Comparison matched {len(pairs)} variant pairs. Add fixed_parameters for "
                "node_count, requested_max_nodes, seed, and kmeans_cluster_count as needed."
            )
        return pairs[0]

    def resolve_case_id(self, case_id: str) -> str:
        case_ids = self.list_cases()
        if case_id in case_ids:
            return case_id
        prefixed = [candidate for candidate in case_ids if candidate.startswith(f"{case_id}_")]
        if len(prefixed) == 1:
            return prefixed[0]
        if prefixed:
            raise AmbiguousComparisonError(
                f"case_id={case_id!r} matches multiple catalog cases: {', '.join(prefixed)}"
            )
        raise VariantNotFoundError(f"No variants found for case_id={case_id!r}")

    def to_json(self) -> str:
        return json.dumps(model_to_data(self), indent=2, sort_keys=True) + "\n"


def scan_graph_corpus(corpus_root: Path) -> DatasetCatalog:
    root = corpus_root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")
    variants = sorted(_scan_variants(root), key=variant_sort_key)
    seen: dict[str, GraphVariant] = {}
    for variant in variants:
        existing = seen.get(variant.variant_id)
        if existing is not None:
            raise DuplicateVariantError(
                f"Duplicate variant_id {variant.variant_id!r} for "
                f"{existing.paths.case_dir!r} and {variant.paths.case_dir!r}"
            )
        seen[variant.variant_id] = variant
    return DatasetCatalog(corpus_root=str(root), variants=variants)


def write_catalog(catalog: DatasetCatalog, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(catalog.to_json(), encoding="utf-8")
    return output_path


def load_catalog(path: Path) -> DatasetCatalog:
    text = path.read_text(encoding="utf-8")
    if hasattr(DatasetCatalog, "model_validate_json"):
        return DatasetCatalog.model_validate_json(text)
    return DatasetCatalog.parse_raw(text)


def _scan_variants(root: Path) -> Iterable[GraphVariant]:
    for metrics_path in sorted(root.rglob("metrics.json")):
        case_dir = metrics_path.parent
        metrics = read_json_object(metrics_path)
        if metrics.get("status") != "ok":
            raise MissingMetadataError(f"{metrics_path} status must be 'ok'")
        nodes_path = require_file(case_dir / "nodes.csv")
        run_dir = case_dir.parent

        run_metadata = parse_run_dir_name(run_dir.name, run_dir)
        case_id = require_string(metrics, "case_id", metrics_path)
        if case_id != run_metadata["case_id"]:
            raise MetadataConflictError(
                f"{metrics_path} case_id={case_id!r} conflicts with run directory "
                f"case_id={run_metadata['case_id']!r}"
            )

        node_count = require_int_any(metrics, ("sampled_nodes", "node_count"), metrics_path)
        requested_max_nodes = require_int(metrics, "max_nodes", metrics_path)
        if requested_max_nodes != run_metadata["requested_max_nodes"]:
            raise MetadataConflictError(
                f"{metrics_path} max_nodes={requested_max_nodes} conflicts with run directory "
                f"n{run_metadata['requested_max_nodes']}"
            )

        k_requested = require_int(metrics, "k_requested", metrics_path)
        k_effective = require_int(metrics, "k_effective", metrics_path)
        if k_requested != k_effective:
            raise MetadataConflictError(
                f"{metrics_path} has ambiguous KNN k: k_requested={k_requested}, "
                f"k_effective={k_effective}"
            )
        if k_requested != run_metadata["knn_k"]:
            raise MetadataConflictError(
                f"{metrics_path} k_requested={k_requested} conflicts with run directory "
                f"k{run_metadata['knn_k']}"
            )

        edge_count = optional_int(metrics.get("edge_count"), "edge_count", metrics_path)
        edge_files = sorted(case_dir.glob("edges_k*.csv"))
        if not edge_files:
            raise MissingMetadataError(f"No edges_k*.csv files found under {case_dir}")
        cluster_files = sorted(case_dir.glob("modules_kmeans_c*_s*.csv"))
        if not cluster_files:
            raise MissingMetadataError(f"No modules_kmeans_c*_s*.csv files found under {case_dir}")

        for edge_path in edge_files:
            edge_k = parse_edge_file(edge_path)
            if edge_k != k_requested:
                raise MetadataConflictError(
                    f"{edge_path} KNN k={edge_k} conflicts with metadata k_requested={k_requested}"
                )
            for cluster_path in cluster_files:
                cluster_metadata = parse_cluster_file(cluster_path)
                module_metrics_path = (
                    cluster_path.with_name(
                        cluster_path.name.replace("modules_", "module_metrics_", 1)
                    ).with_suffix(".json")
                )
                if module_metrics_path.exists():
                    validate_module_metrics(
                        module_metrics_path,
                        node_count=node_count,
                        cluster_count=cluster_metadata["kmeans_cluster_count"],
                        kmeans_seed=cluster_metadata["kmeans_seed"],
                    )
                yield make_variant(
                    root=root,
                    run_dir=run_dir,
                    case_dir=case_dir,
                    nodes_path=nodes_path,
                    edge_path=edge_path,
                    cluster_path=cluster_path,
                    metrics_path=metrics_path,
                    module_metrics_path=module_metrics_path if module_metrics_path.exists() else None,
                    case_id=case_id,
                    node_count=node_count,
                    requested_max_nodes=requested_max_nodes,
                    seed=run_metadata["seed"],
                    knn_k=k_requested,
                    k_effective=k_effective,
                    edge_count=edge_count,
                    kmeans_cluster_count=cluster_metadata["kmeans_cluster_count"],
                    kmeans_seed=cluster_metadata["kmeans_seed"],
                    status=str(metrics["status"]),
                )


def make_variant(
    *,
    root: Path,
    run_dir: Path,
    case_dir: Path,
    nodes_path: Path,
    edge_path: Path,
    cluster_path: Path,
    metrics_path: Path,
    module_metrics_path: Path | None,
    case_id: str,
    node_count: int,
    requested_max_nodes: int,
    seed: int,
    knn_k: int,
    k_effective: int,
    edge_count: int | None,
    kmeans_cluster_count: int,
    kmeans_seed: int,
    status: str,
) -> GraphVariant:
    parameters = ExperimentalParameters(
        case_id=case_id,
        node_count=node_count,
        requested_max_nodes=requested_max_nodes,
        seed=seed,
        knn_k=knn_k,
        kmeans_cluster_count=kmeans_cluster_count,
    )
    variant_id = format_variant_id(parameters)
    return GraphVariant(
        variant_id=variant_id,
        parameters=parameters,
        paths=SourcePaths(
            run_dir=relative_path(root, run_dir),
            case_dir=relative_path(root, case_dir),
            nodes_file=relative_path(root, nodes_path),
            edges_file=relative_path(root, edge_path),
            cluster_file=relative_path(root, cluster_path),
            metrics_file=relative_path(root, metrics_path),
            module_metrics_file=relative_path(root, module_metrics_path)
            if module_metrics_path
            else None,
        ),
        status=status,
        edge_count=edge_count,
        k_effective=k_effective,
        k_requested=knn_k,
        kmeans_seed=kmeans_seed,
    )


def format_variant_id(parameters: ExperimentalParameters) -> str:
    return (
        f"{parameters.case_id}__n{parameters.node_count}"
        f"__max{parameters.requested_max_nodes}"
        f"__s{parameters.seed}"
        f"__k{parameters.knn_k}"
        f"__c{parameters.kmeans_cluster_count}"
    )


def parse_run_dir_name(run_dir_name: str, path: Path) -> dict[str, int | str]:
    match = RUN_DIR_RE.search(run_dir_name)
    if not match:
        raise MissingMetadataError(
            f"Run directory {path} must include case_id, n<max_nodes>, s<seed>, and k<knn_k>"
        )
    return {
        "case_id": match.group("case_id"),
        "requested_max_nodes": int(match.group("requested_max_nodes")),
        "seed": int(match.group("seed")),
        "knn_k": int(match.group("knn_k")),
    }


def parse_edge_file(edge_path: Path) -> int:
    match = EDGE_FILE_RE.search(edge_path.name)
    if not match:
        raise MissingMetadataError(f"Edge file {edge_path} must include k<knn_k>")
    return int(match.group("knn_k"))


def parse_cluster_file(cluster_path: Path) -> dict[str, int]:
    match = CLUSTER_FILE_RE.match(cluster_path.name)
    if not match:
        raise MissingMetadataError(
            f"Cluster file {cluster_path} must be named modules_kmeans_c<clusters>_s<seed>.csv"
        )
    return {
        "kmeans_cluster_count": int(match.group("kmeans_cluster_count")),
        "kmeans_seed": int(match.group("kmeans_seed")),
    }


def validate_module_metrics(
    path: Path, *, node_count: int, cluster_count: int, kmeans_seed: int
) -> None:
    payload = read_json_object(path)
    metrics_clusters = require_int(payload, "clusters", path)
    if metrics_clusters != cluster_count:
        raise MetadataConflictError(
            f"{path} clusters={metrics_clusters} conflicts with cluster filename c{cluster_count}"
        )
    metrics_nodes = require_int_any(payload, ("n_nodes", "node_count"), path)
    if metrics_nodes != node_count:
        raise MetadataConflictError(
            f"{path} n_nodes={metrics_nodes} conflicts with graph node_count={node_count}"
        )
    metrics_seed = require_int(payload, "seed", path)
    if metrics_seed != kmeans_seed:
        raise MetadataConflictError(
            f"{path} seed={metrics_seed} conflicts with cluster filename s{kmeans_seed}"
        )


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MissingMetadataError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise MissingMetadataError(f"{path} must contain a JSON object")
    return payload


def require_file(path: Path) -> Path:
    if not path.exists():
        raise MissingMetadataError(f"Required file is missing: {path}")
    return path


def require_string(payload: dict[str, Any], key: str, source: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise MissingMetadataError(f"{source} is missing required string metadata {key!r}")
    return value


def require_int(payload: dict[str, Any], key: str, source: Path) -> int:
    if key not in payload:
        raise MissingMetadataError(f"{source} is missing required integer metadata {key!r}")
    return coerce_int(payload[key], key, source)


def require_int_any(payload: dict[str, Any], keys: tuple[str, ...], source: Path) -> int:
    for key in keys:
        if key in payload:
            return coerce_int(payload[key], key, source)
    raise MissingMetadataError(
        f"{source} is missing one of required integer metadata fields: {', '.join(keys)}"
    )


def optional_int(value: Any, key: str, source: Path) -> int | None:
    if value is None:
        return None
    return coerce_int(value, key, source)


def coerce_int(value: Any, key: str, source: Path) -> int:
    if isinstance(value, bool):
        raise MissingMetadataError(f"{source} metadata {key!r} must be an integer")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise MissingMetadataError(f"{source} metadata {key!r} must be an integer") from exc
    if integer != value and not (isinstance(value, str) and str(integer) == value):
        raise MissingMetadataError(f"{source} metadata {key!r} must be an integer")
    return integer


def relative_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path)


def variant_sort_key(variant: GraphVariant) -> tuple[str, int, int, int, int, str]:
    params = variant.parameters
    return (
        params.case_id,
        params.node_count,
        params.seed,
        params.knn_k,
        params.kmeans_cluster_count,
        variant.paths.case_dir,
    )


def normalize_parameter_name(name: str) -> str:
    normalized = PARAMETER_ALIASES.get(name)
    if normalized is None:
        raise InvalidComparisonParameterError(
            f"{name!r} is not a supported experimental parameter. "
            f"Use one of: {', '.join(sorted(EXPERIMENTAL_PARAMETERS))}"
        )
    return normalized


def normalize_fixed_parameters(
    fixed_parameters: dict[str, int | str]
) -> dict[str, int | str]:
    fixed: dict[str, int | str] = {}
    for raw_name, value in fixed_parameters.items():
        name = normalize_parameter_name(raw_name)
        fixed[name] = normalize_parameter_value(name, value)
    return {key: fixed[key] for key in sorted(fixed)}


def normalize_parameter_value(parameter: str, value: int | str) -> int | str:
    if parameter == "case_id":
        return str(value)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidComparisonParameterError(
            f"{parameter!r} value must be an integer, got {value!r}"
        ) from exc


def changed_parameters(
    left: GraphVariant, right: GraphVariant, *, excluding: str
) -> dict[str, tuple[int | str, int | str]]:
    left_params = left.parameter_map()
    right_params = right.parameter_map()
    return {
        name: (left_params[name], right_params[name])
        for name in sorted(EXPERIMENTAL_PARAMETERS)
        if name != excluding and left_params[name] != right_params[name]
    }


def common_fixed_parameters(
    left: GraphVariant, right: GraphVariant, *, excluding: str
) -> dict[str, int | str]:
    left_params = left.parameter_map()
    right_params = right.parameter_map()
    return {
        name: left_params[name]
        for name in sorted(EXPERIMENTAL_PARAMETERS)
        if name != excluding and left_params[name] == right_params[name]
    }


def model_to_data(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return json.loads(model.json())
