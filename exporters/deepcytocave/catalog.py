"""Dataset catalog contracts and controlled-comparison validation for UPENN-GBM."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field, PrivateAttr

try:  # Pydantic v2
    from pydantic import ConfigDict, field_validator

    PYDANTIC_V2 = True
except ImportError:  # Pydantic v1
    from pydantic import validator as field_validator

    ConfigDict = None  # type: ignore[assignment]
    PYDANTIC_V2 = False


CATALOG_SCHEMA_VERSION = "0.1"
SUPPORTED_SCHEMA_MAJOR = "0"
RUNTIME_ROOT_ENV_VAR = "DEEPCYTOCAVE_CORPUS_ROOT"
KMEANS_ASSIGNMENT_SEMANTICS = "kmeans_cluster_assignments_not_graph_communities"
DEMO_COMPARISON_CASE_IDS = (
    "UPENN-GBM-00002_11",
    "UPENN-GBM-00006_11",
    "UPENN-GBM-00009_11",
    "UPENN-GBM-00011_11",
    "UPENN-GBM-00013_11",
)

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
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


class CatalogError(Exception):
    """Base class for catalog build, load, and comparison errors."""


class MissingMetadataError(CatalogError):
    """Raised when required source metadata is absent."""


class MetadataConflictError(CatalogError):
    """Raised when filename and metadata values disagree."""


class DuplicateVariantError(CatalogError):
    """Raised when two source files describe the same variant ID."""


class InvalidComparisonParameterError(CatalogError):
    """Raised when a comparison parameter is not a supported experimental variable."""


class VariantNotFoundError(CatalogError):
    """Raised when no catalog variant matches a requested case or comparison side."""


class AmbiguousComparisonError(CatalogError):
    """Raised when a comparison request matches multiple controlled pairs."""


class MissingFixedParameterError(AmbiguousComparisonError):
    """Raised when a comparison needs additional fixed parameters to resolve exactly."""


class ConfoundedComparisonError(CatalogError):
    """Raised when a comparison changes variables other than the requested one."""

    def __init__(self, message: str, confounds: dict[str, tuple[Any, Any]]) -> None:
        super().__init__(message)
        self.confounds = confounds


class UnsupportedSchemaVersionError(CatalogError):
    """Raised when a catalog has an unsupported major schema version."""


class CatalogModel(BaseModel):
    """Strict base model for public catalog contracts."""

    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
    else:

        class Config:
            extra = "forbid"
            allow_mutation = False
            allow_population_by_field_name = True


class ExperimentalParameters(CatalogModel):
    """Experimental variables that define one graph/cluster variant."""

    case_id: str = Field(
        ...,
        description="UPENN-GBM case identifier from source metadata, for example UPENN-GBM-00013_11.",
    )
    node_count: int = Field(
        ...,
        ge=1,
        description="Actual number of sampled graph nodes in nodes.csv.",
    )
    requested_max_nodes: int = Field(
        ...,
        ge=1,
        description="Requested sampling cap from source run metadata, usually max_nodes.",
    )
    seed: int = Field(
        ...,
        ge=0,
        description="Random seed for the graph/node-sampling run, parsed from the run folder.",
    )
    knn_k: int = Field(
        ...,
        ge=1,
        description="KNN neighborhood size used to build the graph.",
    )
    kmeans_cluster_count: int = Field(
        ...,
        ge=1,
        description="Requested KMeans cluster count parsed from modules_kmeans_c<clusters>_s<seed>.csv.",
    )


class SourcePaths(CatalogModel):
    """Relative source artifact paths for one variant."""

    run_dir: str = Field(..., description="Run directory relative to catalog corpus_root.")
    case_dir: str = Field(..., description="Nested case directory relative to catalog corpus_root.")
    nodes_file: str = Field(..., description="nodes.csv path relative to catalog corpus_root.")
    edges_file: str = Field(..., description="edges_k*.csv path relative to catalog corpus_root.")
    cluster_file: str = Field(
        ...,
        description="modules_kmeans_c*_s*.csv path relative to catalog corpus_root.",
    )
    metrics_file: str = Field(..., description="metrics.json path relative to catalog corpus_root.")
    module_metrics_file: str | None = Field(
        default=None,
        description="module_metrics_kmeans_c*_s*.json path relative to catalog corpus_root, when present.",
    )

    @field_validator(
        "run_dir",
        "case_dir",
        "nodes_file",
        "edges_file",
        "cluster_file",
        "metrics_file",
        "module_metrics_file",
    )
    def _reject_absolute_paths(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if is_absolute_path_string(value):
            raise ValueError(f"catalog artifact path must be relative, got {value!r}")
        return normalize_portable_path(value)


class VariantRecord(CatalogModel):
    """Frozen public record for one graph and KMeans cluster artifact variant."""

    variant_id: str = Field(
        ...,
        description=(
            "Canonical variant key: "
            "<case_id>__n<node_count>__max<requested_max_nodes>__s<seed>__k<knn_k>__c<clusters>."
        ),
    )
    parameters: ExperimentalParameters = Field(
        ...,
        description="Distinct experimental variables represented by this variant.",
    )
    paths: SourcePaths = Field(
        ...,
        description="Relative artifact paths for this variant. Paths are never serialized as absolute paths.",
    )
    status: str = Field(..., description="Source processing status; generated catalogs require 'ok'.")
    edge_count: int | None = Field(
        default=None,
        ge=0,
        description="Number of graph edges reported by source metrics, when present.",
    )
    k_effective: int = Field(..., ge=1, description="Effective KNN k reported by source metrics.")
    k_requested: int = Field(..., ge=1, description="Requested KNN k reported by source metrics.")
    kmeans_seed: int = Field(
        ...,
        ge=0,
        description="KMeans seed parsed from the cluster assignment filename.",
    )
    cluster_assignment_semantics: str = Field(
        default=KMEANS_ASSIGNMENT_SEMANTICS,
        description=(
            "Semantic warning: KMeans assignments are visualization partitions, "
            "not graph communities or graph modules."
        ),
    )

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


class ComparisonRequest(CatalogModel):
    """Public request contract for finding a controlled comparison."""

    case_id: str = Field(
        ...,
        description="Case ID to compare. Base IDs such as UPENN-GBM-00013 may resolve to UPENN-GBM-00013_11.",
    )
    differing_parameter: str = Field(
        ...,
        description="The single experimental parameter intended to differ, for example knn_k.",
    )
    left_value: int | str = Field(..., description="Value of differing_parameter on the left side.")
    right_value: int | str = Field(..., description="Value of differing_parameter on the right side.")
    fixed_parameters: dict[str, int | str] = Field(
        default_factory=dict,
        description=(
            "Experimental variables that must be held constant. For KNN k comparisons, "
            "case, node_count, requested_max_nodes, seed, and kmeans_cluster_count should be fixed."
        ),
    )
    allow_confounded: bool = Field(
        default=False,
        description="When false, reject comparisons that change variables other than differing_parameter.",
    )


class ComparisonResult(CatalogModel):
    """Public result contract for a matched comparison."""

    case_id: str = Field(..., description="Resolved catalog case ID used for matching.")
    differing_parameter: str = Field(..., description="The single requested differing parameter.")
    left_value: int | str = Field(..., description="Matched left value for differing_parameter.")
    right_value: int | str = Field(..., description="Matched right value for differing_parameter.")
    left_variant: VariantRecord = Field(..., description="Left matched variant record.")
    right_variant: VariantRecord = Field(..., description="Right matched variant record.")
    fixed_parameters: dict[str, int | str] = Field(
        ...,
        description="Parameters that were equal in the matched pair.",
    )
    confounds: dict[str, tuple[int | str, int | str]] = Field(
        default_factory=dict,
        description="Parameters that also changed. Empty for controlled comparisons.",
    )

    @field_validator("confounds")
    def _sort_confounds(
        cls, value: dict[str, tuple[int | str, int | str]]
    ) -> dict[str, tuple[int | str, int | str]]:
        return {key: value[key] for key in sorted(value)}


class TopologySummary(CatalogModel):
    """Public summary contract for topology-level catalog information."""

    topology_id: str = Field(..., description="Stable topology or node-set identifier.")
    case_id: str = Field(..., description="Resolved UPENN-GBM case ID.")
    node_count: int = Field(..., ge=1, description="Number of topology nodes.")
    seed: int = Field(..., ge=0, description="Graph/node-sampling random seed.")
    requested_max_nodes: int = Field(..., ge=1, description="Requested node sampling cap.")
    available_knn_k: list[int] = Field(
        default_factory=list,
        description="KNN k values available for this topology.",
    )
    available_kmeans_cluster_counts: list[int] = Field(
        default_factory=list,
        description="KMeans cluster counts available for this topology.",
    )
    coordinate_columns: tuple[str, str, str] = Field(
        default=("x", "y", "z"),
        description="Coordinate columns used by topology-compatible node files.",
    )
    cluster_assignment_semantics: str = Field(
        default=KMEANS_ASSIGNMENT_SEMANTICS,
        description="KMeans assignments are not graph communities/modules.",
    )


class ClusterSummary(CatalogModel):
    """Public summary contract for one cluster assignment artifact."""

    variant_id: str = Field(..., description="VariantRecord.variant_id for this cluster artifact.")
    case_id: str = Field(..., description="Resolved UPENN-GBM case ID.")
    kmeans_cluster_count: int = Field(..., ge=1, description="Requested KMeans cluster count.")
    kmeans_seed: int = Field(..., ge=0, description="KMeans seed parsed from the artifact filename.")
    n_nodes: int = Field(..., ge=1, description="Number of nodes assigned to clusters.")
    n_modules_nonempty: int | None = Field(
        default=None,
        ge=0,
        description="Number of nonempty KMeans clusters reported by module metrics, when available.",
    )
    module_size_min: int | None = Field(
        default=None,
        ge=0,
        description="Minimum cluster size reported by module metrics, when available.",
    )
    module_size_max: int | None = Field(
        default=None,
        ge=0,
        description="Maximum cluster size reported by module metrics, when available.",
    )
    module_size_entropy: float | None = Field(
        default=None,
        description="Cluster-size entropy reported by module metrics, when available.",
    )
    source_module_metrics_file: str | None = Field(
        default=None,
        description="Relative module metrics JSON path, when available.",
    )
    cluster_assignment_semantics: str = Field(
        default=KMEANS_ASSIGNMENT_SEMANTICS,
        description="KMeans assignments are not graph communities/modules.",
    )

    @field_validator("source_module_metrics_file")
    def _reject_absolute_metrics_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if is_absolute_path_string(value):
            raise ValueError(f"source_module_metrics_file must be relative, got {value!r}")
        return normalize_portable_path(value)


class Catalog(CatalogModel):
    """Top-level portable catalog contract."""

    _runtime_corpus_root: Path | None = PrivateAttr(default=None)

    schema_version: str = Field(
        default=CATALOG_SCHEMA_VERSION,
        description="Catalog schema version. Version 0.1 is the initial frozen public contract.",
    )
    corpus_root: str = Field(
        default="outputs",
        description=(
            "Portable corpus root used to resolve relative artifact paths. "
            "Serialized catalogs must not store machine-specific absolute paths."
        ),
    )
    variants: list[VariantRecord] = Field(
        default_factory=list,
        description="Deterministically sorted variant records.",
    )
    experimental_parameters: list[str] = Field(
        default_factory=lambda: sorted(EXPERIMENTAL_PARAMETERS),
        description="Experimental variables that controlled comparisons reason over.",
    )

    @field_validator("schema_version")
    def _validate_schema_version(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("schema_version must be a string")
        return value

    @field_validator("corpus_root")
    def _validate_portable_corpus_root(cls, value: str) -> str:
        if is_absolute_path_string(value):
            raise ValueError(f"corpus_root must be portable and relative, got {value!r}")
        return normalize_portable_path(value)

    def list_cases(self) -> list[str]:
        return sorted({variant.case_id for variant in self.variants})

    def list_variants(self, case_id: str) -> list[VariantRecord]:
        resolved_case_id = self.resolve_case_id(case_id)
        return [variant for variant in self.variants if variant.case_id == resolved_case_id]

    def describe_variant(self, variant_id: str) -> VariantRecord:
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
    ) -> ComparisonResult:
        return self.find_matched_comparison_request(
            ComparisonRequest(
                case_id=case_id,
                differing_parameter=differing_parameter,
                left_value=left_value,
                right_value=right_value,
                fixed_parameters=fixed_parameters,
                allow_confounded=allow_confounded,
            )
        )

    def find_matched_comparison_request(self, request: ComparisonRequest) -> ComparisonResult:
        resolved_case_id = self.resolve_case_id(request.case_id)
        differing = normalize_parameter_name(request.differing_parameter)
        fixed = normalize_fixed_parameters(request.fixed_parameters)
        if differing in fixed:
            raise InvalidComparisonParameterError(
                f"fixed_parameters must not include the differing parameter {differing!r}"
            )
        fixed_case_id = fixed.pop("case_id", None)
        if fixed_case_id is not None and self.resolve_case_id(str(fixed_case_id)) != resolved_case_id:
            raise InvalidComparisonParameterError(
                f"fixed_parameters case_id={fixed_case_id!r} does not match {request.case_id!r}"
            )

        left_value = normalize_parameter_value(differing, request.left_value)
        right_value = normalize_parameter_value(differing, request.right_value)
        if left_value == right_value:
            raise InvalidComparisonParameterError(
                f"left_value and right_value must differ for {differing!r}"
            )
        candidates = [variant for variant in self.variants if variant.case_id == resolved_case_id]
        if not candidates:
            raise VariantNotFoundError(f"No variants found for case_id={request.case_id!r}")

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
                f"No {request.case_id!r} variant found with {differing}={left_value!r} "
                f"and fixed parameters {fixed!r}"
            )
        if not right:
            raise VariantNotFoundError(
                f"No {request.case_id!r} variant found with {differing}={right_value!r} "
                f"and fixed parameters {fixed!r}"
            )

        pairs: list[ComparisonResult] = []
        confounded_pairs: list[tuple[VariantRecord, VariantRecord, dict[str, tuple[Any, Any]]]] = []
        for left_variant in left:
            for right_variant in right:
                confounds = changed_parameters(left_variant, right_variant, excluding=differing)
                if confounds:
                    confounded_pairs.append((left_variant, right_variant, confounds))
                    if not request.allow_confounded:
                        continue
                pair_fixed = common_fixed_parameters(left_variant, right_variant, excluding=differing)
                pairs.append(
                    ComparisonResult(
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

        if not pairs and confounded_pairs:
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
        if not pairs:
            raise VariantNotFoundError("No comparison pair matched the request")
        if len(pairs) > 1:
            required = sorted(
                {
                    name
                    for pair in pairs
                    for name in pair.fixed_parameters
                    if name not in fixed and name not in {"case_id", differing}
                }
            )
            suggestion = ", ".join(required) or "additional experimental parameters"
            raise MissingFixedParameterError(
                f"Comparison matched {len(pairs)} variant pairs. Add fixed_parameters for {suggestion}."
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

    def with_runtime_root(self, runtime_root: Path | str | None) -> Catalog:
        if runtime_root is None:
            return self
        catalog = copy_model(self)
        object.__setattr__(catalog, "_runtime_corpus_root", Path(runtime_root))
        return catalog

    def runtime_corpus_root(self, override: Path | str | None = None) -> Path:
        if override is not None:
            return Path(override)
        if self._runtime_corpus_root is not None:
            return self._runtime_corpus_root
        env_root = os.environ.get(RUNTIME_ROOT_ENV_VAR)
        if env_root:
            return Path(env_root)
        return Path(self.corpus_root)

    def resolve_artifact_path(
        self, artifact_path: str, runtime_root: Path | str | None = None
    ) -> Path:
        if is_absolute_path_string(artifact_path):
            raise ValueError(f"catalog artifact paths must be relative, got {artifact_path!r}")
        return self.runtime_corpus_root(runtime_root) / Path(artifact_path)

    def topology_summaries(self) -> list[TopologySummary]:
        by_topology: dict[tuple[str, int, int, int], list[VariantRecord]] = {}
        for variant in self.variants:
            params = variant.parameters
            key = (params.case_id, params.node_count, params.requested_max_nodes, params.seed)
            by_topology.setdefault(key, []).append(variant)

        summaries: list[TopologySummary] = []
        for (case_id, node_count, requested_max_nodes, seed), variants in sorted(by_topology.items()):
            summaries.append(
                TopologySummary(
                    topology_id=f"{case_id}__n{node_count}__max{requested_max_nodes}__s{seed}",
                    case_id=case_id,
                    node_count=node_count,
                    seed=seed,
                    requested_max_nodes=requested_max_nodes,
                    available_knn_k=sorted({variant.parameters.knn_k for variant in variants}),
                    available_kmeans_cluster_counts=sorted(
                        {variant.parameters.kmeans_cluster_count for variant in variants}
                    ),
                )
            )
        return summaries

    def cluster_summaries(self) -> list[ClusterSummary]:
        return [
            ClusterSummary(
                variant_id=variant.variant_id,
                case_id=variant.case_id,
                kmeans_cluster_count=variant.parameters.kmeans_cluster_count,
                kmeans_seed=variant.kmeans_seed,
                n_nodes=variant.parameters.node_count,
                source_module_metrics_file=variant.paths.module_metrics_file,
            )
            for variant in self.variants
        ]

    def to_json(self) -> str:
        return deterministic_json(model_to_data(self))


class CatalogContractBundle(CatalogModel):
    """Schema-only bundle that keeps all public contracts in one JSON Schema artifact."""

    catalog: Catalog = Field(..., description="Top-level catalog contract.")
    variant_record: VariantRecord = Field(..., description="VariantRecord contract.")
    comparison_request: ComparisonRequest = Field(..., description="ComparisonRequest contract.")
    comparison_result: ComparisonResult = Field(..., description="ComparisonResult contract.")
    topology_summary: TopologySummary = Field(..., description="TopologySummary contract.")
    cluster_summary: ClusterSummary = Field(..., description="ClusterSummary contract.")


# Backward-compatible API names from the initial implementation.
DatasetCatalog = Catalog
GraphVariant = VariantRecord
MatchedComparison = ComparisonResult


def scan_graph_corpus(
    corpus_root: Path,
    *,
    serialized_corpus_root: str | None = None,
) -> Catalog:
    root = corpus_root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")
    variants = sorted(_scan_variants(root), key=variant_sort_key)
    seen: dict[str, VariantRecord] = {}
    for variant in variants:
        existing = seen.get(variant.variant_id)
        if existing is not None:
            raise DuplicateVariantError(
                f"Duplicate variant_id {variant.variant_id!r} for "
                f"{existing.paths.case_dir!r} and {variant.paths.case_dir!r}"
            )
        seen[variant.variant_id] = variant
    return Catalog(
        corpus_root=serialized_corpus_root or portable_corpus_root(corpus_root),
        variants=variants,
    )


def write_catalog(catalog: Catalog, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(catalog.to_json(), encoding="utf-8")
    return output_path


def load_catalog(path: Path, *, runtime_root: Path | str | None = None) -> Catalog:
    text = path.read_text(encoding="utf-8")
    payload = parse_catalog_payload(text, path)
    check_schema_version(payload.get("schema_version"), path)
    if hasattr(Catalog, "model_validate"):
        catalog = Catalog.model_validate(payload)
    else:
        catalog = Catalog.parse_obj(payload)
    return catalog.with_runtime_root(runtime_root)


def generate_catalog_schema() -> dict[str, Any]:
    if hasattr(CatalogContractBundle, "model_json_schema"):
        schema = CatalogContractBundle.model_json_schema(ref_template="#/$defs/{model}")
    else:
        schema = CatalogContractBundle.schema(ref_template="#/definitions/{model}")
    return sort_json_value(schema)


def write_catalog_schema(output_path: Path) -> Path:
    output_path.write_text(deterministic_json(generate_catalog_schema()), encoding="utf-8")
    return output_path


def build_demo_catalog(catalog: Catalog) -> Catalog:
    desired_keys = [
        (case_id, 0, 20, 16)
        for case_id in DEMO_COMPARISON_CASE_IDS
    ]
    desired_keys.append(("UPENN-GBM-00013_11", 0, 40, 16))
    selected: list[VariantRecord] = []
    seen_ids: set[str] = set()
    for case_id, seed, knn_k, cluster_count in desired_keys:
        matches = [
            variant
            for variant in catalog.variants
            if variant.case_id == case_id
            and variant.parameters.seed == seed
            and variant.parameters.knn_k == knn_k
            and variant.parameters.kmeans_cluster_count == cluster_count
        ]
        if not matches:
            continue
        variant = sorted(matches, key=variant_sort_key)[0]
        if variant.variant_id not in seen_ids:
            selected.append(variant)
            seen_ids.add(variant.variant_id)
    return Catalog(corpus_root=catalog.corpus_root, variants=selected)


def write_demo_catalog(catalog: Catalog, output_path: Path) -> Path:
    return write_catalog(build_demo_catalog(catalog), output_path)


def _scan_variants(root: Path) -> Iterable[VariantRecord]:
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
) -> VariantRecord:
    parameters = ExperimentalParameters(
        case_id=case_id,
        node_count=node_count,
        requested_max_nodes=requested_max_nodes,
        seed=seed,
        knn_k=knn_k,
        kmeans_cluster_count=kmeans_cluster_count,
    )
    variant_id = format_variant_id(parameters)
    return VariantRecord(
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


def parse_catalog_payload(text: str, source: Path) -> dict[str, Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UnsupportedSchemaVersionError(f"{source} is not valid catalog JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise UnsupportedSchemaVersionError(f"{source} must contain a catalog JSON object")
    return payload


def check_schema_version(value: Any, source: Path) -> None:
    if not isinstance(value, str):
        raise UnsupportedSchemaVersionError(
            f"{source} schema_version must be a string such as {CATALOG_SCHEMA_VERSION!r}"
        )
    major = value.split(".", 1)[0]
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise UnsupportedSchemaVersionError(
            f"{source} schema_version {value!r} is unsupported; "
            f"supported major version is {SUPPORTED_SCHEMA_MAJOR!r}"
        )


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


def relative_path(root: Path, path: Path | None) -> str:
    if path is None:
        raise ValueError("path must not be None")
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        candidate = normalize_portable_path(str(path))
        if is_absolute_path_string(candidate):
            raise ValueError(f"path is outside catalog root and cannot be serialized: {path}")
        return candidate


def portable_corpus_root(corpus_root: Path) -> str:
    candidate = normalize_portable_path(str(corpus_root))
    if not is_absolute_path_string(candidate):
        return candidate or "."
    try:
        return normalize_portable_path(str(corpus_root.resolve().relative_to(Path.cwd().resolve())))
    except ValueError:
        return corpus_root.name


def normalize_portable_path(value: str) -> str:
    return value.replace("\\", "/")


def is_absolute_path_string(value: str) -> bool:
    return Path(value).is_absolute() or bool(WINDOWS_DRIVE_RE.match(value))


def variant_sort_key(variant: VariantRecord) -> tuple[str, int, int, int, int, str]:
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
    left: VariantRecord, right: VariantRecord, *, excluding: str
) -> dict[str, tuple[int | str, int | str]]:
    left_params = left.parameter_map()
    right_params = right.parameter_map()
    return {
        name: (left_params[name], right_params[name])
        for name in sorted(EXPERIMENTAL_PARAMETERS)
        if name != excluding and left_params[name] != right_params[name]
    }


def common_fixed_parameters(
    left: VariantRecord, right: VariantRecord, *, excluding: str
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


def copy_model(model: Catalog) -> Catalog:
    if hasattr(model, "model_copy"):
        return model.model_copy()
    return model.copy()


def deterministic_json(payload: Any) -> str:
    return json.dumps(sort_json_value(payload), indent=2, sort_keys=True) + "\n"


def sort_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sort_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [sort_json_value(item) for item in value]
    return value
