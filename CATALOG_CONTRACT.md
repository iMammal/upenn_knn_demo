# DeepCytoCave UPENN-GBM Catalog Contract

This document freezes the interface-free public data contracts for the
DeepCytoCave UPENN-GBM catalog layer. The catalog is a static artifact index and
scientific validation surface. It does not define REST, visualization, planner,
LLM, notebook, or analysis-runtime behavior.

## Schema Version

Current schema version: `0.1`.

Every serialized catalog includes:

```json
{
  "schema_version": "0.1"
}
```

Loaders accept catalog versions with supported major version `0` and reject
unsupported major versions with `UnsupportedSchemaVersionError`.

## Compatibility Policy

- Patch/minor changes within major version `0` may add optional fields.
- Required field removals, semantic changes, or incompatible type changes require
  a new major version.
- Public contract models forbid unexpected fields unless a model explicitly
  documents otherwise, so accidental drift is detected during validation.
- Backward-compatible Python aliases are preserved:
  `DatasetCatalog = Catalog`, `GraphVariant = VariantRecord`, and
  `MatchedComparison = ComparisonResult`.

## Generated Artifacts

- `catalog.json`: full portable catalog generated from `outputs/`.
- `catalog.schema.json`: deterministic JSON Schema for the public contracts.
- `demo/catalog.demo.json`: small portable demo catalog.

## Corpus Root Resolution

Serialized catalogs store `corpus_root` as a portable relative value, normally:

```json
{
  "corpus_root": "outputs"
}
```

Runtime path resolution uses, in priority order:

1. An explicit `runtime_root` passed to `load_catalog(...)` or
   `Catalog.resolve_artifact_path(...)`.
2. The `DEEPCYTOCAVE_CORPUS_ROOT` environment variable.
3. The serialized relative `corpus_root`.

Example:

```python
from pathlib import Path
from exporters.deepcytocave.catalog import load_catalog

catalog = load_catalog(Path("catalog.json"), runtime_root=Path("outputs"))
variant = catalog.describe_variant("UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16")
nodes_path = catalog.resolve_artifact_path(variant.paths.nodes_file)
```

## Relative Path Rules

All artifact paths in `VariantRecord.paths` are relative to `corpus_root`.
Serialized catalogs must not contain drive-letter paths, Unix absolute paths, or
machine-specific project roots. Source corpus files are never modified.

## Canonical Variant ID

Variant IDs are deterministic and encode the controlled experimental variables:

```text
<case_id>__n<node_count>__max<requested_max_nodes>__s<seed>__k<knn_k>__c<kmeans_cluster_count>
```

Example:

```text
UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16
```

## Public Contract Models

### Catalog

- `schema_version: str`: catalog schema version, currently `0.1`.
- `corpus_root: str`: portable relative corpus root, normally `outputs`.
- `variants: list[VariantRecord]`: deterministically sorted variant records.
- `experimental_parameters: list[str]`: variables used for controlled
  comparisons.

### VariantRecord

- `variant_id: str`: canonical variant ID.
- `parameters: ExperimentalParameters`: case ID, actual node count, requested
  max nodes, graph seed, KNN `k`, and KMeans cluster count.
- `paths: SourcePaths`: relative artifact paths.
- `status: str`: source processing status; generated catalogs require `ok`.
- `edge_count: int | None`: edge count from source metadata when present.
- `k_effective: int`: effective KNN k from source metadata.
- `k_requested: int`: requested KNN k from source metadata.
- `kmeans_seed: int`: KMeans seed parsed from cluster filename.
- `cluster_assignment_semantics: str`: always records that KMeans assignments
  are visualization partitions, not graph communities/modules.

### ComparisonRequest

- `case_id: str`: case ID to compare. Base IDs such as `UPENN-GBM-00013` may
  resolve to a unique full ID such as `UPENN-GBM-00013_11`.
- `differing_parameter: str`: the one variable intended to differ.
- `left_value: int | str`: left value of the differing parameter.
- `right_value: int | str`: right value of the differing parameter.
- `fixed_parameters: dict[str, int | str]`: variables that must remain fixed.
- `allow_confounded: bool`: defaults to `false`; when false, confounded
  comparisons are rejected.

### ComparisonResult

- `case_id: str`: resolved case ID.
- `differing_parameter: str`: requested differing variable.
- `left_value: int | str`: matched left value.
- `right_value: int | str`: matched right value.
- `left_variant: VariantRecord`: left matched variant.
- `right_variant: VariantRecord`: right matched variant.
- `fixed_parameters: dict[str, int | str]`: equal variables in the matched pair.
- `confounds: dict[str, tuple[int | str, int | str]]`: empty for controlled
  comparisons.

### TopologySummary

- `topology_id: str`: stable topology or node-set identifier.
- `case_id: str`: resolved case ID.
- `node_count: int`: actual topology node count.
- `seed: int`: graph/node-sampling seed.
- `requested_max_nodes: int`: requested node sampling cap.
- `available_knn_k: list[int]`: KNN k values available for this topology.
- `available_kmeans_cluster_counts: list[int]`: KMeans cluster counts available.
- `coordinate_columns: tuple[str, str, str]`: coordinate columns, default
  `("x", "y", "z")`.
- `cluster_assignment_semantics: str`: KMeans assignments are not graph
  communities/modules.

### ClusterSummary

- `variant_id: str`: owning variant ID.
- `case_id: str`: resolved case ID.
- `kmeans_cluster_count: int`: requested KMeans cluster count.
- `kmeans_seed: int`: KMeans seed.
- `n_nodes: int`: number of clustered nodes.
- `n_modules_nonempty: int | None`: nonempty KMeans clusters when reported.
- `module_size_min: int | None`: minimum KMeans cluster size when reported.
- `module_size_max: int | None`: maximum KMeans cluster size when reported.
- `module_size_entropy: float | None`: cluster-size entropy when reported.
- `source_module_metrics_file: str | None`: relative module metrics path.
- `cluster_assignment_semantics: str`: KMeans assignments are not graph
  communities/modules.

## Controlled Comparison Rules

KNN `k`, random seed, actual node count/sample, requested sample cap, KMeans
cluster count, and case ID are distinct experimental variables. A controlled
KNN k comparison must hold case, node count/sample, requested sample cap, seed,
and KMeans cluster count constant. Confounded comparisons raise
`ConfoundedComparisonError` unless `allow_confounded=True` is set explicitly.

Example:

```python
from pathlib import Path
from exporters.deepcytocave.catalog import ComparisonRequest, load_catalog

catalog = load_catalog(Path("catalog.json"))
comparison = catalog.find_matched_comparison_request(
    ComparisonRequest(
        case_id="UPENN-GBM-00013",
        differing_parameter="knn_k",
        left_value=20,
        right_value=40,
        fixed_parameters={
            "node_count": 21760,
            "requested_max_nodes": 64000,
            "seed": 0,
            "kmeans_cluster_count": 16,
        },
    )
)
assert comparison.confounds == {}
```

## CLI Commands

Generate all public artifacts:

```bash
python exporters/deepcytocave/build_catalog.py \
  --corpus-root outputs \
  --output catalog.json \
  --schema-output catalog.schema.json \
  --demo-output demo/catalog.demo.json
```

Generate only the full catalog:

```bash
python exporters/deepcytocave/build_catalog.py \
  --corpus-root outputs \
  --output catalog.json
```
