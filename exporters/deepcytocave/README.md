# DeepCytoCave Exporter

This adapter exports UPENN-GBM graph runs into the dataset-folder ingest path
documented in `docs/DEEP_CYTOCAVE_INGEST_CONTRACT.md`.

Example:

```bash
python exporters/deepcytocave/export_deepcytocave_case.py \
  --run-dir outputs/UPENN-GBM-00375_11_n64000_s0_k20_cuda \
  --cluster-file modules_kmeans_c64_s0.csv \
  --edge-file edges_k20.csv \
  --edge-mode top_per_node \
  --top-edges 5 \
  --dataset-name UPENN_GBM \
  --subject-id UPENN-GBM-00375_11 \
  --lut-name upenn_gbm \
  --out-dir deepcytocave_exports/UPENN_GBM \
  --append-dataset \
  --label-mode global
```

The export layout is:

```text
deepcytocave_exports/UPENN_GBM/
  data/
    UPENN_GBM/
      index.txt
      <subject>_edges.csv
      <subject>_topology.csv
      <subject>_metadata.json
      <subject>_cluster_summary.csv
    LookupTable_upenn_gbm.csv
```

`--append-dataset` makes `index.txt` behave like a merge keyed by `subjectID`
instead of a full overwrite. Existing subject rows are updated in place and new
subjects are appended.

`--label-mode` controls how topology labels are written:

- `local`: the historical `1..N` sampled-node labels. This is the default.
- `global`: allocates a persistent label namespace per `subjectID`/`run_id`
  and writes global labels into the topology. The merged LUT gains
  `subject_id`, `run_id`, and `local_label` columns, and the dataset root gets
  a `label_namespace.json` file.
- `atlas`: keeps the shared `1..N` labels but only merges LUT rows when the
  full row content matches exactly. This is useful when multiple runs truly
  share the same atlas label space.

`--run-id` is optional. If omitted, the exporter infers a run key from the run
folder name and cluster file name, for example `n64000_s0_k20_c64`.

The topology file uses DeepCytoCave's manually interpreted header pattern:

```csv
label,MRI,,,UPENNModuleClustering
```

Topology labels are written as `1..N`. Edge endpoints are zero-based topology
row indices. K-means module labels are remapped from upstream zero-based labels
to positive contiguous IDs `1..K`.

Supported edge modes:

- `full`: export all finite positive non-self edges.
- `top_per_node`: keep the highest-weight `--top-edges` outgoing edges per
  source node before symmetrizing.
- `weight_percentile`: keep edges with weight at or above
  `--weight-percentile`.
- `intra_cluster_only`: keep only edges whose source and target share the same
  remapped module.

For undirected visualization, the exporter writes symmetric edge pairs. The CSV
edge file is headerless and contains exactly `source,target,weight`.

Validate an export with:

```bash
python exporters/deepcytocave/validate_deepcytocave_export.py \
  --export-dir deepcytocave_exports/UPENN_GBM \
  --dataset-name UPENN_GBM \
  --lut-name upenn_gbm
```

`--write-sparse-json` additionally writes a mathjs `SparseMatrix.toJSON()` shape
and points `index.txt` to the JSON network file. The headerless CSV edge triples
are still written for inspection and fallback.

## Dataset Catalog and Controlled Comparisons

Build a deterministic catalog for the precomputed graph corpus:

```bash
python exporters/deepcytocave/build_catalog.py \
  --corpus-root outputs \
  --output catalog.json
```

Use the catalog API for controlled scientific comparisons:

```python
from pathlib import Path

from exporters.deepcytocave.catalog import load_catalog

catalog = load_catalog(Path("catalog.json"))
catalog.list_cases()
catalog.list_variants("UPENN-GBM-00013_11")

comparison = catalog.find_matched_comparison(
    "UPENN-GBM-00013_11",
    "knn_k",
    20,
    40,
    {
        "node_count": 21760,
        "requested_max_nodes": 64000,
        "seed": 0,
        "kmeans_cluster_count": 16,
    },
)
```

The catalog treats case ID, actual node count, requested sample cap, random
seed, KNN `k`, and KMeans cluster count as distinct experimental variables.
Controlled KNN comparisons hold case, node count/sample, seed, and KMeans
cluster count constant. Confounded comparisons raise typed errors unless
`allow_confounded=True` is passed explicitly. KMeans cluster assignments are
recorded as KMeans partitions for visualization; they are not graph
communities or graph modules.

## Constrained Planner Live CytoCave Integration

The planner keeps the public plan actions stable, but maps them to the live
CytoCave contract explicitly:

- `select_variants`: local catalog resolution and controlled-comparison validation only.
- `set_side_by_side_view`: `POST /variants/compare`.
- `summarize_topology_differences`: local Python comparison from catalog-resolved topology/LUT CSV files.
- `export_session`: `GET /session/state`, then `POST /export/session`.

The default live base URL is `http://localhost:3273`. Override it only with
`CYTOCAVE_BASE_URL` or `--base-url`; the client accepts localhost/127.0.0.1
URLs only and rejects embedded credentials, arbitrary paths, and unapproved
endpoint names.

Confirm the separate CytoCave server is reachable:

```powershell
Invoke-RestMethod http://localhost:3273/session/state
```

Run non-live unit and HTTP contract tests:

```powershell
python -m pytest tests -q
```

Run the opt-in live smoke test:

```powershell
$env:CYTOCAVE_LIVE_TESTS = "1"
python -m pytest tests/test_deepcytocave_live.py::test_live_cytocave_smoke_primary_workflow -q
```

Execute the primary live demo with explicit command-line approval:

```powershell
python scripts/run_deepcytocave_live_demo.py --approve --run-dir planner_runs/live_primary
```

Replay a saved validated plan without contacting an LLM:

```powershell
python scripts/run_deepcytocave_live_demo.py `
  --approve `
  --replay-only planner_runs/live_primary/plan.json `
  --run-dir planner_runs/live_primary_replay
```

Planner-side artifacts are written under the requested run directory:

- `plan.json`
- `run_log.jsonl`
- `comparison.csv`
- `comparison.json`
- `cytocave_export.json`
- `session_export.json` for backward-compatible summary metadata

CytoCave owns live visualization state and chooses its own server-side session
export path. The planner records the returned revision, `fileName`, path, URL,
and response timestamp, but never sends arbitrary filesystem paths to CytoCave.

## Jupyter AI Plan Proposals

`exporters.deepcytocave.jupyter_ai_adapter` is a proposal-only bridge between
Jupyter AI/Ollama and the constrained planner. Jupyter AI owns conversational
model invocation; the adapter builds the existing planner prompt, invokes a
narrow model-provider interface, normalizes raw model text, parses the existing
`Plan` model, and can call the existing `validate_plan` entry point. It never
approves or executes a plan and never calls CytoCave.

The model proposes scientific intent in `comparison_request`: case ID,
differing parameter, left/right values, and fixed experimental parameters.
The catalog resolves the exact `VariantRecord` objects deterministically.
Action parameters should refer to that validated pair with
`comparison_ref="primary_comparison"` and must not invent canonical variant
IDs, filenames, filesystem paths, dataset folders, lookup table IDs, or
CytoCave subject IDs. Legacy plans that include `left_variant_id` and
`right_variant_id` are accepted only when they exactly match the resolved pair;
validation emits a deprecation warning and canonicalizes execution parameters
from catalog records.

The adapter itself uses only the Python standard library for local Ollama HTTP
calls. Install notebook-facing tools separately when needed:

```powershell
pip install jupyter-ai jupyter-ai-magics
```

Local model defaults:

- `DEEPCYTOCAVE_MODEL=ollama:deepseek-r1:8b`
- `OLLAMA_HOST=http://127.0.0.1:11434`
- `DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH=8192`
- `DEEPCYTOCAVE_MODEL_TIMEOUT_SECONDS=60` for normal adapter use; the optional
  local model smoke test defaults to 300 seconds when this variable is unset.

The Ollama request sends the full `Plan` Pydantic schema through structured
output `format`. The textual prompt intentionally uses a compact contract
summary and compact catalog context to avoid duplicating the full schema in the
model context. Reduce `DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH` if local GPU/host
memory is constrained.

Only `localhost` and `127.0.0.1` model hosts are accepted by default; embedded
credentials, URL paths, queries, fragments, and remote hosts are rejected.

Adapter usage:

```python
from exporters.deepcytocave.catalog import load_catalog
from exporters.deepcytocave.jupyter_ai_adapter import JupyterAIPlannerAdapter
from exporters.deepcytocave.planner import PRIMARY_PROMPT

catalog = load_catalog("catalog.json")
comparison = catalog.find_matched_comparison(
    "UPENN-GBM-00013",
    "knn_k",
    20,
    40,
    {
        "node_count": 21760,
        "requested_max_nodes": 64000,
        "seed": 0,
        "kmeans_cluster_count": 16,
    },
)
catalog_context = {
    "case_id": "UPENN-GBM-00013",
    "comparison_ref": "primary_comparison",
    "differing_parameter": comparison.differing_parameter,
    "available_values": {comparison.differing_parameter: [comparison.left_value, comparison.right_value]},
    "fixed_parameters": comparison.fixed_parameters,
}

adapter = JupyterAIPlannerAdapter()
proposal = adapter.generate_proposal(
    PRIMARY_PROMPT,
    catalog=catalog,
    catalog_context=catalog_context,
    session_state={"selected_variant_ids": [], "approved": False},
)
print(proposal.plan.to_json())
print(proposal.validation.metrics)
```

Execution remains a separate, explicit step:

```python
from exporters.deepcytocave.planner import ApprovedRestClient, execute_validated_plan

approved = True  # set only after reviewing proposal.plan
execute_validated_plan(
    proposal.validation,
    client=ApprovedRestClient(),
    run_dir="planner_runs/notebook_primary",
    approved=approved,
)
```

Replay reads the saved `plan.json`, validates again, and does not contact the
model:

```python
from exporters.deepcytocave.planner import ApprovedRestClient, replay_plan

replay_plan(
    "planner_runs/notebook_primary/plan.json",
    catalog,
    client=ApprovedRestClient(),
    run_dir="planner_runs/notebook_primary_replay",
)
```

Run ordinary adapter tests without external services:

```powershell
python -m pytest tests/test_jupyter_ai_adapter.py -q
```

Run the optional local model smoke test:

```powershell
$env:DEEPCYTOCAVE_MODEL_TESTS = "1"
$env:DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH = "8192"
python -m pytest tests/test_jupyter_ai_adapter.py::test_optional_ollama_model_smoke_returns_typed_plan -q
```

The model smoke test contacts Ollama only. It does not execute the plan and does
not contact CytoCave.
