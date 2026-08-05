# UPENN-GBM Patient Bundle MVP

This package creates a versioned Patient Bundle for UPENN-GBM graph/MRI data.
It does not train models and does not modify source data.

## CLI

```bash
python -m upenn_gbm_bundle inventory --source projects/betm/mchukhma/UPENN-GBM --output outputs/upenn_gbm_patient_bundle_audit/inventory.json
python -m upenn_gbm_bundle build --source . --patient-id UPENN-GBM-00006 --timepoint-id 11 --output outputs/upenn_gbm_patient_bundles
python -m upenn_gbm_bundle validate --bundle outputs/upenn_gbm_patient_bundles/<bundle_id>
python -m upenn_gbm_bundle audit --source . --output outputs/upenn_gbm_patient_bundle_audit
python -m upenn_gbm_bundle schema --output schemas/upenn_gbm_patient_bundle_manifest.schema.json
python -m upenn_gbm_bundle cohort --source . --output outputs/upenn_gbm_cohort_readiness --bundle-output outputs/upenn_gbm_cohort_bundles
```

Use `--graph-run-dir`, `--edge-file`, or `--module-file` when the automatic
deterministic graph-run selection is not the intended artifact. If no graph run
is specified, the builder prefers the first sorted `s0/k20` run for the selected
case.

The cohort command first writes `graph_run_inventory.csv` and then selects the
canonical MVP graph run per raw case only when all of these are true:

- source status is `ok`;
- requested node cap is `64000`;
- graph seed is `0`;
- KNN `k` is `20`;
- backend token is `cuda`;
- `nodes.csv`, `edges_k20.csv`, and `modules_kmeans_c16_s0.csv` exist.

All graph candidates remain in the inventory. Duplicate canonical candidates
are recorded, and the selected one is the lowest source-priority/run path.

## Bundle Layout

Each bundle directory contains:

- `manifest.json`: versioned contract, source references, spatial geometry,
  edge semantics, target-label source, limitations, and unresolved semantics.
- `nodes.parquet`: normalized node table plus all source node columns prefixed
  with `source__`.
- `edges.parquet`: normalized edge table plus all source edge columns prefixed
  with `source__`.
- `patient_metadata.parquet`: one-row patient/timepoint/run summary.
- `provenance.json`: transformation log.
- `validation.json`: structural, spatial, leakage, and reconstructability checks.

## Semantics

For cohort builds, `patient_id` is the complete raw case ID, for example
`UPENN-GBM-00006_11`, because the suffix meaning is not verified from local
authoritative evidence. `candidate_base_patient_id` and
`candidate_timepoint_id` are recorded in audits, but folds are not frozen until
grouping semantics are proven.

Source edge CSVs contain feature-space `distance`. The bundle stores this as
`distance` and aggregates it as `distance_sum`. It does not call this strength.
`similarity_weight` and `similarity_strength` are populated only when an explicit
similarity kernel is requested, such as `--similarity-kernel inverse_distance`.

`seg_label` is preserved as the raw expert segmentation value sampled at each
node voxel. Its clinical meaning is unresolved unless an authoritative label
mapping is supplied.

## Leakage Notes

The existing graph-generation script samples nodes from voxels where the expert
segmentation is positive. That means graph inclusion depends on the expert mask.
Use patient-grouped validation and do not treat this graph construction as
available at inference unless the same mask-derived information is legitimately
available.

KMeans module assignments are feature partitions for visualization. They are not
anatomical modules or graph communities, and downstream modeling must ensure any
learned module features are fitted inside training folds.

The current `gpu_kmeans_modules.py` feature selection excludes `seg_label` but
not `seg_value`, so generated module assignments are quarantined as prohibited
model features for this MVP.

## Spatial Metrics

The MVP audits reconstructability but does not compute Dice or HD95. Dense Dice
and HD95 are meaningful only after predictions can be mapped to aligned dense
3D masks. HD95 must be computed in physical millimeters, not voxel units.
