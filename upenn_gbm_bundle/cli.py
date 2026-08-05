from __future__ import annotations

import argparse
from pathlib import Path

from .audit import audit_source
from .build import build_bundle
from .cohort import run_cohort_readiness
from .folds import freeze_folds
from .tree_benchmark import run_tree_benchmark
from .inventory import inventory_source
from .schema import manifest_json_schema
from .validate import validate_bundle
from .common import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UPENN-GBM Patient Bundle tools")
    sub = parser.add_subparsers(dest="command", required=True)

    inventory = sub.add_parser("inventory", help="Create deterministic source inventory")
    inventory.add_argument("--source", required=True, type=Path)
    inventory.add_argument("--output", required=True, type=Path)
    inventory.add_argument("--max-files", type=int)

    build = sub.add_parser("build", help="Build one Patient Bundle")
    build.add_argument("--source", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--patient-id")
    build.add_argument("--timepoint-id")
    build.add_argument("--raw-case-id")
    build.add_argument("--identity-mode", choices=["raw_case_id", "split_verified"], default="raw_case_id")
    build.add_argument("--graph-root", type=Path)
    build.add_argument("--graph-run-dir", type=Path)
    build.add_argument("--edge-file", type=Path)
    build.add_argument("--module-file", type=Path)
    build.add_argument("--similarity-kernel", choices=["none", "inverse_distance", "rbf"], default="none")
    build.add_argument("--similarity-sigma", type=float)
    build.add_argument("--skip-validation", action="store_true")

    validate = sub.add_parser("validate", help="Validate a Patient Bundle")
    validate.add_argument("--bundle", required=True, type=Path)
    validate.add_argument("--output", type=Path)

    audit = sub.add_parser("audit", help="Audit UPENN-GBM source and write reports")
    audit.add_argument("--source", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)
    audit.add_argument("--max-inventory-files", type=int)

    schema = sub.add_parser("schema", help="Write manifest JSON Schema")
    schema.add_argument("--output", required=True, type=Path)

    cohort = sub.add_parser("cohort", help="Build cohort readiness artifacts and canonical bundles")
    cohort.add_argument("--source", required=True, type=Path)
    cohort.add_argument("--output", required=True, type=Path)
    cohort.add_argument("--bundle-output", type=Path)
    cohort.add_argument("--skip-bundles", action="store_true")
    cohort.add_argument("--max-cases", type=int)

    folds = sub.add_parser("freeze-folds", help="Resolve official identity evidence and freeze patient-grouped folds")
    folds.add_argument("--cohort-dir", required=True, type=Path)
    folds.add_argument("--official-tables-dir", required=True, type=Path)
    folds.add_argument("--n-splits", type=int, default=5)
    folds.add_argument("--seed", type=int, default=20260805)

    tree = sub.add_parser("tree-benchmark", help="Run leakage-safe LightGBM ROI-conditioned tree benchmark")
    tree.add_argument("--cohort-dir", required=True, type=Path)
    tree.add_argument("--bundle-dir", required=True, type=Path)
    tree.add_argument("--output", required=True, type=Path)
    tree.add_argument("--seed", type=int, default=20260805)
    tree.add_argument("--max-estimators", type=int, default=200)
    tree.add_argument("--early-stopping-rounds", type=int, default=20)
    tree.add_argument("--tiers", default="T0,T1,T2,T3")
    tree.add_argument("--weighting", choices=["equal_patient", "ordinary_node"], default="equal_patient")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inventory":
        inventory_source(args.source, args.output, max_files=args.max_files)
        print(f"Wrote inventory: {args.output}")
    elif args.command == "build":
        manifest = build_bundle(
            args.source,
            args.output,
            patient_id=args.patient_id,
            timepoint_id=args.timepoint_id,
            raw_case_id=args.raw_case_id,
            identity_mode=args.identity_mode,
            graph_root=args.graph_root,
            graph_run_dir=args.graph_run_dir,
            edge_file=args.edge_file,
            module_file=args.module_file,
            similarity_kernel=args.similarity_kernel,
            similarity_sigma=args.similarity_sigma,
            validate=not args.skip_validation,
        )
        print(f"Wrote bundle: {args.output / manifest['bundle_id']}")
    elif args.command == "validate":
        output = args.output or args.bundle / "validation.json"
        payload = validate_bundle(args.bundle, output_path=output)
        print(f"{payload['status']}: {payload['issue_count']} issues")
    elif args.command == "audit":
        audit_source(args.source, args.output, max_inventory_files=args.max_inventory_files)
        print(f"Wrote audit: {args.output}")
    elif args.command == "schema":
        write_json(args.output, manifest_json_schema())
        print(f"Wrote schema: {args.output}")
    elif args.command == "cohort":
        report = run_cohort_readiness(
            args.source,
            args.output,
            bundle_output=args.bundle_output,
            build_bundles=not args.skip_bundles,
            max_cases=args.max_cases,
        )
        print(
            f"graph_runs={report['graph_runs_found']} canonical_cases={report['canonical_graph_cases']} "
            f"bundles={report['bundles_built']} folds={report['fold_status']['status']}"
        )
    elif args.command == "freeze-folds":
        report = freeze_folds(
            args.cohort_dir,
            args.official_tables_dir,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        print(f"folds={report['status']}")
    elif args.command == "tree-benchmark":
        report = run_tree_benchmark(
            args.cohort_dir,
            args.bundle_dir,
            args.output,
            seed=args.seed,
            max_estimators=args.max_estimators,
            early_stopping_rounds=args.early_stopping_rounds,
            run_tiers=[tier.strip() for tier in args.tiers.split(",") if tier.strip()],
            weighting=args.weighting,
        )
        print(f"prediction_bundle={report['output']}")
    return 0
