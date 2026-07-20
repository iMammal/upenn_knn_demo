#!/usr/bin/env python3
"""Run the constrained DeepCytoCave planner against a live localhost CytoCave server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exporters.deepcytocave.catalog import load_catalog
from exporters.deepcytocave.planner import (
    ApprovedRestClient,
    PlanApprovalError,
    execute_validated_plan,
    primary_gold_plan,
    replay_plan,
    validate_plan,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("catalog.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("planner_runs/live_primary"))
    parser.add_argument("--base-url", default=None, help="Defaults to CYTOCAVE_BASE_URL or http://localhost:3273.")
    parser.add_argument("--approve", action="store_true", help="Approve execution after printing the validated plan.")
    parser.add_argument("--skip-replay", action="store_true", help="Do not replay the saved plan after execution.")
    parser.add_argument(
        "--replay-only",
        type=Path,
        default=None,
        help="Replay an existing plan.json without generating or contacting an LLM.",
    )
    return parser.parse_args()


def require_approval(already_approved: bool) -> None:
    if already_approved:
        return
    answer = input("Execute this validated plan against live CytoCave? Type 'approve' to continue: ")
    if answer.strip() != "approve":
        raise PlanApprovalError("execution was not approved")


def main() -> int:
    args = parse_args()
    catalog = load_catalog(args.catalog)
    client = ApprovedRestClient(args.base_url)

    print("Preflight: GET /session/state")
    state = client.call("GET", "/session/state", {})
    print(f"CytoCave reachable; revision={state.get('revision')!r}")

    if args.replay_only:
        require_approval(args.approve)
        metrics = replay_plan(
            args.replay_only,
            catalog,
            client=client,
            run_dir=args.run_dir,
            approved=True,
        )
        print(f"Replay complete: {metrics}")
        print(f"Artifacts: {args.run_dir}")
        return 0

    plan = primary_gold_plan(
        catalog,
        export_path=(args.run_dir / "session_export.json").as_posix(),
    )
    validated = validate_plan(plan, catalog)
    print("Resolved variants:")
    print(f"  left:  {validated.comparison.left_variant.variant_id}")
    print(f"  right: {validated.comparison.right_variant.variant_id}")
    print("Controlled comparison:")
    print(f"  differing_parameter: {validated.comparison.differing_parameter}")
    print(f"  fixed_parameters: {validated.comparison.fixed_parameters}")
    print("Validated plan JSON:")
    print(validated.plan.to_json())

    require_approval(args.approve)
    metrics = execute_validated_plan(
        validated,
        client=client,
        run_dir=args.run_dir,
        approved=True,
    )
    print(f"Execution complete: {metrics}")
    print(f"Artifacts: {args.run_dir}")

    if not args.skip_replay:
        replay_dir = args.run_dir.with_name(f"{args.run_dir.name}_replay")
        replay_metrics = replay_plan(
            args.run_dir / "plan.json",
            catalog,
            client=client,
            run_dir=replay_dir,
            approved=True,
        )
        print(f"Replay complete: {replay_metrics}")
        print(f"Replay artifacts: {replay_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
