#!/usr/bin/env python3
"""Build a deterministic catalog.json for UPENN-GBM graph runs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exporters.deepcytocave.catalog import (
    RUNTIME_ROOT_ENV_VAR,
    scan_graph_corpus,
    write_catalog,
    write_catalog_schema,
    write_demo_catalog,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=Path(os.environ.get(RUNTIME_ROOT_ENV_VAR, "outputs")),
        help="Root directory containing precomputed UPENN-GBM graph runs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("catalog.json"),
        help="Path for the generated catalog JSON.",
    )
    parser.add_argument(
        "--schema-output",
        type=Path,
        default=None,
        help="Optional path for generated public JSON Schema.",
    )
    parser.add_argument(
        "--demo-output",
        type=Path,
        default=None,
        help="Optional path for a small portable demo catalog.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog = scan_graph_corpus(args.corpus_root)
    write_catalog(catalog, args.output)
    if args.schema_output:
        write_catalog_schema(args.schema_output)
    if args.demo_output:
        write_demo_catalog(catalog, args.demo_output)
    print(f"Wrote {args.output} with {len(catalog.variants)} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
