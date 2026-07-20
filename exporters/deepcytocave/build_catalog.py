#!/usr/bin/env python3
"""Build a deterministic catalog.json for UPENN-GBM graph runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exporters.deepcytocave.catalog import scan_graph_corpus, write_catalog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory containing precomputed UPENN-GBM graph runs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("catalog.json"),
        help="Path for the generated catalog JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog = scan_graph_corpus(args.corpus_root)
    write_catalog(catalog, args.output)
    print(f"Wrote {args.output} with {len(catalog.variants)} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
