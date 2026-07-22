from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.repository_paths import (  # noqa: E402
    default_cytocave_export_root,
    discover_cytocave_index_files,
    find_repository_root,
    require_cytocave_export_root,
)


def test_repository_root_discovery_from_root_notebooks_and_nested_tmp(tmp_path: Path) -> None:
    nested = REPO_ROOT / "notebooks" / "nested_for_root_test"
    nested.mkdir(exist_ok=True)
    try:
        assert find_repository_root(REPO_ROOT) == REPO_ROOT
        assert find_repository_root(REPO_ROOT / "notebooks") == REPO_ROOT
        assert find_repository_root(nested) == REPO_ROOT
    finally:
        nested.rmdir()


def test_default_export_root_resolves_under_repository_root() -> None:
    export_root = default_cytocave_export_root(REPO_ROOT)

    assert export_root == REPO_ROOT / "deepcytocave_exports"
    assert export_root != REPO_ROOT / "notebooks" / "deepcytocave_exports"


def test_export_root_requires_index_files(tmp_path: Path) -> None:
    export_root = tmp_path / "deepcytocave_exports"
    export_root.mkdir()

    with pytest.raises(FileNotFoundError, match="index.txt"):
        require_cytocave_export_root(export_root)

    index_dir = export_root / "demo_export" / "data" / "DEMO"
    index_dir.mkdir(parents=True)
    index_path = index_dir / "index.txt"
    index_path.write_text("subjectID,network,topology\n", encoding="utf-8")

    assert require_cytocave_export_root(export_root) == export_root.resolve()
    assert discover_cytocave_index_files(export_root) == [index_path.resolve()]
