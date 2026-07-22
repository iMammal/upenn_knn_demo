"""Repository-root and DeepCytoCave export path helpers."""

from __future__ import annotations

from pathlib import Path


REPOSITORY_MARKERS = (
    Path("exporters") / "deepcytocave",
    Path("tests"),
    Path("requirements.txt"),
)


def find_repository_root(start: Path | str | None = None) -> Path:
    """Walk upward from start until the upenn_knn_demo repository root is found."""

    current = Path(start) if start is not None else Path.cwd()
    current = current.resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if all((candidate / marker).exists() for marker in REPOSITORY_MARKERS):
            return candidate
    markers = ", ".join(marker.as_posix() for marker in REPOSITORY_MARKERS)
    raise FileNotFoundError(f"Could not find repository root above {current}; expected markers: {markers}")


def default_cytocave_export_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve() / "deepcytocave_exports"


def discover_cytocave_index_files(export_root: Path | str) -> list[Path]:
    root = Path(export_root)
    if not root.exists():
        return []
    return sorted(path.resolve() for path in root.glob("*/data/*/index.txt"))


def require_cytocave_export_root(export_root: Path | str) -> Path:
    root = Path(export_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"DeepCytoCave export root does not exist: {root}")
    index_files = discover_cytocave_index_files(root)
    if not index_files:
        raise FileNotFoundError(f"DeepCytoCave export root contains no */data/*/index.txt files: {root}")
    return root
