from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def read_nifti_geometry(path: Path) -> dict[str, Any]:
    try:
        import nibabel as nib
    except ImportError:
        return {
            "path": path.as_posix(),
            "available": False,
            "error": "nibabel_not_installed",
        }
    try:
        image = nib.load(str(path))
        affine = np.asarray(image.affine, dtype=float)
        return {
            "path": path.as_posix(),
            "available": True,
            "shape": [int(value) for value in image.shape[:3]],
            "spacing": [float(value) for value in image.header.get_zooms()[:3]],
            "affine": affine.tolist(),
            "orientation": "".join(nib.aff2axcodes(affine)),
        }
    except Exception as exc:  # pragma: no cover - defensive over malformed source files.
        return {
            "path": path.as_posix(),
            "available": False,
            "error": str(exc),
        }


def voxel_to_world(affine: list[list[float]] | np.ndarray, voxels: np.ndarray) -> np.ndarray:
    matrix = np.asarray(affine, dtype=float)
    ones = np.ones((voxels.shape[0], 1), dtype=float)
    homogeneous = np.hstack([voxels.astype(float), ones])
    return homogeneous @ matrix.T[:, :3]

