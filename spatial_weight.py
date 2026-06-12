"""
Spatial weight utilities for EEG channel graphs.
Builds inverse-distance weights from DSI24 channel labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


_DSI24_ALIAS = {
    # Legacy 10-20 names mapped to modern equivalents
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def load_dsi24_labels(mat_path: str | Path) -> List[str]:
    """
    Load DSI24 channel labels from a .mat file.
    The file is expected to contain a 'locs' cell array of label strings.
    """
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"DSI24 locs file not found: {mat_path}")

    try:
        from mat4py import loadmat  # lightweight for simple cell arrays
        data = loadmat(str(mat_path))
        labels = data.get("locs", [])
    except Exception:
        # Fallback to scipy if mat4py fails
        import scipy.io as sio
        data = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        labels = data.get("locs", [])

    if labels is None or len(labels) == 0:
        raise ValueError(f"No 'locs' labels found in: {mat_path}")

    return [str(x) for x in labels]


def _get_positions_from_montage(labels: List[str]) -> np.ndarray:
    """
    Resolve channel positions using MNE standard montage.
    Returns array of shape [N, 3].
    """
    import mne

    montage = mne.channels.make_standard_montage("standard_1020")
    pos = montage.get_positions()["ch_pos"]

    coords = []
    missing = []
    for lab in labels:
        key = lab
        if key not in pos and lab in _DSI24_ALIAS:
            key = _DSI24_ALIAS[lab]
        if key not in pos:
            missing.append(lab)
            continue
        coords.append(pos[key])

    if missing:
        raise ValueError(f"Missing channel positions for: {missing}")

    return np.asarray(coords, dtype=np.float32)


def build_spatial_weight_matrix(
    locs_mat: str | Path,
    eps: float = 1e-3,
    normalize: bool = True,
) -> np.ndarray:
    """
    Build inverse-distance spatial weight matrix [N, N].
    Weight = 1 / (dist + eps); diagonal set to 1.
    """
    labels = load_dsi24_labels(locs_mat)
    coords = _get_positions_from_montage(labels)

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    w = 1.0 / (dist + eps)
    np.fill_diagonal(w, 1.0)

    if normalize:
        w = w / float(np.max(w))

    return w.astype(np.float32)


def load_or_build_spatial_weight(
    locs_mat: str | Path,
    cache_path: Optional[str | Path] = None,
    eps: float = 1e-3,
    normalize: bool = True,
) -> np.ndarray:
    """
    Load cached spatial weight matrix if available, else build and save.
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            return np.load(cache_path)

    w = build_spatial_weight_matrix(locs_mat, eps=eps, normalize=normalize)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, w)

    return w

