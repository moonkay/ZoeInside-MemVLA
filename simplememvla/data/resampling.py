"""Frozen training-only resampling; evaluation datasets are never wrapped here."""
from pathlib import Path

import numpy as np
from torch.utils.data import Subset


def load_static_subset(dataset, anchor_path: str, index_path: str) -> Subset:
    """Apply positions in the execution-anchor dataset, not raw LeRobot row IDs."""
    anchors = np.load(Path(anchor_path), allow_pickle=False)
    indices = np.load(Path(index_path), mmap_mode='r', allow_pickle=False)
    actual = np.asarray(dataset._anchor_indices)
    if anchors.ndim != 1 or not np.array_equal(actual, anchors):
        raise ValueError('Dataset anchor ordering differs from the frozen sampling source')
    if len(dataset) != len(anchors):
        raise ValueError('Dataset length does not match the frozen anchor count')
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('Sample indices must be a one-dimensional integer array')
    if not len(indices) or indices.min() < 0 or indices.max() >= len(dataset):
        raise ValueError('Sample indices are empty or outside the anchor dataset')
    return Subset(dataset, indices)
