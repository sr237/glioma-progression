"""MRI and segmentation loading with a crop fixed in physical millimetres."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

MODALITIES = ("t1n", "t1c", "t2w", "t2f")


def find(folder: Path, key: str) -> Path:
    hits = sorted(p for p in folder.iterdir() if p.is_file() and key.casefold() in p.name.casefold())
    if len(hits) != 1:
        raise FileNotFoundError(
            f"{folder}: expected exactly one file containing {key!r}; found {len(hits)}"
        )
    return hits[0]


def normalise(volume: np.ndarray) -> np.ndarray:
    brain = np.isfinite(volume) & (volume != 0)
    if not brain.any():
        return np.zeros_like(volume, dtype=np.float32)
    mean = float(volume[brain].mean())
    std = float(volume[brain].std())
    if std < 1e-8:
        return np.where(brain, 0.0, 0.0).astype(np.float32)
    out = np.zeros_like(volume, dtype=np.float32)
    out[brain] = (volume[brain] - mean) / std
    return out


def crop_fixed_mm(volume: np.ndarray, centre, spacing, crop_mm: float) -> np.ndarray:
    """Take a centered physical crop, padding outside the image with zeroes."""
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"Expected three positive voxel spacings, got {spacing}")
    if crop_mm <= 0:
        raise ValueError("crop_mm must be positive")
    shape = np.maximum(1, np.ceil(float(crop_mm) / spacing).astype(int))
    centre = np.asarray(centre, dtype=int)
    starts = centre - shape // 2
    ends = starts + shape
    pads = [(max(0, -int(a)), max(0, int(b) - volume.shape[i]))
            for i, (a, b) in enumerate(zip(starts, ends))]
    padded = np.pad(volume, pads, mode="constant")
    starts = starts + np.asarray([left for left, _ in pads])
    slices = tuple(slice(int(a), int(a + n)) for a, n in zip(starts, shape))
    return padded[slices]


def load_timepoint(folder: Path, crop_mm: float, size: int):
    mask_img = nib.load(str(find(folder, "tumormask")))
    mask = np.rint(mask_img.get_fdata()).astype(np.int16)
    if not set(np.unique(mask)).issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"{folder}: tumour mask contains labels outside 0..4")
    spacing = mask_img.header.get_zooms()[:3]
    voxel_ml = float(np.prod(spacing)) / 1000.0
    volumes = np.asarray([(mask == label).sum() * voxel_ml for label in (1, 2, 3, 4)],
                         dtype=np.float32)
    coords = np.argwhere(mask > 0)
    centre = np.rint(coords.mean(axis=0)).astype(int) if len(coords) else np.asarray(mask.shape) // 2

    channels = []
    for modality in MODALITIES:
        image = nib.load(str(find(folder, modality)))
        volume = image.get_fdata(dtype=np.float32)
        if volume.shape != mask.shape or not np.allclose(image.affine, mask_img.affine, atol=1e-3):
            raise ValueError(f"{folder}: {modality} is not voxel-aligned to its tumour mask")
        patch = crop_fixed_mm(normalise(volume), centre, spacing, crop_mm)
        tensor = torch.from_numpy(np.ascontiguousarray(patch))[None, None]
        resized = F.interpolate(tensor, size=(size, size, size), mode="trilinear",
                                align_corners=False)[0, 0]
        channels.append(resized)
    return torch.stack(channels), volumes
