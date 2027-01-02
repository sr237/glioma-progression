"""Frozen 2D/3D ResNet-18 embeddings and per-patient feature cache."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .cnn3d import load_medicalnet
from .imaging import load_timepoint

ENCODERS = {
    "resnet18_2d": "resnet18-imagenet-v1",
    "medicalnet_resnet18_3d": "resnet18-medicalnet3d-v2",
}


def encoder_name(cfg: dict) -> str:
    name = cfg.get("encoder", "resnet18_2d")
    if name not in ENCODERS:
        raise ValueError(f"encoder must be one of {sorted(ENCODERS)}, got {name!r}")
    return name


def make_backbone(device: str | torch.device, encoder="resnet18_2d", weights_3d=None):
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder: {encoder!r}")
    if encoder == "medicalnet_resnet18_3d":
        if not weights_3d:
            raise ValueError("Set weights_3d to the MedicalNet ResNet-18 checkpoint path")
        return load_medicalnet(weights_3d).eval().requires_grad_(False).to(device)
    try:
        network = resnet18(weights=ResNet18_Weights.DEFAULT)
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained ResNet-18 weights. Check network access or the "
            "torchvision weight cache, then rerun feature extraction. No random-weight "
            "fallback is used."
        ) from exc
    network.fc = torch.nn.Identity()
    return network.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def embed(volume: torch.Tensor, network, device: str | torch.device) -> np.ndarray:
    """Map four modalities to 2048 values using three central axial slices each."""
    middle = volume.shape[-1] // 2
    offsets = (-4, 0, 4)
    indices = [min(max(middle + offset, 0), volume.shape[-1] - 1) for offset in offsets]
    batch = volume[..., indices].permute(0, 3, 1, 2).to(device)
    batch = (batch.clamp(-3, 3) + 3) / 6
    mean = batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    batch = F.interpolate((batch - mean) / std, size=(224, 224), mode="bilinear",
                          align_corners=False)
    return network(batch).reshape(-1).cpu().numpy().astype(np.float32)


@torch.inference_mode()
def embed_3d(volume: torch.Tensor, network, device: str | torch.device) -> np.ndarray:
    """Four z-scored modalities, each encoded as a volume: 4 x 512 = 2048 values."""
    return network(volume.unsqueeze(1).to(device)).reshape(-1).cpu().numpy().astype(np.float32)


def cache_path(cache_dir: Path, patient_id, cfg: dict) -> Path:
    encoder = encoder_name(cfg)
    data_root = Path(cfg["data_root"]).expanduser().resolve()
    weights_hash = "none"
    if encoder == "medicalnet_resnet18_3d":
        weights_path = Path(cfg["weights_3d"]).expanduser()
        digest = hashlib.sha256()
        with weights_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        weights_hash = digest.hexdigest()
    key = (f"{patient_id}|{data_root}|{cfg['landmark_scan']}|{cfg['crop_mm']}|"
           f"{cfg['size']}|{ENCODERS[encoder]}|{weights_hash}")
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.npz"


def patient_arrays(patient_dir: Path, patient_id, scan_days: list[float], network,
                   cfg: dict, device: str | torch.device):
    """Return features, real day gaps and first/landmark/change subregion volumes."""
    cache_dir = Path(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_path(cache_dir, patient_id, cfg)
    if cached.exists():
        with np.load(cached) as data:
            return data["img"].copy(), data["gaps"].copy(), data["volumes"].copy()

    features, volumes = [], []
    k = int(cfg["landmark_scan"])
    encode = embed_3d if encoder_name(cfg) == "medicalnet_resnet18_3d" else embed
    if len(scan_days) != k:
        raise ValueError(f"{patient_id}: expected {k} scan days through landmark, got {len(scan_days)}")
    for index in range(1, k + 1):
        scan_dir = patient_dir / f"Timepoint_{index}"
        if not scan_dir.is_dir():
            raise FileNotFoundError(f"{patient_id}: missing landmark input folder {scan_dir}")
        image, subregion_volumes = load_timepoint(scan_dir, cfg["crop_mm"], cfg["size"])
        features.append(encode(image, network, device))
        volumes.append(subregion_volumes)

    days = np.asarray(scan_days, dtype=np.float32)
    day_differences = np.diff(days, prepend=days[0])
    if not np.isfinite(days).all() or (day_differences < 0).any():
        raise ValueError(f"{patient_id}: scan days must be finite and in scan order")
    gaps = np.log1p(day_differences).astype(np.float32)
    vol = np.stack(volumes)
    elapsed_months = max(float(days[-1] - days[0]) / 30.4375, 1.0)
    baseline = np.concatenate([vol[0], vol[-1], (vol[-1] - vol[0]) / elapsed_months])
    result = (np.stack(features).astype(np.float32), gaps, baseline.astype(np.float32))
    np.savez_compressed(cached, img=result[0], gaps=result[1], volumes=result[2])
    return result
