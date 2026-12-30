"""Configuration, reproducibility, scheduling, and checkpoint utilities."""
import math
import os
import random
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with Path(path).open("r", encoding="utf8") as handle:
        return yaml.safe_load(handle)

SEED = int(load_config().get("seed", 42))

def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for full reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_scheduler(optimizer, warmup_epochs: int, total_epochs: int, eta_min: float = 1e-6):
    """
    LambdaLR scheduler with linear warmup followed by cosine annealing.

    Epochs 1 ... warmup_epochs : LR ramps from LR/10 up to LR linearly.
    Epochs warmup+1 ... total  : LR follows cosine curve down to eta_min.

    Why warmup?
        In the first few epochs the model has random weights and gradients
        are noisy. A large LR at this stage can push weights into bad basins.
        Warmup lets the optimizer take small, stable steps initially.

    Args:
        optimizer     : AdamW optimizer instance
        warmup_epochs : Number of warmup epochs (WARMUP_EPOCHS = 3)
        total_epochs  : Total planned training epochs (EPOCHS = 50)
        eta_min       : Minimum LR at end of cosine decay

    Returns:
        torch.optim.lr_scheduler.LambdaLR
    """
    def lr_lambda(epoch):
        # LambdaLR passes 0-indexed epoch
        if epoch < warmup_epochs:
            return 0.1 + 0.9 * epoch / max(warmup_epochs - 1, 1)
        else:
            progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
            cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_frac = eta_min / LEARNING_RATE
            return min_frac + (1.0 - min_frac) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    model:     torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch:     int,
    c_index:   float,
    path:      Path,
) -> None:
    """Save model + optimizer state, epoch, and C-index to a .pt checkpoint file."""
    os.makedirs(path.parent, exist_ok=True)
    torch.save(
        {"epoch": epoch, "c_index": c_index,
         "model": model.state_dict(), "optimizer": optimizer.state_dict()},
        path,
    )
    print(f"  ✔ Checkpoint saved -> {path}  (C-index: {c_index:.4f})")
