"""Fit one neural model in an outer fold, selecting epochs on an inner split."""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .model import TimeAwareCox
from .survival import cox_loss


def _batch(data, indices, device):
    return [torch.as_tensor(np.asarray(data[key])[indices], dtype=torch.float32, device=device)
            for key in ("img", "gaps", "tab", "time", "event")]


def fit(data, train_indices, cfg, device, seed, **model_options):
    torch.manual_seed(seed)
    events = np.asarray(data["event"])[train_indices].astype(int)
    fit_indices, stop_indices = train_test_split(
        train_indices, test_size=float(cfg.get("early_stop_fraction", 0.15)),
        random_state=seed, stratify=events,
    )
    *x_fit, t_fit, e_fit = _batch(data, fit_indices, device)
    *x_stop, t_stop, e_stop = _batch(data, stop_indices, device)
    model = TimeAwareCox(data["tab"].shape[1], data["img"].shape[-1],
                         hidden=int(cfg.get("hidden_dim", 32)), **model_options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    best_loss, best_state, waiting = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(int(cfg["epochs"])):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        cox_loss(model(*x_fit), t_fit, e_fit).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(cox_loss(model(*x_stop), t_stop, e_stop).item())
        if validation_loss < best_loss:
            best_loss, best_state, waiting = validation_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waiting += 1
            if waiting >= int(cfg["patience"]):
                break
    model.load_state_dict(best_state)
    return model.eval()


@torch.inference_mode()
def predict(model, data, indices, device):
    *inputs, _, _ = _batch(data, indices, device)
    return model(*inputs).cpu().numpy().astype(float)
