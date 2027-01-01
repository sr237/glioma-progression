"""Cox partial likelihood, training-only Breslow baseline and survival metrics."""

from __future__ import annotations

import numpy as np
import torch
from sksurv.metrics import (concordance_index_censored, cumulative_dynamic_auc,
                            integrated_brier_score)
from sksurv.util import Surv


def cox_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    at_risk = time[None, :] >= time[:, None]
    log_denom = torch.logsumexp(risk[None, :].masked_fill(~at_risk, -torch.inf), dim=1)
    event = event.to(risk.dtype)
    return -((risk - log_denom) * event).sum() / event.sum().clamp(min=1)


def breslow(risk, time, event):
    """Estimate cumulative baseline hazard using training patients only."""
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    centre = float(np.mean(risk))
    relative_risk = np.exp(np.clip(risk - centre, -50, 50))
    event_times = np.unique(time[event])
    increments = [np.sum((time == t) & event) / relative_risk[time >= t].sum()
                  for t in event_times]
    return centre, event_times, np.cumsum(increments, dtype=float)


def survival_at(base, risk, horizons):
    centre, event_times, cumulative_hazard = base
    indices = np.searchsorted(event_times, np.asarray(horizons, dtype=float), side="right") - 1
    hazard = np.where(indices >= 0, cumulative_hazard[np.maximum(indices, 0)], 0.0)
    return np.exp(-np.exp(np.clip(np.asarray(risk) - centre, -50, 50))[:, None] * hazard[None, :])


def metric_dict(train_time, train_event, time, event, risk, predicted_survival, horizons):
    """Metrics for one validation sample and training-fold censoring reference."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    result = {"c_index": float(concordance_index_censored(event, time, risk)[0])}
    train = Surv.from_arrays(np.asarray(train_event, dtype=bool), np.asarray(train_time, dtype=float))
    test = Surv.from_arrays(event, time)
    horizon_indices = [i for i, h in enumerate(horizons)
                       if time.min() <= h < time.max() and h < np.max(train_time)]
    valid_horizons = [float(horizons[i]) for i in horizon_indices]
    if valid_horizons:
        try:
            aucs, _ = cumulative_dynamic_auc(train, test, risk, np.asarray(valid_horizons))
            for horizon, auc in zip(valid_horizons, aucs):
                result[f"auc_{int(horizon)}"] = float(auc)
        except ValueError:
            for horizon in valid_horizons:
                result[f"auc_{int(horizon)}"] = float("nan")
        for index, horizon in zip(horizon_indices, valid_horizons):
            # IPCW Brier uses the same training-fold censoring estimate as AUC.
            try:
                from sksurv.metrics import brier_score
                _, scores = brier_score(train, test, predicted_survival[:, [index]],
                                        np.asarray([horizon]))
                result[f"brier_{int(horizon)}"] = float(scores[0])
            except ValueError:
                result[f"brier_{int(horizon)}"] = float("nan")
        if len(valid_horizons) >= 2:
            try:
                result["ibs"] = float(integrated_brier_score(
                    train, test, predicted_survival[:, horizon_indices],
                    np.asarray(valid_horizons)))
            except ValueError:
                result["ibs"] = float("nan")
        else:
            result["ibs"] = float("nan")
    else:
        result["ibs"] = float("nan")
    return result
