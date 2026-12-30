"""Survival metrics and patient-level validation evaluation."""
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.utils import load_config

AUC_TIME_HORIZONS = list(load_config().get("auc_time_horizons", [30, 180]))

def compute_tdauc(
    train_times:   np.ndarray,
    train_events:  np.ndarray,
    val_times:     np.ndarray,
    val_events:    np.ndarray,
    val_risks:     np.ndarray,
    time_horizons: list = AUC_TIME_HORIZONS,
) -> dict:
    """
    Compute time-dependent AUC at specified horizons with robust filtering.

    ROOT CAUSE OF THE nan WARNINGS IN THE PREVIOUS CODE:
        sksurv.cumulative_dynamic_auc() raises an exception if any requested
        horizon >= the largest observed EVENT time in the validation set.
        Fix: filter horizons to be strictly inside (t_min_val, t_max_event_val).
        Horizons outside this range are silently skipped — no nans, no warnings.

    Args:
        train_times   : (N_train,) observed times — needed for IPCW correction
        train_events  : (N_train,) event flags 0/1
        val_times     : (N_val,)   observed times
        val_events    : (N_val,)   event flags
        val_risks     : (N_val,)   model log-risk scores
        time_horizons : Candidate days (default: AUC_TIME_HORIZONS = [30, 180])

    Returns:
        dict {horizon_days: auc_value} for computable horizons only.
        Empty dict if no valid horizons or computation fails.
    """
    from sksurv.util import Surv
    from sksurv.metrics import cumulative_dynamic_auc

    if val_events.sum() == 0:
        return {}

    train_surv = Surv.from_arrays(train_events.astype(bool), train_times)
    val_surv   = Surv.from_arrays(val_events.astype(bool),   val_times)

    # sksurv requires: t_min_val < horizon < t_max_event_val  (strict)
    t_min_val       = val_times.min()
    t_max_event_val = val_times[val_events == 1].max()

    valid_horizons = [t for t in time_horizons if t_min_val < t < t_max_event_val]

    if not valid_horizons:
        return {}   # No valid horizons — skip silently, no warning printed

    try:
        auc, _ = cumulative_dynamic_auc(train_surv, val_surv, val_risks, valid_horizons)
        return {t: float(a) for t, a in zip(valid_horizons, auc)}
    except Exception:
        return {}


def compute_ibs(
    train_times:  np.ndarray,
    train_events: np.ndarray,
    val_times:    np.ndarray,
    val_events:   np.ndarray,
    val_risks:    np.ndarray,
) -> float:
    """
    Integrated Brier Score — measures calibration quality.

    Lower = better. Null model (constant prediction) gives IBS ~0.25.
    A model with IBS < 0.25 is better-calibrated than random.

    ROOT CAUSE OF THE nan WARNINGS IN THE PREVIOUS CODE:
        integrated_brier_score() fails when integration range extends beyond
        the largest observed event time. Fix: clamp t_max to t_max_event - 1.

    Args:
        train_times, train_events : Training set survival data (for IPCW)
        val_times, val_events     : Validation set survival data
        val_risks                 : Model log-risk scores for val patients

    Returns:
        Float IBS value, or float("nan") if not computable.
    """
    from sksurv.util import Surv
    from sksurv.metrics import integrated_brier_score

    if val_events.sum() == 0:
        return float("nan")

    train_surv = Surv.from_arrays(train_events.astype(bool), train_times)
    val_surv   = Surv.from_arrays(val_events.astype(bool),   val_times)

    # Clamp safely inside observed event time range
    t_min = val_times.min() + 1
    t_max = val_times[val_events == 1].max() - 1

    if t_min >= t_max:
        return float("nan")

    times = np.linspace(t_min, t_max, 50)

    try:
        # Approximate S(t) for IBS monitoring (not used at inference)
        base_surv = np.exp(-np.exp(val_risks - val_risks.mean()))
        survs     = np.stack([base_surv ** (t / t_max) for t in times], axis=1)
        survs     = np.clip(survs, 1e-6, 1 - 1e-6)
        return float(integrated_brier_score(train_surv, val_surv, survs, times))
    except Exception:
        return float("nan")


def validate(
    model:        torch.nn.Module,
    loader:       DataLoader,
    device:       torch.device,
    train_times:  np.ndarray = None,
    train_events: np.ndarray = None,
) -> dict:
    """
    Evaluate model on a DataLoader. Returns C-index, td-AUC, and IBS.

    Metrics:
        c_index : Probability of correctly ranking two random patients.
                  0.5 = random, 1.0 = perfect, higher is better.
        td_auc  : dict {days: auc}. Only horizons within observed event
                  range are included — no nans, no warnings.
        ibs     : Integrated Brier Score. Lower is better (~0.25 = null model).

    Args:
        model, loader, device : Standard eval setup
        train_times, train_events : Required for td-AUC/IBS IPCW correction

    Returns:
        dict with keys "c_index", "td_auc", "ibs"
    """
    model.eval()
    all_risk, all_time, all_event = [], [], []

    for x, seq_mask,clinical_feat, time, event in loader:
        x    = x.to(device)
        seq_mask=seq_mask.to(device)
        clinical_feat=clinical_feat.to(device)
        risk = model(x, seq_mask,clinical_feat).squeeze(1)
        all_risk.extend(risk.cpu().numpy().tolist())
        all_time.extend(time.numpy().tolist())
        all_event.extend(event.numpy().tolist())

    risks  = np.array(all_risk)
    times  = np.array(all_time)
    events = np.array(all_event)

    try:
        from lifelines.utils import concordance_index
        # Negate risk: lifelines concordance_index expects higher=better outcome
        c_idx = concordance_index(times, -risks, events)
    except Exception:
        c_idx = float("nan")

    metrics = {"c_index": c_idx}

    if train_times is not None and train_events is not None:
        metrics["td_auc"] = compute_tdauc(train_times, train_events, times, events, risks)
        metrics["ibs"]    = compute_ibs(train_times, train_events, times, events, risks)

    return metrics
