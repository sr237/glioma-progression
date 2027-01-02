"""Repeated patient-level CV, paired comparisons and OOF patient bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from .clinical import make_encoder
from .survival import breslow, metric_dict, survival_at
from .train import fit, predict

VARIANTS = {
    "clinical_volume_cox": None,
    "tabular_net": {"use_image": False},
    "imaging": {"use_tab": False},
    "combined": {},
    "combined_no_gaps": {"use_gaps": False},
}


def fold_data(arrays, clinical, cfg, train_indices):
    """Fit all clinical and volume transforms on outer-training rows only."""
    encoder = make_encoder(cfg).fit(clinical.iloc[train_indices])
    volume = np.asarray(arrays["volumes"], dtype=np.float32)
    mean = volume[train_indices].mean(axis=0)
    scale = volume[train_indices].std(axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    tabular = np.hstack([encoder.transform(clinical), (volume - mean) / scale]).astype(np.float32)
    return {**arrays, "tab": tabular}


def _score_fold(train_time, train_event, time, event, risk, base, horizons):
    survival = survival_at(base, risk, horizons)
    return metric_dict(train_time, train_event, time, event, risk, survival, horizons)


def _bootstrap_oof(oof, references, horizons, n_bootstrap, seed, fold_results):
    """Cluster-bootstrap patients while retaining each patient's repeated OOF rows.

    Each replicate samples patient IDs with replacement once, then carries all
    of each sampled patient's repeat-specific held-out predictions together.
    Each split uses its original training-only censoring reference. Thus no
    bootstrap sample refits models or uses a held-out patient's outcome to fit
    that split's censoring distribution. Reported intervals are percentile 95%
    intervals over the bootstrap distribution of the equal-fold mean metric.
    """
    rng = np.random.default_rng(seed)
    patient_ids = oof["patient_id"].drop_duplicates().to_numpy()
    variants = list(oof["variant"].unique())
    metrics = ["c_index", "ibs"]
    for horizon in horizons:
        metrics.extend([f"auc_{int(horizon)}", f"brier_{int(horizon)}"])
    draws = {(variant, metric): [] for variant in variants for metric in metrics}
    pair_draws = {(variant, metric): [] for variant in variants
                  if variant != "clinical_volume_cox" for metric in metrics}

    def split_scores(rows, variant):
        values = {metric: [] for metric in metrics}
        subset = rows[rows["variant"] == variant]
        for split, fold_rows in subset.groupby("split", sort=False):
            if len(fold_rows) < 2:
                continue
            ref_time, ref_event = references[int(split)]
            pred = fold_rows[[f"surv_{int(h)}" for h in horizons]].to_numpy()
            try:
                score = metric_dict(ref_time, ref_event, fold_rows.time, fold_rows.event,
                                    fold_rows.risk, pred, horizons)
            except ValueError:
                continue
            for metric in metrics:
                if metric in score and np.isfinite(score[metric]):
                    values[metric].append(score[metric])
        return {metric: float(np.mean(vals)) if vals else np.nan
                for metric, vals in values.items()}

    for _ in range(n_bootstrap):
        selected = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        pieces = []
        for draw_id, patient_id in enumerate(selected):
            patient_rows = oof[oof.patient_id == patient_id].copy()
            patient_rows["_bootstrap_patient"] = draw_id
            pieces.append(patient_rows)
        sample = pd.concat(pieces, ignore_index=True)
        scores = {variant: split_scores(sample, variant) for variant in variants}
        for variant in variants:
            for metric in metrics:
                draws[(variant, metric)].append(scores[variant][metric])
                if variant != "clinical_volume_cox":
                    pair_draws[(variant, metric)].append(
                        scores[variant][metric] - scores["clinical_volume_cox"][metric])

    records = []
    for (variant, metric), samples in draws.items():
        finite = np.asarray(samples, dtype=float)
        finite = finite[np.isfinite(finite)]
        records.append({"variant": variant, "metric": metric,
                        "estimate": float(fold_results.loc[fold_results.variant == variant, metric]
                                          .mean()) if metric in fold_results else np.nan,
                        "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else np.nan,
                        "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else np.nan,
                        "bootstrap_replicates": int(len(finite))})
    for (variant, metric), samples in pair_draws.items():
        finite = np.asarray(samples, dtype=float)
        finite = finite[np.isfinite(finite)]
        fold_scores = fold_results.pivot(index="split", columns="variant", values=metric)
        fold_differences = (fold_scores[variant] - fold_scores["clinical_volume_cox"]).dropna()
        paired_estimate = float(fold_differences.mean()) if len(fold_differences) else np.nan
        records.append({"variant": f"{variant}-clinical_volume_cox", "metric": metric,
                        "estimate": paired_estimate,
                        "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else np.nan,
                        "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else np.nan,
                        "bootstrap_replicates": int(len(finite))})
    return pd.DataFrame(records)


def cross_validate(arrays, clinical, cfg, device):
    time = np.asarray(arrays["time"], dtype=float)
    event = np.asarray(arrays["event"], dtype=int)
    patient_ids = np.asarray(arrays["patient_id"])
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("Expected one row per unique patient in arrays")
    if min(np.bincount(event, minlength=2)) < int(cfg["folds"]):
        raise ValueError("Each event class must contain at least folds patients")
    horizons = [float(h) for h in cfg["horizons"]]
    if not horizons or sorted(horizons) != horizons:
        raise ValueError("horizons must be a non-empty increasing list")

    splitter = RepeatedStratifiedKFold(
        n_splits=int(cfg["folds"]), n_repeats=int(cfg["repeats"]),
        random_state=int(cfg["seed"]),
    )
    fold_records, oof_records = [], []
    references = {}
    for split, (train_indices, test_indices) in enumerate(splitter.split(time, event)):
        repeat = split // int(cfg["folds"])
        fold_data_map = fold_data(arrays, clinical, cfg, train_indices)
        train_time, train_event = time[train_indices], event[train_indices]
        references[split] = (train_time.copy(), train_event.copy())
        for variant, options in VARIANTS.items():
            if options is None:
                model = CoxPHSurvivalAnalysis(alpha=float(cfg.get("cox_alpha", 1.0)))
                model.fit(fold_data_map["tab"][train_indices],
                          Surv.from_arrays(train_event.astype(bool), train_time))
                train_risk = model.predict(fold_data_map["tab"][train_indices])
                test_risk = model.predict(fold_data_map["tab"][test_indices])
            else:
                model = fit(fold_data_map, train_indices, cfg, device,
                            int(cfg["seed"]) + split, **options)
                train_risk = predict(model, fold_data_map, train_indices, device)
                test_risk = predict(model, fold_data_map, test_indices, device)
            base = breslow(train_risk, train_time, train_event)
            fold_metrics = _score_fold(train_time, train_event, time[test_indices],
                                       event[test_indices], test_risk, base, horizons)
            fold_records.append({"variant": variant, "split": split, "repeat": repeat,
                                 "fold": split % int(cfg["folds"]), **fold_metrics})
            survival = survival_at(base, test_risk, horizons)
            for position, index in enumerate(test_indices):
                row = {"patient_id": patient_ids[index], "split": split, "repeat": repeat,
                       "fold": split % int(cfg["folds"]), "variant": variant,
                       "time": time[index], "event": event[index], "risk": test_risk[position]}
                row.update({f"surv_{int(h)}": survival[position, j]
                            for j, h in enumerate(horizons)})
                oof_records.append(row)

    folds = pd.DataFrame(fold_records)
    oof = pd.DataFrame(oof_records)
    summary = (folds.groupby("variant", as_index=False)
               .agg({col: ["mean", "std"] for col in folds.columns
                     if col not in {"variant", "split", "repeat", "fold"}}))
    summary.columns = ["variant"] + [f"{metric}_{stat}" for metric, stat in summary.columns[1:]]
    wide = folds.pivot(index=["split", "repeat", "fold"], columns="variant")
    paired_rows = []
    for variant in VARIANTS:
        if variant == "clinical_volume_cox":
            continue
        for metric in [c for c in folds.columns if c not in {"variant", "split", "repeat", "fold"}]:
            if (metric, variant) not in wide or (metric, "clinical_volume_cox") not in wide:
                continue
            differences = (wide[(metric, variant)] - wide[(metric, "clinical_volume_cox")]).dropna()
            for split_index, difference in differences.items():
                paired_rows.append({"variant": variant, "metric": metric, "split": split_index[0],
                                    "repeat": split_index[1], "fold": split_index[2],
                                    "difference_vs_clinical_volume_cox": float(difference)})
    paired = pd.DataFrame(paired_rows)
    cis = _bootstrap_oof(oof, references, horizons,
                         int(cfg.get("bootstrap_replicates", 1000)), int(cfg["seed"]), folds)
    return {"folds": folds, "summary": summary, "paired": paired, "oof": oof, "cis": cis}
