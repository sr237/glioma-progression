"""Patient-level Cox survival training and inference pipeline."""
import os
import pickle
import random
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from tqdm import tqdm
from src.utils import load_config, set_seed, get_scheduler, save_checkpoint
from src.preprocessing import preprocess_clinical, OUTPUT_CSV, CLINICAL_FILE
from src.dataset import GliomaDataset, build_patient_index, build_patient_sequence, MAX_TIMEPOINTS
from models.fusion_model import GliomaModel, cox_ph_loss
from src.evaluate import compute_tdauc, compute_ibs, validate

_CONFIG = load_config()
DATA_ROOT = Path(_CONFIG["data_root"])
CLINICAL_EXCEL = Path(_CONFIG["clinical_excel"])
PROCESSED_CSV = Path(_CONFIG["processed_csv"])
CHECKPOINT_DIR = Path(_CONFIG["checkpoint_dir"])
EPOCHS = int(_CONFIG.get("epochs", 30))
BATCH_SIZE = int(_CONFIG.get("batch_size", 4))
LEARNING_RATE = float(_CONFIG.get("learning_rate", 1e-4))
WEIGHT_DECAY = float(_CONFIG.get("weight_decay", 3e-5))
WARMUP_EPOCHS = int(_CONFIG.get("warmup_epochs", 3))
PATIENCE = int(_CONFIG.get("patience", 12))
N_FOLDS = int(_CONFIG.get("folds", 3))
TEST_FRACTION = float(_CONFIG.get("test_fraction", 0.15))
SEED = int(_CONFIG.get("seed", 42))
NUM_WORKERS = int(_CONFIG.get("num_workers", 0))
AUC_TIME_HORIZONS = list(_CONFIG.get("auc_time_horizons", [30, 180]))


def load_or_build_clinical(
    clinical_excel: Path = CLINICAL_EXCEL,
    processed_csv:  Path = PROCESSED_CSV,
) -> pd.DataFrame:
    """
    Return preprocessed clinical DataFrame from cache or by running pipeline.
    Delete PROCESSED_CSV to force re-preprocessing from raw Excel.
    """
    if processed_csv.exists():
        print(f"[INFO] Found existing clinical CSV — loading: {processed_csv}")
        return pd.read_csv(processed_csv)
    print("[INFO] Preprocessed CSV not found — running src.preprocessing ...")
    return preprocess_clinical(filepath=clinical_excel, output_csv=processed_csv)


def split_patients_85_15(
    all_patients:  list,
    test_fraction: float = TEST_FRACTION,
    seed:          int   = SEED,
) -> tuple:
    """
    Split all patients into a CV pool (85%) and a locked held-out test set (15%).

    The test set is set aside immediately and evaluated exactly once at the
    very end of training. This gives an unbiased performance estimate that
    is not contaminated by any fold selection decisions.

    Why 85/15 instead of all-patients CV?
        Evaluating on patients whose fold appeared in training inflates
        metrics. A locked test set gives a clean final number.

    Args:
        all_patients  : All patient directory name strings (sorted)
        test_fraction : Fraction to lock away (default 0.15 = ~30 patients)
        seed          : Random seed for reproducibility

    Returns:
        (cv_ids, test_ids) — both as lists of patient directory name strings
    """
    ids = list(all_patients)
    random.seed(seed)
    random.shuffle(ids)
    n_test   = int(len(ids) * test_fraction)
    test_ids = ids[:n_test]
    cv_ids   = ids[n_test:]
    print(f"[INFO] Total patients : {len(ids)}")
    print(f"[INFO] CV pool        : {len(cv_ids)}  (used for {N_FOLDS}-fold CV)")
    print(f"[INFO] Test set       : {len(test_ids)}  (locked, evaluated once at end)\n")
    return cv_ids, test_ids


def train_one_epoch(
    model:     torch.nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    device:    torch.device,
) -> float:
    """
    Execute one full training epoch.

    Per batch:
        1. Forward pass through GliomaModel -> log-risk scores
        2. Cox PH loss (skip if < 2 events in batch)
        3. Mixed-precision backward pass with gradient clipping (max_norm=5.0)
        4. AdamW parameter update

    Returns:
        Mean Cox loss per batch over the epoch.
    """
    model.train()
    total_loss = 0.0
    n_batches  = 0

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    for x, seq_mask,clinical_feat, time, event in tqdm(loader, desc="  Training", leave=False):
        x        = x.to(device, non_blocking=True)
        seq_mask = seq_mask.to(device, non_blocking=True)
        clinical_feat = clinical_feat.to(device, non_blocking = True)
        time     = time.to(device, non_blocking=True)
        event    = event.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            risk = model(x, seq_mask, clinical_feat).squeeze(1)
            if event.sum() < 2:
                continue
            loss = cox_ph_loss(risk, time, event)

        if loss.item() == 0.0:
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.empty_cache()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def train_fold(
    fold:         int,
    train_ids:    list,
    val_ids:      list,
    clinical_df:  pd.DataFrame,
    device:       torch.device,
) -> dict:
    """
    Train and evaluate the model for one cross-validation fold.

    Steps:
        1. Build MRI patient index for train/val sets
        2. GliomaDataset: train with augmentation, val without
        3. DataLoaders: drop_last=True on train (avoids zero-event batches)
        4. Fresh model + AdamW + warmup/cosine scheduler
        5. Train up to EPOCHS with early stopping (PATIENCE=12)
        6. Save best checkpoint by val C-index

    Args:
        fold        : Fold number (1-indexed)
        train_ids   : Patient IDs for training in this fold
        val_ids     : Patient IDs for validation in this fold
        clinical_df : Processed clinical DataFrame
        device      : torch.device

    Returns:
        dict of best val metrics: {"c_index": float, "td_auc": dict, "ibs": float}
    """
    print(f"\n{'='*65}")
    print(f"  FOLD {fold}  |  Train: {len(train_ids)} patients  |  Val: {len(val_ids)} patients")
    print(f"{'='*65}")

    train_index = build_patient_index(DATA_ROOT, train_ids)
    val_index   = build_patient_index(DATA_ROOT, val_ids)

    clinical_feature_cols = [
        c for c in clinical_df.columns
        if c not in ["Patient_ID", "time", "event"]
    ]
    train_dataset = GliomaDataset(patient_index=train_index, clinical_df=clinical_df, augment=True,
                                  clinical_feature_cols=clinical_feature_cols)
    val_dataset = GliomaDataset(
        patient_index=val_index,
        clinical_df=clinical_df,
        augment=False,
        clinical_feature_cols=clinical_feature_cols,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=False,
    )

    # Training survival arrays for IPCW correction in td-AUC/IBS
    train_times  = clinical_df[clinical_df["Patient_ID"].isin(train_ids)]["time"].values
    train_events = clinical_df[clinical_df["Patient_ID"].isin(train_ids)]["event"].values

    # Fresh model + optimizer + scheduler for every fold
    model     = GliomaModel(num_clinical_features=len(clinical_feature_cols)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = get_scheduler(optimizer, WARMUP_EPOCHS, EPOCHS)

    best_c_index      = 0.0
    best_metrics      = {}
    best_ckpt_path    = CHECKPOINT_DIR / f"fold_{fold}_best.pt"
    epochs_no_improve = 0

    print(
        f"\n{'Epoch':<8} {'LR':<10} {'Train Loss':<14} {'C-index':<12} "
        f"{'IBS':<10} {'AUC@30d':<12} {'AUC@6mo':<12}"
    )
    print("-" * 80)

    for epoch in range(1, EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics    = validate(model, val_loader, device, train_times, train_events)
        scheduler.step()

        c_idx   = metrics.get("c_index", float("nan"))
        ibs     = metrics.get("ibs",     float("nan"))
        td_auc  = metrics.get("td_auc",  {})
        auc_30  = td_auc.get(30,  float("nan"))
        auc_180 = td_auc.get(180, float("nan"))

        print(
            f"\n{epoch:<8d} {current_lr:<10.2e} {train_loss:<14.4f} {c_idx:<12.4f} "
            f"{ibs:<10.4f} {auc_30:<12.4f} {auc_180:<12.4f}"
        )

        if c_idx > best_c_index:
            best_c_index      = c_idx
            best_metrics      = metrics.copy()
            epochs_no_improve = 0
            save_checkpoint(model, optimizer, epoch, c_idx, best_ckpt_path)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= PATIENCE:
            print(
                f"\n  [INFO] Early stopping at epoch {epoch} "
                f"(no improvement for {PATIENCE} consecutive epochs)."
            )
            break

    print(f"\n  Fold {fold} best C-index: {best_c_index:.4f}")
    return best_metrics


def fit_breslow_estimator(
    model: torch.nn.Module,
    all_ids: list,
    clinical_df: pd.DataFrame,
    clinical_feature_cols: list,
    device: torch.device,
) -> dict:
    """
    Fit Breslow baseline cumulative hazard estimator
    using multimodal MRI + clinical risk predictions.
    """

    print("\n[INFO] Fitting Breslow estimator on full dataset ...")

    model.eval()

    # ------------------------------------------------------------
    # Build full dataset
    # ------------------------------------------------------------
    all_index = build_patient_index(
        DATA_ROOT,
        all_ids
    )

    all_dataset = GliomaDataset(
        all_index,
        clinical_df,
        augment=False,
        clinical_feature_cols=clinical_feature_cols,
    )

    all_loader = DataLoader(
        all_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    # ------------------------------------------------------------
    # Collect risks and survival outcomes
    # ------------------------------------------------------------
    all_risk = []
    all_time = []
    all_event = []

    with torch.no_grad():

        for x, seq_mask, clinical_feat, time, event in all_loader:

            x = x.to(device)

            seq_mask = seq_mask.to(device)

            clinical_feat = clinical_feat.to(device)

            # ----------------------------------------------------
            # Multimodal risk prediction
            # ----------------------------------------------------
            risk = model(
                x,
                seq_mask,
                clinical_feat
            ).squeeze(1)

            all_risk.extend(
                risk.cpu().numpy().tolist()
            )

            all_time.extend(
                time.numpy().tolist()
            )

            all_event.extend(
                event.numpy().tolist()
            )

    # ------------------------------------------------------------
    # Convert to numpy
    # ------------------------------------------------------------
    risks = np.array(all_risk, dtype=np.float64)

    times = np.array(all_time, dtype=np.float64)

    events = np.array(all_event, dtype=np.float64)

    # ------------------------------------------------------------
    # Center risks for numerical stability
    # ------------------------------------------------------------
    mean_risk = risks.mean()

    risks_c = risks - mean_risk

    # ------------------------------------------------------------
    # Sort by survival time
    # ------------------------------------------------------------
    sort_idx = np.argsort(times)

    risks_s = risks_c[sort_idx]

    times_s = times[sort_idx]

    events_s = events[sort_idx]

    # ------------------------------------------------------------
    # Exponentiated risks
    # ------------------------------------------------------------
    exp_risks = np.exp(risks_s)

    # ------------------------------------------------------------
    # Breslow cumulative hazard estimation
    # ------------------------------------------------------------
    breslow_times = []

    breslow_cumhaz = []

    cumhaz = 0.0

    for i in range(len(times_s)):

        # Only event patients contribute hazard jumps
        if events_s[i] == 1:

            # Patients still at risk
            risk_set_sum = exp_risks[i:].sum()

            if risk_set_sum > 0:

                # Hazard increment
                cumhaz += 1.0 / risk_set_sum

            breslow_times.append(times_s[i])

            breslow_cumhaz.append(cumhaz)

    print(
        f"[INFO] Breslow estimator fitted: "
        f"{len(risks)} patients | "
        f"{int(events.sum())} events | "
        f"{len(breslow_times)} unique event times."
    )

    return {
        "times": np.array(breslow_times),

        "cumhazard": np.array(breslow_cumhaz),

        "mean_risk": mean_risk,
    }


def progression_probability(
    log_risk:      float,
    breslow_table: dict,
    days:          list,
) -> dict:
    """
    Convert a model log-risk score to P(progression within X days).

    Formula:
        S(t) = exp( -H0(t) x exp(r - mean_risk) )
        P(t) = 1 - S(t)

    Args:
        log_risk      : Raw scalar from model.forward().squeeze().item()
        breslow_table : dict from fit_breslow_estimator() or loaded .pkl
        days          : List of time horizons in days

    Returns:
        {days: probability}  e.g. {30: 0.08, 180: 0.41}
    """
    centred_risk = log_risk - breslow_table["mean_risk"]
    exp_risk     = np.exp(centred_risk)
    breslow_t    = breslow_table["times"]
    breslow_h0   = breslow_table["cumhazard"]

    result = {}
    for t in days:
        idx = np.searchsorted(breslow_t, t, side="right") - 1
        h0  = breslow_h0[idx] if idx >= 0 else 0.0
        p   = 1.0 - np.exp(-h0 * exp_risk)
        result[t] = float(np.clip(p, 0.0, 1.0))
    return result


def predict_patient(
    patient_dir:   Path,
    clinical_df: pd.DataFrame,
    clinical_feature_cols : list,
    model:         torch.nn.Module,
    breslow_table: dict,
    device:        torch.device,
    time_horizons: list = [30, 180, 365],
) -> dict:
    """
    Predict tumor progression probabilities for a single new patient.

    Loads MRI sequence from patient_dir, runs model inference, converts
    log-risk to P(progression within X days) via Breslow estimator.

    Output interpretation:
        P near 1.0 = model is confident progression is imminent
        P near 0.0 = model predicts stable disease

    Args:
        patient_dir    : Path to patient directory (contains Timepoint_X/ subfolders)
        model          : Trained GliomaModel (from load_for_inference)
        breslow_table  : dict from fit_breslow_estimator (from load_for_inference)
        device         : torch.device
        time_horizons  : Days to evaluate progression probability at

    Returns:
        dict:
            "log_risk"      : raw model score (float)
            "probabilities" : {days: probability}
            "interpretation": human-readable summary with progress bars

    Example:
        model, breslow = load_for_inference(ckpt_path, breslow_path, device)
        result = predict_patient(
            patient_dir   = Path("MU-Glioma-Post/PatientID_0001"),
            model         = model,
            breslow_table = breslow,
            device        = device,
            time_horizons = [30, 180, 365],
        )
        print(result["interpretation"])
    """
    model.eval()
    patient_id = patient_dir.name

    timepoints = sorted([
        patient_dir / tp
        for tp in os.listdir(patient_dir)
        if (patient_dir / tp).is_dir()
    ])
    if not timepoints:
        raise ValueError(f"No timepoint subdirectories found in: {patient_dir}")

    sequence, seq_mask = build_patient_sequence(
        tp_paths=timepoints, max_timepoints=MAX_TIMEPOINTS, augment_fn=None
    )
    clinical_row = clinical_df[
        clinical_df["Patient_ID"] == patient_id
        ]

    if len(clinical_row) == 0:
        raise ValueError(f"No clinical row found for patient: {patient_id}")

    clinical_row = clinical_row.iloc[0]

    clinical_feat = clinical_row[
            clinical_feature_cols
        ].values.astype(np.float32)
    
    x_t    = torch.tensor(sequence,  dtype=torch.float32).unsqueeze(0).to(device)
    mask_t = torch.tensor(seq_mask,  dtype=torch.float32).unsqueeze(0).to(device)
    clinical_t = torch.tensor(
        clinical_feat,
        dtype = torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        log_risk = model(x_t, mask_t, clinical_t).squeeze().item()

    probs = progression_probability(log_risk, breslow_table, days=time_horizons)

    lines = [f"Patient : {patient_dir.name}", f"Log-risk: {log_risk:.4f}", ""]
    for t, p in probs.items():
        label = f"{t}d" if t < 365 else f"{t//365}yr"
        bar   = "█" * int(p * 20) + "░" * (20 - int(p * 20))
        lines.append(f"  P(progression <= {label:>4s}): {p:5.1%}  [{bar}]")

    return {
        "log_risk"      : log_risk,
        "probabilities" : probs,
        "interpretation": "\n".join(lines),
    }


def load_for_inference(
    checkpoint_path: Path,
    breslow_path:    Path,
    num_clinical_features,
    device:          torch.device,
) -> tuple:
    """
    Load a trained model and Breslow table from disk for inference.

    Args:
        checkpoint_path : .pt checkpoint file (saved by save_checkpoint)
        breslow_path    : .pkl Breslow table (saved by run_training)
        device          : torch.device

    Returns:
        (model, breslow_table) — pass directly to predict_patient()
    """
    model = GliomaModel(num_clinical_features=num_clinical_features).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[INFO] Model loaded  : {checkpoint_path}")
    print(f"       Epoch {ckpt['epoch']}  |  C-index: {ckpt['c_index']:.4f}")

    with open(breslow_path, "rb") as f:
        breslow_table = pickle.load(f)
    print(f"[INFO] Breslow loaded: {breslow_path}")
    print(f"       Event times: {len(breslow_table['times'])}  "
          f"|  Mean risk: {breslow_table['mean_risk']:.4f}")

    return model, breslow_table


def run_training():
    """
    Full training pipeline:

        1. Load clinical data
        2. 85/15 patient split -> lock test set away immediately
        3. N_FOLDS-fold CV on the 85% pool: train + validate per fold
        4. Aggregate and print CV metrics
        5. Evaluate best fold model on locked test set (once only)
        6. Fit Breslow estimator on ALL patients using best model
        7. Save Breslow table + print inference instructions

    Returns:
        (fold_results, breslow_table)
    """
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 65)
    print("  Glioma Spatiotemporal Survival Model - Training")
    print(f"  Device        : {device}")
    print(f"  Epochs        : {EPOCHS}  |  Patience: {PATIENCE}")
    print(f"  Warmup epochs : {WARMUP_EPOCHS}")
    print(f"  Batch size    : {BATCH_SIZE}")
    print(f"  LR            : {LEARNING_RATE}  |  Weight decay: {WEIGHT_DECAY}")
    print(f"  CV folds      : {N_FOLDS}  |  Test fraction: {TEST_FRACTION:.0%}")
    print(f"  AUC horizons  : {AUC_TIME_HORIZONS} days")
    print("=" * 65 + "\n")

    # 1. Clinical data
    clinical_df = load_or_build_clinical()
    clinical_feature_cols = [
        c for c in clinical_df.columns if c not in ["Patient_ID", "time", "event:"]
    ]

    # 2. MRI patient list
    all_patients = sorted([
        p for p in os.listdir(DATA_ROOT) if (DATA_ROOT / p).is_dir()
    ])
    print(f"[INFO] Found {len(all_patients)} patient directories in MRI root.\n")

    # 3. 85/15 split
    cv_ids, test_ids = split_patients_85_15(all_patients)

    # 4. N_FOLDS-fold CV
    kf           = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv_arr       = np.array(cv_ids)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(cv_arr), start=1):
        train_ids    = cv_arr[train_idx].tolist()
        val_ids      = cv_arr[val_idx].tolist()
        fold_metrics = train_fold(fold, train_ids, val_ids, clinical_df, device)
        fold_results.append(fold_metrics)

    # 5. CV summary
    print("\n" + "=" * 65)
    print(f"  {N_FOLDS}-FOLD CROSS VALIDATION SUMMARY")
    print("=" * 65)

    c_indices  = [r.get("c_index", float("nan")) for r in fold_results]
    ibs_scores = [r.get("ibs",     float("nan")) for r in fold_results]

    print(f"\n  Discrimination (C-index):")
    print(f"    Mean +/- Std : {np.nanmean(c_indices):.4f} +/- {np.nanstd(c_indices):.4f}")
    print(f"    Median       : {np.nanmedian(c_indices):.4f}")
    print(f"    Per fold     : {[round(c, 4) for c in c_indices]}")

    print(f"\n  Calibration (IBS — lower = better, null model ~0.25):")
    print(f"    Mean +/- Std : {np.nanmean(ibs_scores):.4f} +/- {np.nanstd(ibs_scores):.4f}")

    print(f"\n  Time-dependent AUC:")
    for t in AUC_TIME_HORIZONS:
        label = "30 days (1 month)" if t == 30 else "180 days (6 months)"
        aucs  = [r.get("td_auc", {}).get(t, float("nan")) for r in fold_results]
        aucs  = [a for a in aucs if not np.isnan(a)]
        if aucs:
            print(f"    AUC @ {label}: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
        else:
            print(f"    AUC @ {label}: not computable (horizons outside event range)")

    # 6. Held-out test set evaluation
    best_fold = int(np.nanargmax(c_indices)) + 1
    best_ckpt = CHECKPOINT_DIR / f"fold_{best_fold}_best.pt"

    print(f"\n[INFO] Best fold: {best_fold} (C-index={c_indices[best_fold-1]:.4f})")
    print(f"[INFO] Evaluating on held-out test set ({len(test_ids)} patients) ...")

    test_index   = build_patient_index(DATA_ROOT, test_ids)
    test_dataset = GliomaDataset(test_index, clinical_df, augment=False, clinical_feature_cols=clinical_feature_cols)
    test_loader  = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    final_model = GliomaModel(num_clinical_features=len(clinical_feature_cols)).to(device)
    final_model.load_state_dict(torch.load(best_ckpt, map_location=device)["model"])

    cv_times  = clinical_df[clinical_df["Patient_ID"].isin(cv_ids)]["time"].values
    cv_events = clinical_df[clinical_df["Patient_ID"].isin(cv_ids)]["event"].values

    test_metrics = validate(final_model, test_loader, device, cv_times, cv_events)

    print("\n" + "=" * 65)
    print("  HELD-OUT TEST SET RESULTS  (unbiased estimate, reported once)")
    print("=" * 65)
    print(f"  C-index : {test_metrics.get('c_index', float('nan')):.4f}")
    print(f"  IBS     : {test_metrics.get('ibs',     float('nan')):.4f}")
    for t, auc in test_metrics.get("td_auc", {}).items():
        label = "30d" if t == 30 else "6mo"
        print(f"  AUC@{label}  : {auc:.4f}")
    print("=" * 65)

    # 7. Breslow estimator on ALL patients
    breslow_table = fit_breslow_estimator(
        model=final_model, all_ids=all_patients,
        clinical_df=clinical_df,
         clinical_feature_cols=clinical_feature_cols, device=device,
    )

    breslow_path = CHECKPOINT_DIR / "breslow_table.pkl"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(breslow_path, "wb") as f:
        pickle.dump(breslow_table, f)
    print(f"[INFO] Breslow table saved -> {breslow_path}")

    # 8. Inference instructions
    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE - HOW TO RUN INFERENCE ON A NEW PATIENT")
    print("=" * 65)
    print(f"""
    from src.train import load_for_inference, predict_patient
    from pathlib import Path
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, breslow = load_for_inference(
        checkpoint_path = Path(r"{best_ckpt}"),
        breslow_path    = Path(r"{breslow_path}"),
        device          = device,
    )

    result = predict_patient(
        patient_dir   = Path(r"MU-Glioma-Post\\PatientID_XXXX"),
        model         = model,
        breslow_table = breslow,
        device        = device,
        time_horizons = [30, 180, 365],
    )
    print(result["interpretation"])
    """)

    return fold_results, breslow_table
