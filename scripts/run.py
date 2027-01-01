"""Command-line entry point for the glioma progression research pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import re

import pandas as pd
import yaml

# Keep the source tree runnable before the package is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glioma.cohort import build_cohort
from glioma.clinical import clinical_frame
from glioma.evaluate import cross_validate
from glioma.features import cache_path, encoder_name, make_backbone, patient_arrays


def _normalise_id(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _patient_directories(data_root: Path) -> dict[str, Path]:
    folders = [path for path in data_root.iterdir() if path.is_dir()]
    mapping = {}
    for folder in folders:
        key = _normalise_id(folder.name)
        if key in mapping:
            raise ValueError(f"Ambiguous patient folder names after normalisation: {folder.name}")
        mapping[key] = folder
    return mapping


def _usable_patients(cohort, cfg):
    root = Path(cfg["data_root"])
    folder_map = _patient_directories(root)
    patients, excluded = [], []
    for _, row in cohort.iterrows():
        patient_id = row[cfg["id_col"]]
        folder = folder_map.get(_normalise_id(patient_id))
        reason = None
        if folder is None:
            reason = "patient folder not found"
        else:
            for scan_number, day in enumerate(row["scan_days"], start=1):
                if scan_number > int(cfg["landmark_scan"]):
                    break
                if not pd.notna(day):
                    reason = f"Timepoint_{scan_number} has no date"
                    break
                if not (folder / f"Timepoint_{scan_number}").is_dir():
                    reason = f"Timepoint_{scan_number} folder missing"
                    break
        if reason:
            excluded.append((patient_id, reason))
        else:
            patients.append((row, folder))
    print(f"MRI folder exclusions: {len(excluded)}")
    for patient_id, reason in excluded:
        print(f"  {patient_id}: {reason}")
    return patients


def extract_arrays(cohort, cfg, device):
    patients = _usable_patients(cohort, cfg)
    if not patients:
        raise RuntimeError("No eligible cohort patients have all required landmark MRI folders")
    cache_dir = Path(cfg["cache_dir"])
    needs_weights = any(not cache_path(cache_dir, row[cfg["id_col"]], cfg).is_file()
                        for row, _ in patients)
    network = (make_backbone(device, encoder_name(cfg), cfg.get("weights_3d"))
               if needs_weights else None)
    image_rows, gap_rows, volume_rows = [], [], []
    kept, errors = [], []
    for row, folder in patients:
        patient_id = row[cfg["id_col"]]
        try:
            image, gaps, volumes = patient_arrays(
                folder, patient_id, row["scan_days"], network, cfg, device
            )
        except (FileNotFoundError, ValueError) as exc:
            errors.append((patient_id, str(exc)))
            continue
        kept.append(row)
        image_rows.append(image)
        gap_rows.append(gaps)
        volume_rows.append(volumes)
    print(f"MRI file/validation exclusions: {len(errors)}")
    for patient_id, reason in errors:
        print(f"  {patient_id}: {reason}")
    if not kept:
        raise RuntimeError("No eligible patients could be processed from the MRI files")
    selected = pd.DataFrame(kept).reset_index(drop=True)
    arrays = {
        "img": image_rows,
        "gaps": gap_rows,
        "volumes": volume_rows,
        "time": selected["time"].to_numpy(dtype=float),
        "event": selected["event"].to_numpy(dtype=int),
        "patient_id": selected[cfg["id_col"]].to_numpy(),
    }
    return selected, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cohort-only", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    sheet = cfg.get("sheet", 0)
    clinical = pd.read_excel(cfg["clinical_excel"], sheet_name=sheet)
    cohort, counts = build_cohort(clinical, cfg)
    print(f"Landmark MRI: {cfg['landmark_scan']}")
    for key, value in counts.items():
        print(f"{key}: {value}")
    if args.cohort_only:
        return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected, arrays = extract_arrays(cohort, cfg, device)
    clinical = clinical_frame(selected, cfg)
    results = cross_validate(arrays, clinical, cfg, device)
    output_dir = Path(cfg.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    results["folds"].to_csv(output_dir / "fold_results.csv", index=False)
    results["summary"].to_csv(output_dir / "summary.csv", index=False)
    results["paired"].to_csv(output_dir / "paired_differences.csv", index=False)
    results["oof"].to_csv(output_dir / "oof_predictions.csv", index=False)
    results["cis"].to_csv(output_dir / "bootstrap_cis.csv", index=False)
    print(f"Saved evaluation outputs under {output_dir}")


if __name__ == "__main__":
    main()
