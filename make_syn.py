"""Make FAKE MU-Glioma-Post-like data to test code. Results on it mean nothing.

python scripts/make_synthetic.py --out synthetic --n 203
Creates: synthetic/clinical.xlsx (data on sheet index 1)
         synthetic/MU-Glioma-Post/PatientID_0001/Timepoint_1/*.nii.gz ...
"""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

ORD = ["1st", "2nd", "3rd", "4th", "5th", "6th"]
DAY_COLS = [f"Number of Days from Diagnosis to {o} MRI (Timepoint_{i + 1}) "
            for i, o in enumerate(ORD)]
SHAPE, SPACING = (40, 40, 30), 4.0          # small volumes, 4 mm voxels


def blob(rng, centre, radius):
    grid = np.indices(SHAPE).astype(np.float32)
    d2 = sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radius))
    return d2


def make_scan(folder, rng, size):
    folder.mkdir(parents=True, exist_ok=True)
    centre = [rng.uniform(12, 28), rng.uniform(12, 28), rng.uniform(10, 20)]
    d2 = blob(rng, centre, [size * 2.0, size * 2.0, size * 1.5])
    mask = np.zeros(SHAPE, np.uint8)
    mask[d2 < 1.0] = 2
    mask[d2 < 0.55] = 3
    mask[d2 < 0.25] = 1
    if rng.random() < 0.6:
        mask[(d2 > 0.9) & (d2 < 1.3)] = 4      # resection cavity
    aff = np.diag([SPACING, SPACING, SPACING, 1.0])
    brain = blob(rng, [20, 20, 15], [17, 17, 13]) < 1.0
    for key in ("t1n", "t1c", "t2w", "t2f"):
        img = 300 * brain + 120 * (mask > 0) * rng.uniform(0.5, 1.5) \
            + rng.normal(0, 15, SHAPE) * brain
        nib.save(nib.Nifti1Image(img.astype(np.int16), aff),
                 folder / f"BraTS-synthetic_brain_{key}.nii.gz")
    nib.save(nib.Nifti1Image(mask, aff), folder / "synthetic_tumorMask.nii")
    return float((mask > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--n", type=int, default=203)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    root = out / "MU-Glioma-Post"
    rows = []
    for i in range(1, a.n + 1):
        pid = f"PatientID_{i:04d}"
        n_scans = int(rng.choice([1, 2, 3, 4, 5, 6], p=[.05, .12, .25, .25, .18, .15]))
        days = np.cumsum(rng.integers(40, 150, n_scans)) + int(rng.integers(20, 80))
        size0 = rng.uniform(3, 7)
        burden = []
        for t in range(n_scans):
            size = max(size0 * rng.uniform(0.8, 1.25), 2.0)
            burden.append(make_scan(root / pid / f"Timepoint_{t + 1}", rng, size))
        # Fake outcome. Mild link to tumour burden so code paths are exercised.
        risk = 0.3 * (np.mean(burden) / 400 - 1) + rng.normal(0, 1)
        progressed = rng.random() < 0.5
        t_prog = days[-1] * rng.uniform(0.6, 1.4) if progressed else np.nan
        if progressed and rng.random() < 0.3:              # progression before scan 2
            t_prog = days[0] * rng.uniform(1.05, 1.5)
        age = float(np.clip(rng.normal(55, 14), 18, 85))
        rt = rng.random() < 0.85
        row = {
            "Patient_ID": pid,
            "Sex at Birth": rng.choice(["Male", "Female"], p=[.59, .41]),
            "Age at diagnosis": round(age, 1),
            "Primary Diagnosis": rng.choice(["Glioblastoma", "Astrocytoma", "Oligodendroglioma"],
                                            p=[.6, .25, .15]),
            "Grade of Primary Brain Tumor": rng.choice([2, 3, 4, np.nan], p=[.1, .2, .6, .1]),
            "Previous Brain Tumor": rng.choice(["Yes", "No"], p=[.06, .94]),
            "MGMT methylation": rng.choice(["Methylated", "Unmethylated", np.nan], p=[.35, .45, .2]),
            "1p/19q": rng.choice(["Codeleted", "Intact", np.nan], p=[.1, .6, .3]),
            "Progression": 1 if progressed else 0,
            "Time to First Progression (Days)": round(t_prog) if progressed else np.nan,
            "Radiation Therapy": "Yes" if rt else np.nan,
            "Dose": f"{rng.choice([54, 60])} Gy" if rt else np.nan,
            "Number of Fractions": int(rng.choice([25, 30])) if rt else np.nan,
            # Columns that leak the future. The pipeline must NOT use these.
            "Type of 1st Progression": rng.choice([0, 1]) if progressed else np.nan,
            "Second Progression/Recurrence": rng.choice([0, 1]),
            "Hospice": rng.choice([0, 1], p=[.8, .2]),
            "Overall Survival (Death)": rng.choice([0, 1], p=[.5, .5]),
            "Number of days from Diagnosis to death (Days)": round(days[-1] * rng.uniform(1, 3)),
        }
        for k, col in enumerate(DAY_COLS):
            row[col] = int(days[k]) if k < n_scans else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out / "clinical.xlsx") as w:      # sheet index 1 = data
        pd.DataFrame({"note": ["SYNTHETIC DATA. Not real patients."]}).to_excel(
            w, sheet_name="README", index=False)
        df.to_excel(w, sheet_name="data", index=False)
    (out / "SYNTHETIC_README.txt").write_text(
        "Fake data for testing code only. Do not report results from it.\n")
    print(f"{a.n} patients, {int(df.Progression.sum())} progressions -> {out}")


if __name__ == "__main__":
    main()