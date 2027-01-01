"""Precompute cached frozen ResNet-18 MRI features through the landmark only."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glioma.cohort import build_cohort
from run import extract_arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clinical = pd.read_excel(cfg["clinical_excel"], sheet_name=cfg.get("sheet", 0))
    cohort, counts = build_cohort(clinical, cfg)
    print(counts)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected, _ = extract_arrays(cohort, cfg, device)
    print(f"Cached landmark features for {len(selected)} cohort patients")


if __name__ == "__main__":
    main()
