from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from glioma.cohort import build_cohort
from glioma.clinical import clinical_frame
from glioma.evaluate import cross_validate
from glioma.imaging import crop_fixed_mm, find


CFG = yaml.safe_load((Path(__file__).parents[1] / "configs/example.yaml").read_text())


def test_no_post_landmark_data_reaches_image_inputs(tmp_path, monkeypatch):
    from glioma import features

    patient = tmp_path / "P1"
    for index in (1, 2, 3):
        (patient / f"Timepoint_{index}").mkdir(parents=True)
    calls = []

    def fake_load(folder, crop_mm, size):
        calls.append(folder.name)
        return torch.zeros(4, size, size, size), np.ones(4, dtype=np.float32)

    monkeypatch.setattr(features, "load_timepoint", fake_load)
    monkeypatch.setattr(features, "embed", lambda volume, network, device: np.ones(2048, np.float32))
    cfg = {**CFG, "landmark_scan": 2, "cache_dir": str(tmp_path / "cache")}
    img, gaps, volumes = features.patient_arrays(
        patient, "P1", [25, 100], object(), cfg, "cpu"
    )
    assert calls == ["Timepoint_1", "Timepoint_2"]
    assert img.shape == (2, 2048)
    assert gaps.shape == (2,)
    assert volumes.shape == (12,)


def test_cache_path_includes_data_root_and_3d_weights_hash(tmp_path):
    from glioma.features import cache_path

    weights = tmp_path / "medicalnet.pth"
    weights.write_bytes(b"first checkpoint")
    base = {**CFG, "encoder": "medicalnet_resnet18_3d",
            "weights_3d": str(weights), "data_root": str(tmp_path / "data-a")}
    path_a = cache_path(tmp_path / "cache", "P1", base)
    path_other_root = cache_path(
        tmp_path / "cache", "P1", {**base, "data_root": str(tmp_path / "data-b")}
    )
    weights.write_bytes(b"second checkpoint")
    path_other_weights = cache_path(tmp_path / "cache", "P1", base)

    assert path_a != path_other_root
    assert path_a != path_other_weights


def test_crop_size_uses_non_one_mm_spacing():
    volume = np.arange(30 * 30 * 30, dtype=np.float32).reshape(30, 30, 30)
    crop = crop_fixed_mm(volume, (15, 15, 15), (2.0, 2.5, 5.0), crop_mm=10.0)
    assert crop.shape == (5, 4, 2)
    assert np.all(np.asarray(crop.shape) * np.asarray((2.0, 2.5, 5.0)) >= 10.0)


def test_missing_modality_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="expected exactly one"):
        find(tmp_path, "t1n")


def _fake_clinical(n=60, seed=11):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"Patient_ID": [f"P{i}" for i in range(n)]})
    for index, col in enumerate(CFG["mri_day_cols"]):
        frame[col] = 30 + index * 90 + rng.integers(0, 8, n)
    frame["Progression"] = np.arange(n) % 2
    frame["Time to First Progression (Days)"] = rng.integers(250, 550, n)
    frame["Age at diagnosis"] = rng.normal(55, 12, n)
    frame["Sex at Birth"] = rng.choice(["Female", "Male", None], n)
    frame["Primary Diagnosis"] = rng.choice(["A", "B"], n)
    frame["Grade of Primary Brain Tumor"] = rng.choice(["2", "3", "4"], n)
    frame["MGMT methylation"] = rng.choice(["Methylated", "Unmethylated", None], n)
    frame["1p/19q"] = rng.choice(["Codeleted", "Intact", None], n)
    # Deliberately present future/outcome fields must never enter clinical_frame.
    frame["Type of 1st Progression"] = "synthetic-only"
    frame["Hospice"] = 1
    return frame


def test_full_train_and_evaluate_on_small_fake_data():
    rng = np.random.default_rng(7)
    source = _fake_clinical()
    cohort, counts = build_cohort(source, CFG)
    assert counts["eligible_patients"] == len(source)
    clinical = clinical_frame(cohort, CFG)
    assert "Type of 1st Progression" not in clinical
    assert "Hospice" not in clinical

    n = len(cohort)
    arrays = {
        "img": rng.normal(size=(n, 2, 16)).astype(np.float32),
        "gaps": rng.random((n, 2)).astype(np.float32),
        "volumes": rng.normal(size=(n, 12)).astype(np.float32),
        "time": cohort["time"].to_numpy(dtype=float),
        "event": cohort["event"].to_numpy(dtype=int),
        "patient_id": cohort["Patient_ID"].to_numpy(),
    }
    cfg = {**CFG, "folds": 3, "repeats": 1, "epochs": 3, "patience": 2,
           "bootstrap_replicates": 8, "horizons": [60, 120, 240]}
    results = cross_validate(arrays, clinical, cfg, "cpu")
    assert len(results["folds"]) == 15
    assert set(results["folds"].variant) == {
        "clinical_volume_cox", "tabular_net", "imaging", "combined", "combined_no_gaps"
    }
    assert len(results["oof"]) == n * 5
    assert not results["paired"].empty
    assert not results["cis"].empty
    for row in results["cis"].itertuples():
        if not row.variant.endswith("-clinical_volume_cox"):
            continue
        variant = row.variant.removesuffix("-clinical_volume_cox")
        variant_folds = results["folds"].query("variant == @variant").set_index("split")
        baseline_folds = results["folds"].query(
            "variant == 'clinical_volume_cox'"
        ).set_index("split")
        expected = (variant_folds[row.metric] - baseline_folds[row.metric]).mean()
        assert row.estimate == pytest.approx(expected)


def test_3d_encoder_output_shape():
    from glioma.cnn3d import MedicalNet3D
    from glioma.features import embed_3d

    network = MedicalNet3D().eval()  # random weights: shape check only
    result = embed_3d(torch.zeros(4, 32, 32, 32), network, "cpu")
    assert result.shape == (2048,)
