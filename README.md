# Glioma progression survival modeling

This repository implements patient-level glioma progression risk modeling with a 3D CNN, LSTM, clinical MLP, multimodal fusion, and a Cox proportional hazards objective. The model outputs a raw log-risk score. Censoring, the existing event/time label construction, Cox loss, and survival evaluation are retained.

## Repository layout

```text
Glioma_Progression_3D/
??? data/README.md
??? models/
?   ??? cnn3d.py
?   ??? lstm.py
?   ??? clinical_mlp.py
?   ??? fusion_model.py
??? src/
?   ??? dataset.py
?   ??? preprocessing.py
?   ??? train.py
?   ??? evaluate.py
?   ??? utils.py
??? notebooks/exploration.ipynb
??? outputs/
??? config.yaml
??? requirements.txt
??? main.py
```

## Data and labels

MRI and clinical source files remain at the external paths in `config.yaml`; this repository does not copy or fabricate them. MRI loading retains the existing patient/timepoint directory conventions, four MRI modalities, four segmentation channels, chronological scan ordering, and right-padding with a sequence mask.

The survival target is unchanged. `event` indicates recorded progression, `time` is days from diagnosis to first progression for events, and the last available MRI day for censored patients. Existing preprocessing fills missing or nonnumeric `Progression` values with zero; this behavior is documented and preserved, and should be reviewed against the source workbook before interpreting those rows as confirmed non-events.

## Model

Each MRI session enters the shared volumetric encoder as `(8, D, H, W)`: T1, T1CE, T2, FLAIR, and the four existing binary segmentation channels. The 3D CNN uses Conv3d/BatchNorm3d/ReLU/MaxPool3d blocks and adaptive global pooling to produce one feature vector per scan. A masked LSTM processes the chronological scan features. The existing clinical MLP encodes preprocessed clinical features. The image and clinical representations are concatenated and passed to a scalar Cox risk head.

The Cox loss and patient-level train/validation/test splitting are unchanged. Evaluation reports the established C-index, time-dependent AUC, and integrated Brier score. Absolute survival probabilities are derived through the existing Breslow estimator.

## Setup and run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run synthetic architecture and checkpoint tests without accessing the external datasets:

```bash
python -m unittest discover -s tests -v
```

Start the configured training pipeline with:

```bash
python main.py
```

Training reads data paths and hyperparameters from `config.yaml`. Checkpoints and the Breslow table are written to the configured external checkpoint directory. `outputs/` is reserved for optional local plots and artifacts; no generated model files are committed.

No real-data training was run as part of this migration. Real training and evaluation require access to the external MRI and clinical data and the dependencies above.
