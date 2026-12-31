# Longitudinal Glioma Progression Risk Modeling

### Multimodal 3D CNN–LSTM Architecture for Survival Analysis

## Overview

This project aims to predict **glioma progression risk over time** by integrating longitudinal 3D brain MRI scans with clinical information. It combines volumetric feature extraction, temporal sequence learning, and survival analysis to capture both spatial tumour characteristics and changes in tumour appearance across successive MRI examinations.

The proposed framework uses:

- **3D CNN:** Extracts spatial and volumetric tumour features from MRI scans.
- **LSTM:** Learns temporal patterns across longitudinal MRI examinations.
- **Clinical MLP:** Encodes patient-level clinical and molecular characteristics.
- **Multimodal Fusion:** Integrates imaging and clinical representations.
- **Cox Proportional Hazards Model:** Estimates patient-specific progression risk while accounting for censored observations.

The primary objective is to develop a unified framework for longitudinal glioma progression risk estimation rather than conventional binary classification.

---

## Dataset

The project uses the **MU-Glioma-Post dataset**, sourced from [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/).

The dataset provides longitudinal MRI examinations and associated clinical information for glioma patients.

### Data modalities

| Data component | Description |
|---|---|
| T1 | Anatomical MRI |
| T1CE | Contrast-enhanced T1 MRI |
| T2 | T2-weighted MRI |
| FLAIR | Fluid-attenuated inversion recovery |
| Segmentation masks | Tumour sub-region annotations |
| Clinical features | Demographic, molecular and clinical variables |
| Survival information | Progression event and follow-up time |

### Input representation

Each MRI examination is represented using eight channels:

- Four MRI modalities: T1, T1CE, T2 and FLAIR.
- Four tumour segmentation channels derived from the available segmentation labels.

MRI volumes are preprocessed, spatially aligned, and converted into tumour-centred 3D crops.

**Proposed input dimensions:**

- Maximum longitudinal examinations: 6 per patient.
- Spatial dimensions: 64 × 64 × 64.
- Channels per examination: 8.

The resulting input tensor has the shape:

`(Batch, Time, Channels, Depth, Height, Width)`

`(B, T, 8, 64, 64, 64)`

Patients with fewer examinations are handled using sequence padding and masking.

---

## Model Architecture

The proposed model follows a multimodal longitudinal survival-learning framework.

### Architecture overview

```mermaid
flowchart TD
    A["Longitudinal 3D MRI Scans"] --> B["3D CNN Encoder"]
    B --> C["Per-Scan Feature Vectors"]
    C --> D["Temporal LSTM"]
    D --> E["Longitudinal Imaging Embedding"]

    F["Clinical Features"] --> G["Clinical MLP"]
    G --> H["Clinical Embedding"]

    E --> I["Multimodal Feature Fusion"]
    H --> I

    I --> J["Fully Connected Layers"]
    J --> K["Cox Risk Prediction Head"]
    K --> L["Patient-Specific Log-Risk Score"]
    L --> M["Survival / Progression Risk Estimation"]
```

### 1. 3D CNN — Volumetric Feature Extraction

A custom 3D Convolutional Neural Network processes each MRI examination independently using shared encoder weights.

Unlike 2D CNNs that process individual slices, 3D convolutions capture spatial relationships across depth, height, and width.

**Encoder configuration:**

| Layer | Output channels | Operation |
|---|---:|---|
| Input | 8 | 64 × 64 × 64 volume |
| Block 1 | 16 | Conv3D + BatchNorm + ReLU |
| Block 2 | 32 | Conv3D + BatchNorm + ReLU |
| Block 3 | 64 | Conv3D + BatchNorm + ReLU |
| Pooling | — | MaxPool3D |
| Global pooling | — | Adaptive Average Pooling |
| Projection | 128 | Fully connected layer |

Each MRI examination is converted into a **128-dimensional feature vector**.

The same CNN encoder is applied to every examination, ensuring consistent feature extraction across timepoints.

### 2. LSTM — Longitudinal Temporal Modeling

The extracted MRI feature vectors are arranged chronologically and passed to an LSTM network.

For a patient with multiple examinations:

\[
X = [x_1,x_2,\ldots,x_T]
\]

where each \(x_t\) represents the 128-dimensional imaging feature vector at timepoint \(t\).

The LSTM learns temporal dependencies and captures changes in tumour characteristics across successive examinations.

**Configuration:**

- Input dimension: 128
- Hidden dimension: 256
- Layers: 1
- Sequence handling: Padding and masking for variable-length sequences

The final valid hidden representation provides a **256-dimensional longitudinal imaging embedding**.

### 3. Clinical MLP — Clinical Feature Representation

Clinical information is processed independently using a Multi-Layer Perceptron.

The preprocessing pipeline handles:

- Missing-value processing.
- Categorical feature encoding.
- Numerical feature normalization.
- Clinical feature dimensionality reduction using PCA, where configured.

The MLP learns a compact representation of patient-level clinical characteristics.

**Configuration:**

- Input: Preprocessed clinical features.
- Fully connected layers with BatchNorm and ReLU.
- Dropout for regularization.
- Output embedding: 128 dimensions.

PCA and other learned preprocessing transformations must be fitted exclusively on training data within each cross-validation fold to prevent data leakage.

### 4. Multimodal Feature Fusion

The imaging and clinical embeddings are concatenated to create a unified patient representation.

\[
Z = [Z_{\text{MRI}} \, || \, Z_{\text{Clinical}}]
\]

Where:

- \(Z_{\text{MRI}} \in \mathbb{R}^{256}\)
- \(Z_{\text{Clinical}} \in \mathbb{R}^{128}\)

The resulting fused representation has **384 dimensions**.

This representation combines volumetric tumour characteristics, longitudinal imaging patterns, and clinical information.

### 5. Cox Survival Prediction Head

The fused representation is passed through fully connected layers to produce a single patient-specific log-risk score.

\[
h_\theta(x) = \text{LogRisk}(x)
\]

The model is trained using the **Cox Proportional Hazards partial likelihood**, which incorporates both progression events and censored observations.

For patient \(i\):

- \(T_i\): Observed progression or censoring time.
- \(\delta_i\): Event indicator (1 = progression, 0 = censored).
- \(h_\theta(x_i)\): Predicted log-risk score.

The negative Cox partial log-likelihood is:

\[
\mathcal{L}_{Cox} =
-\sum_{i:\delta_i=1}
\left[
h_\theta(x_i) -
\log\left(
\sum_{j:T_j\geq T_i}
e^{h_\theta(x_j)}
\right)
\right]
\]

This objective allows the model to learn relative progression risk without requiring every patient to experience a progression event during follow-up.

The baseline survival function can subsequently be estimated using the Breslow estimator.

---

## Training Strategy

| Component | Configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Loss function | Cox partial likelihood |
| Learning-rate scheduling | Warm-up + Cosine decay |
| Regularization | Dropout and weight decay |
| Numerical optimization | Mixed-precision training |
| Gradient control | Gradient clipping |
| Early stopping | Validation C-index |
| Checkpointing | Best validation model |

### Data splitting

Patient-level separation is used to prevent scans from the same patient appearing in different data splits.

The proposed evaluation strategy uses:

- 15% of patients as a held-out test set.
- Three-fold cross-validation on the remaining patients.

All preprocessing transformations, including normalization and PCA, must be learned independently within each training fold.

---

## Evaluation Metrics

The model is evaluated using survival-analysis metrics.

| Metric | Purpose |
|---|---|
| Concordance Index (C-index) | Measures how well the model ranks patient progression risk |
| Time-dependent AUC | Evaluates discrimination at specified time horizons |
| Integrated Brier Score (IBS) | Measures overall survival prediction error over time |

These metrics provide complementary assessments of risk ranking, time-dependent discrimination, and prediction accuracy.

---

## Repository Structure

```text
Glioma_Progression_3D/
│
├── data/
│   └── README.md
│
├── models/
│   ├── cnn3d.py
│   └── model.py
│
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── notebooks/
│   └── exploration.ipynb
│
├── outputs/
│
├── config.yaml
├── requirements.txt
├── main.py
└── README.md
```

### Main components

| File | Responsibility |
|---|---|
| `cnn3d.py` | 3D CNN volumetric feature extractor |
| `model.py` | LSTM, clinical MLP, fusion and Cox prediction head |
| `dataset.py` | Longitudinal MRI and clinical data loading |
| `preprocessing.py` | MRI and clinical preprocessing |
| `train.py` | Model training and optimization |
| `evaluate.py` | Survival metrics and model evaluation |
| `config.yaml` | Model and training configuration |
| `main.py` | Main execution entry point |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/sr237/glioma-progression.git

cd Glioma_Progression_risk_Modeling
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Configuration

The MRI and clinical datasets should be downloaded separately from the original data source.

Configure the dataset paths in `config.yaml`:

```yaml
data:
  mri_dir: "/path/to/mri_data"
  clinical_file: "/path/to/clinical_data.csv"

model:
  input_channels: 8
  volume_size: 64
  max_timepoints: 6
  cnn_features: 128
  lstm_hidden: 256
  clinical_features: 128

training:
  batch_size: 2
  learning_rate: 0.0001
  epochs: 100
  folds: 3
```

The configuration values should be synchronized with the actual implementation.

---

## Execution

Run the training pipeline:

```bash
python main.py --mode train
```

Evaluate a trained checkpoint:

```bash
python main.py --mode evaluate
```

*The exact command-line arguments should match the implemented entry point.*

---

## Project Status

The repository is structured around the proposed 3D CNN–LSTM multimodal survival architecture.

The following stages should be distinguished:

- **Architecture:** 3D CNN, temporal LSTM, clinical MLP, multimodal fusion and Cox survival head.
- **Implementation validation:** Synthetic input tests, forward-pass checks, loss validation and checkpoint serialization.
- **Clinical evaluation:** Requires the actual MRI and clinical dataset, patient-level validation and independent test evaluation.

No clinical performance claims should be made until experiments on the actual dataset have been completed.

---

## Future Directions

- Incorporating attention mechanisms for longitudinal MRI feature aggregation.
- Investigating transformer-based temporal representations.
- Exploring explainability methods for volumetric tumour features.
- Evaluating modality-specific contributions through ablation studies.
- Assessing model generalizability across independent glioma cohorts.

---

## Acknowledgements

This project builds upon research in deep learning, longitudinal medical image analysis, multimodal representation learning and survival analysis.

**Dataset:** [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/)

