# Landmark Glioma Progression Study

**Does longitudinal MRI predict progression after a landmark scan better than clinical data and tumour volumes alone?**

A reproducible, leakage-controlled comparison of clinical, imaging, and combined survival models using the MU-Glioma-Post dataset.



![Study Pipeline](glioma_arch.png)

---

## 1. Research Question

After a patient's *k*-th follow-up MRI (the **landmark**), how accurately can we predict the time to first progression using:

1. Clinical variables and tumour sub-region volumes only.
2. Imaging features only.
3. Both clinical and imaging features.

The study is designed to evaluate whether longitudinal MRI provides additional predictive value beyond clinical information and tumour volumes. A finding that imaging adds little predictive value is also a valid and useful outcome.

## 2. Dataset

**MU-Glioma-Post**: A post-treatment glioma MRI dataset containing automated multi-sequence segmentation and clinical features.

- **203 patients**
- **594 timepoints**
- Up to six scans per patient

**References:**
- [MU-Glioma-Post: A comprehensive dataset of automated MR multi-sequence segmentation and clinical features](https://pmc.ncbi.nlm.nih.gov/articles/PMC12635165/)
- [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/)

Each scan folder contains four MRI sequences (T1, T1CE, T2, and FLAIR) and a tumour segmentation mask with labels 1–4:

| Label | Tumour sub-region |
|---|---|
| 1 | Non-enhancing core |
| 2 | Oedema |
| 3 | Enhancing tumour |
| 4 | Resection cavity |

## 3. Study Design

### 3.1 Landmark Cohort (`cohort.py`)

| Rule | Rationale |
|---|---|
| Landmark = *k*-th MRI (default: 2, configurable) | Defines the prediction timepoint |
| Use only scans available up to the landmark | Prevents future information leakage |
| Include patients progression-free at the landmark | Ensures prediction looks forward |
| Start survival time at the landmark day | Excludes diagnosis-to-landmark time |
| Exclude unknown progression labels | Avoids treating missing outcomes as negative |
| Censoring time = last MRI day | Approximates the end of follow-up |

### 3.2 Leakage Control

- Model inputs are restricted to an approved and reviewed column list.
- Progression type, second progression, hospice, death, and all post-landmark dates are excluded.
- Imputation, encoding, scaling, and the Breslow baseline hazard are fitted using training folds only.
- Automated tests verify that progression type and hospice fields are excluded from the clinical feature frame, and that image feature extraction reads only scan folders through the landmark. They do not check every possible source of temporal leakage.

## 4. Model Architecture

```mermaid
flowchart TD
    A["Clinical data + MRI folders"] --> B["Landmark cohort<br/>cohort.py"]
    B --> C["Scans up to landmark"]
    B --> D["Clinical variables<br/>clinical.py"]

    C --> E["Fixed 128 mm crop, 64³<br/>imaging.py"]
    C --> F["Tumour sub-region volumes<br/>first, last, change per month"]

    E --> G["Selectable frozen encoder"]
    G --> G2D["2D ImageNet ResNet-18<br/>3 central axial slices per sequence<br/>2048 features"]
    G --> G3D["3D MedicalNet ResNet-18<br/>whole 64³ crop per sequence<br/>2048 features"]
    G2D --> H["Projection + log scan gap"]
    G3D --> H
    H --> I["GRU over longitudinal scans<br/>model.py"]

    D --> J["Tabular feature vector"]
    F --> J

    I --> K["Feature concatenation"]
    J --> K

    K --> L["Linear Cox head<br/>Log-risk"]
    L --> M["Breslow baseline hazard"]
    M --> N["C-index, time-dependent AUC<br/>Integrated Brier Score"]
```

### 4.1 Imaging Branch

| Component | Implementation |
|---|---|
| Crop | Fixed physical crop of 128 mm around the tumour centre |
| Resize | 64 × 64 × 64 per MRI sequence |
| Encoder | Selectable frozen 2D ImageNet ResNet-18 (default) or 3D MedicalNet-pretrained ResNet-18 |
| 2D input | Three central axial slices per MRI sequence |
| 3D input | Whole 64 × 64 × 64 crop for each MRI sequence |
| Feature extraction | Four MRI sequences, producing 2048 features per scan with either encoder |
| Caching | Features cached per patient; cache keys distinguish the encoder |
| Temporal projection | Projection to 32 dimensions |
| Scan timing | Log-transformed days since the previous scan |
| Temporal model | Single-layer GRU |

The default 2D encoder is pretrained on natural images rather than MRI. The selectable 3D encoder uses MedicalNet-pretrained weights. Both encoders are frozen to reduce the number of trainable parameters and the risk of overfitting in a relatively small cohort.

### 4.2 Tabular Branch

The tabular branch combines clinical variables with 12 tumour-volume features.

Clinical variables undergo:
- Categorical one-hot encoding.
- Median imputation and scaling of numerical variables.

Tumour-volume features include the volumes of four tumour sub-regions at the first and last available scans, together with their change per month.

### 4.3 Survival Prediction Head

The final GRU hidden state and tabular feature vector are concatenated and passed through dropout and a single linear layer to produce a log-risk score.

Training uses the **Cox partial likelihood** with tied-event-time handling.

Absolute survival risk is estimated using a **Breslow baseline hazard**, fitted exclusively on training patients.

## 5. Model Variants

All variants are evaluated using identical cross-validation folds.

| Model | Inputs | Purpose |
|---|---|---|
| `clinical_volume_cox` | Clinical + tumour volumes | Conventional Cox baseline |
| `tabular_net` | Clinical + tumour volumes | Small neural network baseline |
| `imaging` | MRI features + scan gaps | Evaluates imaging-only predictive value |
| `combined` | Imaging + tabular features | Full multimodal model |
| `combined_no_gaps` | Imaging + tabular features, without scan gaps | Removes scan-gap inputs; timing information remains through tumour-volume change per month |

The deep learning model is considered beneficial only if it demonstrates improvement over the `clinical_volume_cox` baseline.

## 6. Evaluation

### Cross-Validation

- Repeated stratified 5-fold cross-validation at the patient level.
- Five repeats by default.
- A separate inner split within each training fold for early stopping.
- Identical folds across all model variants.

### Evaluation Metrics

| Metric | Evaluation |
|---|---|
| Concordance Index (C-index) | Overall survival risk discrimination |
| Time-dependent AUC | 90, 180, and 365 days after the landmark |
| Integrated Brier Score (IBS) | Overall prediction error across time |

### Uncertainty and Statistical Comparison

- Per-fold performance distributions.
- Patient-level bootstrap confidence intervals using out-of-fold predictions.
- Paired per-fold performance differences against `clinical_volume_cox`.

## 7. Repository Structure

```text
glioma_architecture_styled.png
configs/
    example.yaml          # Configuration template
    medicalnet3d.yaml     # MedicalNet 3D encoder configuration
data/
    README.md             # Local data path configuration note
scripts/
    run.py                # Cohort, feature extraction, CV and results
    make_synthetic.py     # Generate explicitly fake data for code-path testing

src/glioma/
    cohort.py             # Eligibility, time and event after landmark
    clinical.py           # Clinical preprocessing and encoding
    imaging.py            # MRI loading, tumour volumes and cropping
    features.py           # Selectable frozen 2D/3D feature extraction
    cnn3d.py              # MedicalNet-style 3D ResNet-18 and checkpoint loading
    model.py              # GRU + tabular Cox model
    survival.py           # Cox loss, Breslow baseline and metrics
    train.py              # Fold training and early stopping
    evaluate.py           # Repeated CV and model comparisons

tests/
    test_pipeline.py      # Pipeline validation tests
```

## 8. Installation and Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv venv

# Activate environment
source venv/bin/activate

# Windows
venv\Scripts\activate

# Install project dependencies
pip install -e .
pip install -r requirements.txt
```

The default 2D encoder downloads the pretrained ImageNet ResNet-18 weights on first use and therefore requires internet access. The 3D encoder requires a local MedicalNet checkpoint path in `weights_3d`; loading is strict, and missing or mismatched weights raise an error without a random-weight fallback.

## 9. Usage

### Step 1: Prepare the Dataset

Download the MU-Glioma-Post dataset and its associated clinical workbook.

### Step 2: Configure the Dataset Paths

Copy the example configuration:

```bash
cp configs/example.yaml configs/local.yaml
```

Update the relevant paths and landmark settings in `configs/local.yaml`:

```yaml
data_root: /path/to/MU-Glioma-Post
clinical_excel: /path/to/clinical.xlsx
landmark_scan: 2
```

**Note:** Clinical workbook column names must match exactly, including trailing spaces.

To use the 3D encoder, set `encoder: medicalnet_resnet18_3d` and provide the local checkpoint path in `weights_3d`. `configs/medicalnet3d.yaml` is an example configuration.

### Synthetic Data for Code-Path Testing

`scripts/make_synthetic.py` generates fake MRI scans and a fake clinical workbook. For example:

```bash
python scripts/make_synthetic.py --out synthetic --n 203
```

These files are for testing code paths only; results from them have no scientific meaning. Set `data_root` and `clinical_excel` to the generated files and use a separate `cache_dir` (for example, `synthetic/cache`) from any real-data cache.

### Step 3: Inspect the Landmark Cohort

Run cohort construction without model training:

```bash
python scripts/run.py --config configs/local.yaml --cohort-only
```

### Step 4: Run the Full Study

```bash
python scripts/run.py --config configs/local.yaml
```

For the MedicalNet 3D alternative, set the dataset paths and checkpoint path in `configs/medicalnet3d.yaml`, then run:

```bash
python scripts/run.py --config configs/medicalnet3d.yaml
```

This executes cohort construction, feature extraction, repeated cross-validation, model comparisons, and evaluation.

### Step 5: Run Tests

```bash
pytest -q
```

## 10. Limitations

- **Small cohort:** Landmark eligibility criteria may substantially reduce the number of patients and progression events, resulting in wide uncertainty intervals.
- **Censoring approximation:** The last MRI day is used as a proxy for the end of follow-up.
- **Image representation:** The default 2D encoder is pretrained on natural images and processes only three axial slices per MRI sequence. The 3D alternative uses MedicalNet-pretrained weights and the full crop, but both representations may miss useful MRI information.
- **Segmentation quality:** Automated tumour masks are used as provided and may contain segmentation errors.
- **Single-centre dataset:** The dataset includes mixed scanner types and field strengths, with no external validation.
- **Retrospective data:** Clinical variables may contain missing or incomplete entries.
- **Landmark dependency:** Changing the landmark scan changes cohort eligibility and potentially model performance. Alternative landmarks have not yet been evaluated.

## 11. Disclaimer

This repository contains research software intended for methodological investigation of longitudinal MRI and survival prediction in glioma.

It has not been validated for clinical use and must not be used to guide patient care or treatment decisions.

## 12. Acknowledgements

- MU-Glioma-Post dataset authors.
- [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/).
- Open-source frameworks and libraries: PyTorch, scikit-survival, scikit-learn, and nibabel.
