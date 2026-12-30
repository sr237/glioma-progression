"""Multimodal MRI/clinical fusion and Cox survival objective."""
import torch
import torch.nn as nn
from models.cnn3d import CNN3DEncoder, IN_CHANNELS, CNN_OUT_DIM
from models.lstm import TemporalLSTM, LSTM_HIDDEN
from models.clinical_mlp import ClinicalEncoder

class PredictionHead(nn.Module):
    """
    Fully-connected head that maps LSTM output → scalar log-risk score.

    The output is a raw unbounded scalar (no sigmoid/softmax/exp applied).
    This raw score is the log-risk value fed directly into the Cox PH loss.

    In survival analysis:
        - Higher score = higher predicted progression risk
        - The Breslow estimator (fit post-training) converts this to
          actual survival probabilities P(progression within X days)

    Architecture:
        LSTM_HIDDEN → 128 → ReLU → Dropout(0.3) → 1
    Converts fused MRI + clinical representation
    into Cox survival risk score.
    """

    def __init__(
        self,
        input_dim=384,
        hidden_dim=128,
        dropout=0.3,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.head(x)


class GliomaModel(nn.Module):
    """3-D CNN + LSTM + clinical MLP multimodal Cox survival model."""

    def __init__(self, num_clinical_features, cnn_out_dim=CNN_OUT_DIM,
                 lstm_hidden=LSTM_HIDDEN, clinical_hidden=128, dropout=0.3):
        super().__init__()
        self.cnn_encoder = CNN3DEncoder(in_channels=IN_CHANNELS, out_dim=cnn_out_dim)
        self.temporal_model = TemporalLSTM(
            input_size=cnn_out_dim, hidden_size=lstm_hidden, num_layers=1
        )
        self.clinical_encoder = ClinicalEncoder(
            input_dim=num_clinical_features, hidden_dim=clinical_hidden,
            output_dim=clinical_hidden, dropout=dropout
        )
        self.prediction_head = PredictionHead(
            input_dim=lstm_hidden + clinical_hidden, hidden_dim=128, dropout=dropout
        )

    def forward(self, x, seq_mask, clinical_feat):
        """Return one raw Cox log-risk score per patient, shape ``(B, 1)``."""
        if x.ndim != 6:
            raise ValueError(f"Expected MRI input (B,T,C,D,H,W), got {tuple(x.shape)}")
        batch, steps, channels, depth, height, width = x.shape
        if channels != IN_CHANNELS:
            raise ValueError(f"Expected {IN_CHANNELS} MRI/mask channels, got {channels}")
        volumes = x.reshape(batch * steps, channels, depth, height, width)
        scan_features = self.cnn_encoder(volumes).reshape(batch, steps, -1)
        mri_embedding = self.temporal_model(scan_features, seq_mask)
        clinical_embedding = self.clinical_encoder(clinical_feat)
        fused = torch.cat((mri_embedding, clinical_embedding), dim=1)
        return self.prediction_head(fused)


def cox_ph_loss(
    risk:  torch.Tensor,
    time:  torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """
    Negative partial log-likelihood of the Cox proportional hazards model.

    What this loss measures:
        For each patient i who experienced progression (event=1), the Cox loss
        asks: "Among all patients still at risk at time t_i (those with
        t_j >= t_i), how well does the model rank this patient's risk score
        above the others?"

        A perfect model → high risk for patients who progressed early.
        A random model → loss ≈ log(risk_set_size) for each event.

    Mathematical formulation (for a batch):
        L = -Σ_{i: event_i=1} [ risk_i - log Σ_{j: t_j ≥ t_i} exp(risk_j) ]

    Implementation:
        Sort patients by descending time → the risk set for patient i becomes
        a prefix of the sorted array. Then logcumsumexp gives the log-sum
        efficiently for all events in one pass.

    Normalisation:
        Divide by number of events so loss scale is consistent across batches
        with different event rates.

    Important constraints:
        - Requires at least 2 events per batch (checked in train_one_epoch)
        - Returns 0.0 if no events (batch skipped in training)
        - Assumes proportional hazards: risk ratio between any two patients
          is constant over time

    Reference:
        Cox (1972), "Regression Models and Life-Tables." JRSS-B, 34(2):187-220.

    Args:
        risk  : (B,) — raw log-risk scores from PredictionHead (squeezed)
        time  : (B,) — observed times in days
        event : (B,) — event indicators: 1.0=progression, 0.0=censored

    Returns:
        Scalar tensor — mean negative partial log-likelihood over events
    """
    risk  = risk.float()
    time  = time.float()
    event = event.float()

    # Return 0 if no events — gradient would be undefined
    if event.sum() == 0:
        return torch.tensor(0.0, requires_grad=True, device=risk.device)

    # Sort by descending time so risk set = prefix of sorted array
    order      = torch.argsort(time, descending=True)
    risk       = risk[order]
    event      = event[order]

    # logcumsumexp(risk)[i] = log Σ_{j ≤ i} exp(risk[j])
    # After descending sort: this equals log of risk set sum for each patient
    log_cumsum = torch.logcumsumexp(risk, dim=0)

    # Negative partial log-likelihood, summed over events only, then normalised
    loss = -torch.sum((risk - log_cumsum) * event)
    return loss / event.sum()
