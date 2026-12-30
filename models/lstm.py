"""Masked LSTM encoder for chronological MRI feature sequences."""
import torch
import torch.nn as nn
CNN_OUT_DIM = 128
LSTM_HIDDEN = 256

class TemporalLSTM(nn.Module):
    """
    Single-layer LSTM that models tumor evolution across longitudinal timepoints.

    The LSTM receives a sequence of spatial feature vectors (one per timepoint)
    and learns temporal patterns such as:
        - Tumor growth acceleration
        - Stabilisation after treatment
        - Emergence of new enhancing regions
        - Pattern shifts between sub-regions over time

    Input  : (B, T, CNN_OUT_DIM) — sequence of per-timepoint feature vectors
    Output : (B, LSTM_HIDDEN)    — final hidden state (summary of full sequence)

    The final hidden state h_n captures the patient's full temporal trajectory
    and is passed to the prediction head for survival risk estimation.

    Args:
        input_size     : Dimension of each input step (= CNN_OUT_DIM)
        hidden_size    : LSTM hidden state dimension (= LSTM_HIDDEN)
        num_layers     : Number of stacked LSTM layers (1 is sufficient here)
        input_dropout  : Dropout applied to input sequence before LSTM
    """

    def __init__(
        self,
        input_size:    int   = CNN_OUT_DIM,
        hidden_size:   int   = LSTM_HIDDEN,
        num_layers:    int   = 1,
        input_dropout: float = 0.2,
    ):
        super().__init__()
        self.input_drop = nn.Dropout(p=input_dropout)
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,    # Input shape: (B, T, F) not (T, B, F)
            dropout     = 0.0,     # Inter-layer dropout only useful for num_layers > 1
        )

    def forward(self, x: torch.Tensor, seq_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x : (B, T, input_size) — sequence of spatial feature vectors

        Returns:
            (B, hidden_size) — final LSTM hidden state (temporal summary)
        """
        x = self.input_drop(x)
        if seq_mask is None:
            _, (h_n, _) = self.lstm(x)
        else:
            lengths = seq_mask.to(dtype=torch.long).sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)
        return h_n[-1]   # Last valid scan's longitudinal representation
