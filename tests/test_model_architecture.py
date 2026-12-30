"""Synthetic interface checks for the multimodal Cox model (no dataset use)."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cnn3d import CNN3DEncoder
from models.clinical_mlp import ClinicalEncoder
from models.fusion_model import GliomaModel
from models.lstm import TemporalLSTM
from models.fusion_model import cox_ph_loss


class ModelArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.volumes = torch.randn(2, 8, 16, 16, 16)
        self.sequence = torch.randn(2, 3, 8, 16, 16, 16)
        self.mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.float32)
        self.clinical = torch.randn(2, 5)

    def test_independent_encoders(self):
        self.assertEqual(CNN3DEncoder(out_dim=24)(self.volumes).shape, (2, 24))
        self.assertEqual(TemporalLSTM(input_size=24, hidden_size=12)(torch.randn(2, 3, 24), self.mask).shape, (2, 12))
        self.assertEqual(ClinicalEncoder(5, hidden_dim=10, output_dim=8).eval()(self.clinical).shape, (2, 8))

    def test_complete_model_and_cox_loss(self):
        model = GliomaModel(num_clinical_features=5, cnn_out_dim=24, lstm_hidden=12, clinical_hidden=8).eval()
        with torch.no_grad():
            risk = model(self.sequence, self.mask, self.clinical)
        self.assertEqual(risk.shape, (2, 1))
        loss = cox_ph_loss(risk.flatten(), torch.tensor([90.0, 140.0]), torch.tensor([1.0, 0.0]))
        self.assertTrue(torch.isfinite(loss).item())

    def test_checkpoint_round_trip(self):
        model = GliomaModel(num_clinical_features=5, cnn_out_dim=24, lstm_hidden=12, clinical_hidden=8).eval()
        with torch.no_grad():
            expected = model(self.sequence, self.mask, self.clinical)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic_checkpoint.pt"
            torch.save({"model": model.state_dict(), "epoch": 1}, path)
            restored = GliomaModel(num_clinical_features=5, cnn_out_dim=24, lstm_hidden=12, clinical_hidden=8).eval()
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored.load_state_dict(checkpoint["model"])
            with torch.no_grad():
                actual = restored(self.sequence, self.mask, self.clinical)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
