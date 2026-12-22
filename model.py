"""PyTorch activity classifier. The model expects unstandardized feature rows."""

import torch
from torch import nn

from pose import LABELS, NAMES, ROOT


class ActivityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(NAMES)))
        self.register_buffer("scale", torch.ones(len(NAMES)))
        self.layers = nn.Sequential(
            nn.Linear(len(NAMES), 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        standardized = ((x - self.mean) / self.scale).clamp(-4, 4)
        return self.layers(standardized).squeeze(-1)


def load_model(path=ROOT / "results/activity.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["features"] != NAMES or checkpoint["classes"] != list(LABELS):
        raise ValueError("Incompatible feature or class order")
    model = ActivityNet()
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def metrics(y, scores):
    """Rows are true labels, columns are predictions. Walking is positive."""
    pred = (scores >= 0.5).long()
    cm = torch.bincount(2 * y.long() + pred, minlength=4).view(2, 2)
    out = {"n": len(y), "accuracy": cm.trace().item() / len(y), "matrix": cm.tolist()}
    for i, label in enumerate(LABELS):
        tp = cm[i, i].item()
        n_true, n_pred = cm[i].sum().item(), cm[:, i].sum().item()
        out[label] = {
            "precision": tp / max(1, n_pred),
            "recall": tp / max(1, n_true),
            "f1": 2 * tp / max(1, n_pred + n_true),
            "support": n_true,
        }
    out["macro_f1"] = sum(out[k]["f1"] for k in LABELS) / 2
    return out
