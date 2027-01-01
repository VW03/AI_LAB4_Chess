"""
De netwerken: telkens 3 lineaire lagen met ReLU, zoals in de les."""
import numpy as np
import torch

from fiveaichess.utilities.features import N_POLICY, N_VALUE


class ValueNetwork(torch.nn.Module):
    """Bord -> correctie op de lineaire eval (in eenheden van K centipawns)."""

    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(N_VALUE, 384)
        self.layer2 = torch.nn.Linear(384, 192)
        self.layer3 = torch.nn.Linear(192, 1)
        torch.nn.init.zeros_(self.layer3.weight)  # start = exact de lineaire eval
        torch.nn.init.zeros_(self.layer3.bias)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x).squeeze(1)


class PolicyNetwork(torch.nn.Module):
    """Classificatie: van welk veld (64) en naar welk veld (64) gaat de beste zet?"""

    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(N_POLICY, 384)
        self.layer2 = torch.nn.Linear(384, 192)
        self.layer3 = torch.nn.Linear(192, 128)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)


def dense(index_lists, size, device="cpu"):
    x = torch.zeros(len(index_lists), size, device=device)
    for row, idx in enumerate(index_lists):
        x[row, idx] = 1.0
    return x


def save_npz(model, path):
    np.savez(path, **{k.replace(".", "_"): v.cpu().numpy() for k, v in model.state_dict().items()})


def load_npz(model, path):
    w = np.load(path)
    model.load_state_dict({k: torch.from_numpy(w[k.replace(".", "_")]) for k in model.state_dict()})


class NumpyNet:
    """Snelle forward pass tijdens het zoeken (enkel de actieve invoer optellen)."""

    def __init__(self, path):
        w = np.load(path)
        self.w1 = w["layer1_weight"].T.copy()
        self.b1 = w["layer1_bias"]
        self.w2, self.b2 = w["layer2_weight"], w["layer2_bias"]
        self.w3, self.b3 = w["layer3_weight"], w["layer3_bias"]

    def __call__(self, idx):
        a = np.maximum(self.w1[idx].sum(axis=0) + self.b1, 0)
        a = np.maximum(self.w2 @ a + self.b2, 0)
        return self.w3 @ a + self.b3
