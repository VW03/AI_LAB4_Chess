"""
Stap 3, deep learning voor pruning: voorspel de beste zet.
python -m fiveaichess.utilities.train_policy data.jsonl.zst [aantal]
"""
import sys
from pathlib import Path

import torch

from fiveaichess.utilities.features import N_POLICY, orient, policy_indices, read_lichess
from fiveaichess.utilities.model import PolicyNetwork, dense, save_npz

HERE = Path(__file__).parent


def main():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, F, T = [], [], []
    for board, _, move in read_lichess(sys.argv[1], n):
        X.append(policy_indices(board))
        F.append(orient(board, move.from_square))
        T.append(orient(board, move.to_square))
    F, T = torch.tensor(F, device=device), torch.tensor(T, device=device)
    split = int(0.95 * len(X))

    model = PolicyNetwork().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    ce = torch.nn.functional.cross_entropy

    def loss_of(ids):
        out = model(dense([X[i] for i in ids], N_POLICY, device))
        return ce(out[:, :64], F[ids]) + ce(out[:, 64:], T[ids])

    best, bad = float("inf"), 0
    for epoch in range(30):
        for batch in torch.randperm(split).split(1024):
            loss = loss_of(batch.tolist())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            parts = torch.arange(split, len(X)).split(4096)
            val = sum(loss_of(p.tolist()).item() * len(p) for p in parts) / (len(X) - split)
        print(f"epoch {epoch:2d}  val loss {val:.4f}")
        if val < best - 1e-4:
            best, bad = val, 0
            save_npz(model, HERE / "policy_weights.npz")
        else:
            bad += 1
            if bad >= 3:
                break


if __name__ == "__main__":
    main()
