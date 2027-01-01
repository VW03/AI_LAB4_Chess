"""deprecated
Stap 1, deep learning: leer de evaluatie uit Lichess-evals.
python -m fiveaichess.utilities.train_value data.jsonl.zst [aantal]
"""
import sys
from pathlib import Path

import torch

from fiveaichess.utilities.features import K, N_VALUE, read_lichess, value_indices
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from fiveaichess.utilities.model import ValueNetwork, dense, save_npz

HERE = Path(__file__).parent


def main():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = LearnedTaperedUtility(HERE / "tapered_weights.npz")
    X, Y, B = [], [], []
    for board, cp, move in read_lichess(sys.argv[1], n):
        if board.is_check() or board.is_capture(move) or move.promotion or board.gives_check(move):
            continue  # onrustige stellingen: dat is werk voor de zoekboom
        X.append(value_indices(board))
        Y.append(cp / K)
        B.append(base.board_value(board) / K)
    Y = torch.sigmoid(torch.tensor(Y, dtype=torch.float32)).to(device)
    B = torch.tensor(B, dtype=torch.float32).to(device)
    split = int(0.95 * len(X))

    model = ValueNetwork().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    # leersnelheid verlagen zodra de val loss niet meer daalt
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=1)

    def loss_of(ids):
        x = dense([X[i] for i in ids], N_VALUE, device)
        return torch.mean((torch.sigmoid(B[ids] + model(x)) - Y[ids]) ** 2)

    def val_loss():
        with torch.no_grad():
            parts = torch.arange(split, len(X)).split(4096)
            return sum(loss_of(p.tolist()).item() * len(p) for p in parts) / (len(X) - split)

    best, bad = val_loss(), 0
    save_npz(model, HERE / "nn_weights_new.npz")
    print(f"{len(X)} posities, baseline (lineair) val loss {best:.5f}")
    for epoch in range(40):
        for batch in torch.randperm(split).split(4096):
            loss = loss_of(batch.tolist())
            opt.zero_grad()
            loss.backward()  # backpropagation: gradienten
            opt.step()  # gewichten aanpassen
        val = val_loss()
        scheduler.step(val)
        print(f"epoch {epoch:2d}  val loss {val:.5f}")
        if val < best - 1e-6:
            best, bad = val, 0
            save_npz(model, HERE / "nn_weights_new.npz")
        else:
            bad += 1
            if bad >= 5:
                break


if __name__ == "__main__":
    main()
