"""
Traint een klein neuraal netwerk als schaakevaluatie (PyTorch).

Gebruik:  python train_nn.py lichess_db_eval.jsonl.zst
Heeft train_tapered.py (parse_position) in dezelfde map nodig.

Invoer (769): 12 stuktypes x 64 velden, plus wie aan zet is.
Uitvoer: score vanuit wit, in eenheden van K centipawns.
"""
import io
import sys
from pathlib import Path

import chess
import numpy as np
import torch
import zstandard as zstd

from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from train_tapered import K, STRIDE, parse_position

N_POS = 2_000_000
BATCH = 4096
EPOCHS = 40
PATIENCE = 5
LR = 1e-3
N_INPUT = 769
PAD = N_INPUT          # opvulindex voor lege plaatsen
OUTPUT = Path(__file__).parent / "nn_weights.npz"
BASE_WEIGHTS = Path(__file__).parent / "tapered_weights.npz"


def active_inputs(board):
    """De indices van de invoerneuronen die 1 zijn (max. 33)."""
    idx = [((p.piece_type - 1) + (0 if p.color else 6)) * 64 + sq
           for sq, p in board.piece_map().items()]
    if board.turn == chess.WHITE:
        idx.append(768)
    return idx


def load(path):
    X = np.full((N_POS, 33), PAD, np.int16)
    Y = np.zeros(N_POS, np.float32)
    B = np.zeros(N_POS, np.float32)  # score van de lineaire eval
    base = LearnedTaperedUtility(BASE_WEIGHTS)
    n = 0
    with open(path, "rb") as f:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        try:
            for i, line in enumerate(reader):
                if i % STRIDE:
                    continue
                position = parse_position(line)
                if position is None:
                    continue
                board, cp = position
                idx = active_inputs(board)
                X[n, :len(idx)] = idx
                Y[n] = 1 / (1 + np.exp(-cp / K))
                B[n] = base.board_value(board) / K
                n += 1
                if n >= N_POS:
                    break
        except (zstd.ZstdError, ValueError):
            pass  # afgebroken bestand
    return torch.from_numpy(X[:n]).long(), torch.from_numpy(Y[:n]), torch.from_numpy(B[:n])


class EvalNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(N_INPUT, 128)
        self.layer2 = torch.nn.Linear(128, 32)
        self.layer3 = torch.nn.Linear(32, 1)
        # begin met correctie 0: het startpunt is dan exact de lineaire eval
        torch.nn.init.zeros_(self.layer3.weight)
        torch.nn.init.zeros_(self.layer3.bias)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x).squeeze(1)


def dense(idx):
    x = torch.zeros(len(idx), N_INPUT + 1, device=idx.device)
    x.scatter_(1, idx, 1.0)
    return x[:, :N_INPUT]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, B = load(sys.argv[1])
    split = int(0.95 * len(X))
    print(f"{len(X)} posities, device={device}, var(y)={Y.var().item():.4f}")

    model = EvalNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-6)
    val_x, val_y, val_b = X[split:], Y[split:].to(device), B[split:].to(device)
    with torch.no_grad():
        start = torch.mean((torch.sigmoid(val_b) - val_y) ** 2).item()
    print(f"baseline (lineaire eval) val loss: {start:.5f}")
    best, bad = float("inf"), 0

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(split)
        for i in range(0, split, BATCH):
            b = order[i:i + BATCH]
            pred = torch.sigmoid(B[b].to(device) + model(dense(X[b].to(device))))
            loss = torch.mean((pred - Y[b].to(device)) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(dense(part.to(device))) for part in val_x.split(BATCH)])
            val = torch.mean((torch.sigmoid(val_b + pred) - val_y) ** 2).item()
        print(f"epoch {epoch:2d}  val loss {val:.5f}")

        if val < best - 1e-6:
            best, bad = val, 0
            # bewaar als numpy: veel sneller tijdens het zoeken
            np.savez(OUTPUT, **{k.replace(".", "_"): v.cpu().numpy()
                                for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    print(f"beste val loss {best:.5f}, opgeslagen als {OUTPUT}")


if __name__ == "__main__":
    main()