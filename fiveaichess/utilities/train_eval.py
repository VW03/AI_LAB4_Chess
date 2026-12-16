import json, io, sys
import numpy as np
import chess
import zstandard as zstd

N_POS = 300_000

def features(board: chess.Board) -> np.ndarray:
    x = np.zeros(768, dtype=np.float32)
    for sq, piece in board.piece_map().items():
        idx = (piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)) * 64 + sq
        x[idx] = 1.0
    return x

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def load(path, n):
    X, y = [], []
    with open(path, "rb") as f:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        try:
            for line in reader:
                d = json.loads(line)
                ev = max(d["evals"], key=lambda e: e["depth"])
                pv = ev["pvs"][0]
                if "cp" not in pv:
                    continue
                board = chess.Board(d["fen"])
                if board.is_check():
                    continue
                cp = pv["cp"] if board.turn == chess.WHITE else -pv["cp"]
                X.append(features(board))
                y.append(sigmoid(cp / 400))
                if len(X) >= n:
                    break
        except zstd.ZstdError:
            pass
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

if __name__ == "__main__":
    X, y = load(sys.argv[1], N_POS)
    print(f"{len(X)} posities geladen")
    split = int(0.95 * len(X))
    Xtr, ytr, Xva, yva = X[:split], y[:split], X[split:], y[split:]

    w = np.zeros(768, dtype=np.float32)
    b = 0.0
    lr = 0.05
    m, v = np.zeros_like(w), np.zeros_like(w)
    mb, vb = 0.0, 0.0
    t = 0

    for epoch in range(30):
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(Xtr), 4096):
            t += 1
            idx = perm[i:i + 4096]
            xb, yb = Xtr[idx], ytr[idx]
            p = sigmoid((xb @ w + b) / 4)
            g = 2 * (p - yb) * p * (1 - p) / 4 / len(idx)
            gw, gb = xb.T @ g, g.sum()
            m = 0.9 * m + 0.1 * gw;   v = 0.999 * v + 0.001 * gw ** 2
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
            w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        val = np.mean((sigmoid((Xva @ w + b) / 4) - yva) ** 2)
        print(f"epoch {epoch}  val loss {val:.5f}")

    np.save("pst_weights.npy", w.reshape(12, 64))
    print("witte dame gem.:", w.reshape(12, 64)[4].mean(), " zwarte dame gem.:", w.reshape(12, 64)[10].mean())