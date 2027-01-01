"""
Random search over the training hyperparameters of train_tapered.py.
Does NOT change train_tapered.py: it imports encode / predict / load / sigmoid from it
and repeats its training loop with the settings as parameters.

Put this file in the same folder as train_tapered.py and game_phases.py.

usage:  python tune_tapered.py data.jsonl.zst [--trials 30] [--n 150000] [--stride 20]
                                              [--epochs 40] [--final-epochs 300] [--seed 0]

1. reads the positions ONCE (cached in a .npz, so reruns skip the slow part)
2. trial 0 = your current settings (the reference), then N random settings
3. every trial trains with a short budget and is judged on the SAME validation set
4. prints a ranking, retrains the best settings fully and saves tapered_weights_tuned.npz
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import train_tapered as tt          # your file: encode, predict, load, sigmoid, PTS, gp

HERE = Path(__file__).parent
K_EVAL = 400.0                      # validation labels ALWAYS use this (same as your script)

# The settings. The first dict is exactly what your train_tapered.py uses right now.
#   lr           Adam step size
#   lam          pull back towards your hand-made weights (0 = no pull)
#   k            sigmoid scale of the TRAINING labels: label = sigmoid(cp / k)
#   max_cp       training positions with |cp| above this are dropped (almost decided games)
#   freeze_king  True = king tables are not learned (what your script does now)
#   batch        mini-batch size
#   lr_decay     lr is multiplied by this after every epoch (1.0 = constant)
CURRENT = dict(lr=0.266, lam=1e-6, k=400.0, max_cp=1500, freeze_king=True,
               batch=2048, lr_decay=0.97)


def sample_params(rng):
    """One random set of settings. Edit the ranges here to change the search."""
    return dict(
        lr=float(10 ** rng.uniform(np.log10(0.005), np.log10(0.5))),   # log-uniform 0.005 .. 0.5
        lam=float(rng.choice([0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])),
        k=float(rng.choice([250, 350, 400, 500, 650])),
        max_cp=int(rng.choice([1500, 1000, 600])),
        freeze_king=bool(rng.choice([True, False])),
        batch=int(rng.choice([1024, 2048, 4096, 8192])),
        lr_decay=float(rng.choice([1.0, 0.97, 0.9])),
    )


def get_data(path, n, stride):
    """Uses YOUR load(). Returns X, PH, BP, Y and CP (the centipawn value, recovered from Y)."""
    # to only read the 150 000 positions once when doing multiple hyperparam_tuning runs
    cache = HERE / f"positions{n}{stride}.npz"
    if cache.exists():
        print("loading cached positions:", cache)
        z = np.load(cache)
        return z["X"], z["PH"], z["BP"], z["Y"]
    print("reading positions from the dataset (slow, only once)...")
    tt.STRIDE = stride                         # your load() reads this global
    X, PH, BP, Y = tt.load(path, n)
    np.savez_compressed(cache, X=X, PH=PH, BP=BP, Y=Y)
    return X, PH, BP, Y


def train_one(data, params, max_epochs, patience, seed):
    """Your training loop, with the settings taken from `params`. Returns best_w, best_val, epochs, w0."""
    X, PH, BP, Y = data
    rng = np.random.default_rng(seed)
    split = int(0.95 * len(X))
    va = slice(split, None)

    # your labels are Y = sigmoid(cp / 400), so the centipawn value can be recovered exactly
    y_clipped = np.clip(Y, 1e-6, 1 - 1e-6)
    CP = tt.K * np.log(y_clipped / (1 - y_clipped))

    # fixed validation labels (identical to your script's) -> every setting is judged fairly
    y_val = Y[va]

    # training positions and labels depend on the settings
    K = params["k"]
    keep = np.abs(CP[:split]) <= params["max_cp"] + 1e-3
    train_idx = np.arange(split)[keep]
    y_train = tt.sigmoid(CP / K)

    # start values = your hand-made tables
    w = np.zeros(770, np.float32)
    for k, pt in enumerate(tt.PTS):
        w[k * 64:(k + 1) * 64] = np.array(tt.gp.PST_MG[pt]) + tt.gp.MATERIAL_MG[pt]
        w[384 + k * 64:384 + (k + 1) * 64] = np.array(tt.gp.PST_EG[pt]) + tt.gp.MATERIAL_EG[pt]
    w[768], w[769] = tt.gp.BISHOP_PAIR_MG, tt.gp.BISHOP_PAIR_EG
    w0 = w.copy()

    def val_loss(w):
        return np.mean((tt.sigmoid(tt.predict(X[va], PH[va], BP[va], w) / K_EVAL) - y_val) ** 2)

    m, v, t = np.zeros_like(w), np.zeros_like(w), 0
    lr = params["lr"]
    best, best_w, bad = val_loss(w), w.copy(), 0
    epochs_run = 0
    for epoch in range(max_epochs):
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), params["batch"]):
            t += 1
            idx = perm[i:i + params["batch"]]
            xf = X[idx].astype(np.float32)
            ph = PH[idx]; bp = BP[idx]; yb = y_train[idx]
            s = tt.predict(X[idx], ph, bp, w)
            p = tt.sigmoid(s / K)
            g = 2 * (p - yb) * p * (1 - p) / K / len(idx)
            grad = np.concatenate([
                (xf * ph[:, None]).T @ g,
                (xf * (1 - ph)[:, None]).T @ g,
                [np.sum(g * bp * ph), np.sum(g * bp * (1 - ph))]]).astype(np.float32)
            grad += (2 * params["lam"] * (w - w0)).astype(np.float32)   # stay close to hand-made
            if params["freeze_king"]:
                grad[5 * 64:6 * 64] = 0              # king MG fixed
                grad[384 + 5 * 64:384 + 6 * 64] = 0  # king EG fixed
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        lr *= params["lr_decay"]
        epochs_run = epoch + 1
        vl = val_loss(w)
        if vl < best - 1e-6:
            best, best_w, bad = vl, w.copy(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_w, best, epochs_run, w0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40, help="epoch budget per trial")
    ap.add_argument("--final-epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = get_data(args.dataset, args.n, args.stride)
    print(f"{len(data[0])} positions\n")

    rng = np.random.default_rng(args.seed)
    trials = [dict(CURRENT)] + [sample_params(rng) for _ in range(args.trials)]

    results = []
    for i, params in enumerate(trials):
        t0 = time.time()
        _, val, epochs, _ = train_one(data, params, args.epochs, patience=4, seed=args.seed)
        results.append(dict(trial=i, val_loss=float(val), epochs=epochs, params=params))
        tag = " (current settings)" if i == 0 else ""
        print(f"trial {i:2d}  val {val:.6f}  epochs {epochs:2d}  {time.time() - t0:5.0f}s{tag}")
        (HERE / "tuning_results.json").write_text(json.dumps(results, indent=1))

    ranking = sorted(results, key=lambda r: r["val_loss"])
    print("\n=== top 5 (lower val loss = better) ===")
    for r in ranking[:5]:
        print(f"val {r['val_loss']:.6f}  trial {r['trial']:2d}  {r['params']}")
    print(f"\ncurrent settings: val {results[0]['val_loss']:.6f}")

    # retrain the winner properly (long budget, normal patience) and save it
    best = ranking[0]["params"]
    print("\nretraining the best settings fully...")
    best_w, best_val, _, w0 = train_one(data, best, args.final_epochs, patience=8, seed=args.seed)
    out = HERE / "tapered_weights_tuned.npz"
    np.savez(out, w=best_w, w0=w0)
    (HERE / "tuned_params.json").write_text(json.dumps(best, indent=1))
    change = np.abs(best_w - w0)
    print("final val loss:", best_val, "| saved as", out)
    print("mean change:", change.mean(), "| max change:", change.max())

    # piece values of the tuned weights
    for i, name in enumerate("pawn knight bishop rook queen".split()):
        a, b = i * 64, (i + 1) * 64
        mg = best_w[a:b][8:56] if i == 0 else best_w[a:b]
        eg = best_w[384+a:384+b][8:56] if i == 0 else best_w[384+a:384+b]
        print(f"{name:7s} mg {mg.mean():6.0f}   eg {eg.mean():6.0f}")

    # same best settings, only lam changes
    print("\nlam sweep")
    for lam in [0, 1e-9, 1e-8, 1e-7, 1e-6]:
        w, val, epochs, start = train_one(data, dict(best, lam=lam), args.final_epochs, patience=8, seed=args.seed)
        print(f"lam {lam:g}  val {val:.6f}  epochs {epochs}  mean change {np.abs(w - start).mean():.0f}")


if __name__ == "__main__":
    main()
