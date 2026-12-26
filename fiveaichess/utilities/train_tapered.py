import io, json, sys
from pathlib import Path

import numpy as np
import chess
import zstandard as zstd
import fiveaichess.utilities.game_phases as gp

PTS = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
N_POS, STRIDE, K = 300_000, 20, 400.0


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# turn board into a list of numbers x
# 384 = 6 (piece types) * 64 (squares) = 384
def encode(board):
    """position[384]: +1 per wit stuk, -1 per zwart stuk (tabelindex zoals in je Utility)."""
    position = np.zeros(384, np.int8)

    # phase = game phase counter
    # for bishop pair bonus
    phase, bishop_w, bishop_b = 0, 0, 0

    for square, piece in board.piece_map().items():
        piece_type = piece.piece_type  # 1=pawn, 2=knight, 3=bishop, 4=rook, 5=queen, 6=king
        phase += gp.PHASE_WEIGHT.get(piece_type, 0)  # knights/bishops +1, rooks +2, queens +4; pawns/king +0
        if piece.color == chess.WHITE:
            # slot number = (piece block) * 64 + (square inside the table)
            #   (piece_type - 1) * 64  -> jumps to the block of this piece type (pawns 0-63, knights 64-127, ...)
            #   (square ^ 56)      -> flips the rank, so it matches the table that is drawn with rank 8 on top
            position[(piece_type - 1) * 64 + (square ^ 56)] += 1
            bishop_w += piece_type == chess.BISHOP
        else:
            position[(piece_type - 1) * 64 + square] -= 1
            bishop_b += piece_type == chess.BISHOP
    # bishop pair indicator: +1 if only white has two bishops, -1 if only black has,
    # 0 if both or neither (the bonuses cancel out)
    bishop_pair = int(bishop_w >= 2) - int(bishop_b >= 2)

    # cap the phase at 24 in case promotions created extra queens
    if phase > gp.MAX_PHASE:
        phase = gp.MAX_PHASE

    # turn the phase into a fraction: 1.0 = start position, 0.0 = bare endgame
    phase_position = phase / gp.MAX_PHASE

    # return the three things:
    #   position              -> the 384 piece numbers
    #   phase_position -> how far into the game we are
    #   bishop_pair             -> the bishop pair indicator
    return position, phase_position, bishop_pair

def load(path, n):
    board_positions, game_phases, bishop_pairs, target_vals = [], [], [], []
    with open(path, "rb") as f:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        try:
            for i, line in enumerate(reader):
                if i % STRIDE:
                    continue
                d = json.loads(line)
                pv = max(d["evals"], key=lambda e: e["depth"])["pvs"][0]
                if "cp" not in pv:
                    continue
                board = chess.Board(d["fen"])
                if board.is_check():
                    continue

                # NIEUW: sla onrustige posities over
                move = chess.Move.from_uci(pv["line"].split()[0])
                if board.is_capture(move) or move.promotion or board.gives_check(move):
                    continue

                # AANGEPAST: cp is al vanuit wit, dus niet omdraaien
                cp = max(-1500, min(1500, pv["cp"]))

                x, ph, bp = encode(board)
                board_positions.append(x)
                game_phases.append(ph)
                bishop_pairs.append(bp)
                target_vals.append(sigmoid(cp / K))
                if len(board_positions) >= n:
                    break
        except zstd.ZstdError:
            pass
    return (np.array(board_positions), np.array(game_phases, np.float32),
            np.array(bishop_pairs, np.float32), np.array(target_vals, np.float32))


def predict(X, ph, bp, w):
    xf = X.astype(np.float32)
    s = (xf * ph[:, None]) @ w[:384] + (xf * (1 - ph)[:, None]) @ w[384:768]
    s += bp * (ph * w[768] + (1 - ph) * w[769])
    return s


if __name__ == "__main__":
    X, PH, BP, Y = load(sys.argv[1], N_POS)
    print(f"{len(X)} posities, var(y)={Y.var():.4f}")
    split = int(0.95 * len(X))
    tr = slice(0, split);
    va = slice(split, None)

    # startwaarden = jouw handgemaakte tabellen
    w = np.zeros(770, np.float32)
    for k, pt in enumerate(PTS):
        w[k * 64:(k + 1) * 64] = np.array(gp.PST_MG[pt]) + gp.MATERIAL_MG[pt]
        w[384 + k * 64:384 + (k + 1) * 64] = np.array(gp.PST_EG[pt]) + gp.MATERIAL_EG[pt]
    w[768], w[769] = gp.BISHOP_PAIR_MG, gp.BISHOP_PAIR_EG
    w0 = w.copy()


    def val_loss(w):
        return np.mean((sigmoid(predict(X[va], PH[va], BP[va], w) / K) - Y[va]) ** 2)


    base_loss = val_loss(w)
    print("baseline (handgemaakt) val loss:", base_loss)

    m, v, t= np.zeros_like(w), np.zeros_like(w), 0
    lr = 0.5
    LAMBDA = 1e-7
    best, best_w = val_loss(w), w.copy()
    patience, bad = 8, 0
    for epoch in range(300):
        perm = np.random.permutation(split)
        for i in range(0, split, 4096):
            t += 1
            idx = perm[i:i + 4096]
            xf = X[idx].astype(np.float32)
            ph = PH[idx];
            bp = BP[idx];
            yb = Y[idx]
            s = predict(X[idx], ph, bp, w)
            p = sigmoid(s / K)
            g = 2 * (p - yb) * p * (1 - p) / K / len(idx)
            grad = np.concatenate([
                (xf * ph[:, None]).T @ g,
                (xf * (1 - ph)[:, None]).T @ g,
                [np.sum(g * bp * ph), np.sum(g * bp * (1 - ph))]]).astype(np.float32)
            grad += (2 * LAMBDA * (w - w0)).astype(np.float32)  # blijf dicht bij handgemaakt
            grad[5 * 64:6 * 64] = 0  # koning MG vast
            grad[384 + 5 * 64:384 + 6 * 64] = 0  # koning EG vast
            m = 0.9 * m + 0.1 * grad;
            v = 0.999 * v + 0.001 * grad ** 2
            w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        vl = val_loss(w)
        print(f"epoch {epoch}  val loss {vl:.5f}")
        if vl < best - 1e-6:
            best, best_w, bad = vl, w.copy(), 0
        else:
            bad += 1
            if bad >= patience:
                print("early stop")
                break

    diff = np.abs(best_w - w0)
    print("mean change:", diff.mean())
    print("max change: ", diff.max())
    print("val loss: baseline", base_loss, "-> best", best,
          f"({100 * (base_loss - best) / base_loss:.1f}% verbetering)")

    print("beste val loss:", best)
    out = Path(__file__).parent / "tapered_weights.npz"
    np.savez(out, w=best_w, w0=w0)
    print("opgeslagen als", out)

