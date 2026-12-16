import io, json, sys
import numpy as np
import chess
import zstandard as zstd

# ---------- 1. material (middlegame, endgame) ----------
# Not a fixed number per piece: pawns and rooks gain value in the endgame,
# knights and bishops lose a bit (less room to manoeuvre).
MATERIAL_MG = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
               chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
MATERIAL_EG = {chess.PAWN: 120, chess.KNIGHT: 300, chess.BISHOP: 320,
               chess.ROOK: 530, chess.QUEEN: 920, chess.KING: 0}

BISHOP_PAIR_MG = 30
BISHOP_PAIR_EG = 50

# ---------- 2. piece-square tables ----------
# Written the way you SEE the board from white's side: first row = rank 8,
# last row = rank 1. (Classic "simplified evaluation function" tables.)
PAWN_MG = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0]
# endgame: a far-advanced pawn is about to promote, so reward it heavily
PAWN_EG = [
     0,  0,  0,  0,  0,  0,  0,  0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    20, 20, 20, 20, 20, 20, 20, 20,
    10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10,
     0,  0,  0,  0,  0,  0,  0,  0]
KNIGHT = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50]
BISHOP = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20]
ROOK = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0]
QUEEN = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20]
# middlegame: hide behind the pawns (castled)
KING_MG = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20]
# endgame: go to the centre, the king becomes an attacking piece
KING_EG = [
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50]

PST_MG = {chess.PAWN: PAWN_MG, chess.KNIGHT: KNIGHT, chess.BISHOP: BISHOP,
          chess.ROOK: ROOK, chess.QUEEN: QUEEN, chess.KING: KING_MG}
PST_EG = {chess.PAWN: PAWN_EG, chess.KNIGHT: KNIGHT, chess.BISHOP: BISHOP,
          chess.ROOK: ROOK, chess.QUEEN: QUEEN, chess.KING: KING_EG}

# ---------- 3. game phase ----------
# Every non-pawn piece on the board adds "middlegame-ness".
# Start position: 4 knights/bishops (1) + 4 rooks (2) + 2 queens (4) = 24.
PHASE_WEIGHT = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
MAX_PHASE = 24

PTS = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
N_POS, STRIDE, K = 300_000, 20, 400.0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def encode(board):
    """x[384]: +1 per wit stuk, -1 per zwart stuk (tabelindex zoals in je Utility)."""
    x = np.zeros(384, np.int8)
    phase, bw, bb = 0, 0, 0
    for sq, p in board.piece_map().items():
        pt = p.piece_type
        phase += PHASE_WEIGHT.get(pt, 0)
        if p.color == chess.WHITE:
            x[(pt - 1) * 64 + (sq ^ 56)] += 1
            bw += pt == chess.BISHOP
        else:
            x[(pt - 1) * 64 + sq] -= 1
            bb += pt == chess.BISHOP
    bp = int(bw >= 2) - int(bb >= 2)
    return x, min(phase, MAX_PHASE) / MAX_PHASE, bp

def load(path, n):
    X, PH, BP, Y = [], [], [], []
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
                cp = pv["cp"] if board.turn == chess.WHITE else -pv["cp"]
                cp = max(-1500, min(1500, cp))
                x, ph, bp = encode(board)
                X.append(x); PH.append(ph); BP.append(bp); Y.append(sigmoid(cp / K))
                if len(X) >= n:
                    break
        except zstd.ZstdError:
            pass
    return (np.array(X), np.array(PH, np.float32),
            np.array(BP, np.float32), np.array(Y, np.float32))

def predict(X, ph, bp, w):
    xf = X.astype(np.float32)
    s = (xf * ph[:, None]) @ w[:384] + (xf * (1 - ph)[:, None]) @ w[384:768]
    s += bp * (ph * w[768] + (1 - ph) * w[769])
    return s

if __name__ == "__main__":
    X, PH, BP, Y = load(sys.argv[1], N_POS)
    print(f"{len(X)} posities, var(y)={Y.var():.4f}")
    split = int(0.95 * len(X))
    tr = slice(0, split); va = slice(split, None)

    # startwaarden = jouw handgemaakte tabellen
    w = np.zeros(770, np.float32)
    for k, pt in enumerate(PTS):
        w[k*64:(k+1)*64]         = np.array(PST_MG[pt]) + MATERIAL_MG[pt]
        w[384+k*64:384+(k+1)*64] = np.array(PST_EG[pt]) + MATERIAL_EG[pt]
    w[768], w[769] = BISHOP_PAIR_MG, BISHOP_PAIR_EG
    w0 = w.copy()

    def val_loss(w):
        return np.mean((sigmoid(predict(X[va], PH[va], BP[va], w) / K) - Y[va]) ** 2)

    print("baseline (handgemaakt) val loss:", val_loss(w))   # dit getal moet je verslaan

    m, v, t, lr = np.zeros_like(w), np.zeros_like(w), 0, 0.5
    best, best_w = val_loss(w), w.copy()
    for epoch in range(30):
        perm = np.random.permutation(split)
        for i in range(0, split, 4096):
            t += 1
            idx = perm[i:i + 4096]
            xf = X[idx].astype(np.float32); ph = PH[idx]; bp = BP[idx]; yb = Y[idx]
            s = predict(X[idx], ph, bp, w)
            p = sigmoid(s / K)
            g = 2 * (p - yb) * p * (1 - p) / K / len(idx)
            grad = np.concatenate([
                (xf * ph[:, None]).T @ g,
                (xf * (1 - ph)[:, None]).T @ g,
                [np.sum(g * bp * ph), np.sum(g * bp * (1 - ph))]]).astype(np.float32)
            m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
            w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        vl = val_loss(w)
        print(f"epoch {epoch}  val loss {vl:.5f}")
        if vl < best:
            best, best_w = vl, w.copy()

    print("beste val loss:", best)
    np.savez("tapered_weights.npz", w=best_w, w0=w0)