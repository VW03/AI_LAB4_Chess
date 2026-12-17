import io
import json

import chess
import zstandard as zstd

K = 400.0           # centipawns -> winstkans: sigmoid(cp / K)
N_VALUE = 769       # 12 stuktypes x 64 velden + wie aan zet is
N_POLICY = 768      # zelfde, maar gezien vanuit de speler aan zet


def value_indices(board):
    idx = [((p.piece_type - 1) + (0 if p.color else 6)) * 64 + sq
           for sq, p in board.piece_map().items()]
    if board.turn == chess.WHITE:
        idx.append(768)
    return idx


def orient(board, square):
    """Spiegel het veld als zwart aan zet is."""
    return square if board.turn == chess.WHITE else square ^ 56


def policy_indices(board):
    return [((p.piece_type - 1) + (0 if p.color == board.turn else 6)) * 64 + orient(board, sq)
            for sq, p in board.piece_map().items()]


def read_lichess(path, n, stride=20):
    """Geeft (bord, centipawns vanuit wit, beste zet) uit de Lichess-evals."""
    count = skipped = 0
    with open(path, "rb") as f:
        stream = zstd.ZstdDecompressor().stream_reader(f, read_across_frames=True)
        reader = io.TextIOWrapper(stream, encoding="utf-8")
        try:
            for i, line in enumerate(reader):
                if i % stride:
                    continue
                try:  # 1 slechte lijn mag het inlezen niet stoppen
                    d = json.loads(line)
                    pv = max(d["evals"], key=lambda e: e["depth"])["pvs"][0]
                    if "cp" not in pv:
                        continue
                    board = chess.Board(d["fen"])
                    move = board.parse_uci(pv["line"].split()[0])
                except (ValueError, KeyError, IndexError):
                    skipped += 1
                    continue
                yield board, max(-1500, min(1500, pv["cp"])), move
                count += 1
                if count % 100_000 == 0:
                    print(f"{count} posities gelezen")
                if count >= n:
                    break
        except (zstd.ZstdError, UnicodeDecodeError) as error:
            print("lezen gestopt (afgebroken bestand?):", error)
    print(f"klaar met lezen: {count} posities, {skipped} lijnen overgeslagen")