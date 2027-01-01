import numpy as np
import chess
from pathlib import Path
from fiveaichess.utilities.utility import Utility

PHASE_WEIGHT = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
MAX_PHASE = 24


class LearnedTaperedUtility(Utility):
    def __init__(self, path=Path(__file__).parent / "tapered_weights.npz"):
        w = np.load(path)["w"]
        self.mg = w[:384].tolist()
        self.eg = w[384:768].tolist()
        self.bp_mg, self.bp_eg = float(w[768]), float(w[769])

    def board_value(self, board: chess.Board) -> float:
        mg = eg = 0.0
        phase = 0
        bw = bb = 0
        for sq, p in board.piece_map().items():
            pt = p.piece_type
            phase += PHASE_WEIGHT.get(pt, 0)
            base = (pt - 1) * 64
            if p.color == chess.WHITE:
                i = base + (sq ^ 56)
                mg += self.mg[i];
                eg += self.eg[i]
                bw += pt == chess.BISHOP
            else:
                i = base + sq
                mg -= self.mg[i];
                eg -= self.eg[i]
                bb += pt == chess.BISHOP
        if bw >= 2: mg += self.bp_mg; eg += self.bp_eg
        if bb >= 2: mg -= self.bp_mg; eg -= self.bp_eg
        f = min(phase, MAX_PHASE) / MAX_PHASE
        return f * mg + (1 - f) * eg
