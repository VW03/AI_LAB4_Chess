"""deprecated"""
from pathlib import Path

import chess

from fiveaichess.utilities.features import K, value_indices
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from fiveaichess.utilities.model import NumpyNet
from fiveaichess.utilities.utility import Utility

HERE = Path(__file__).parent


class NeuralUtility(Utility):
    """Lineaire eval + correctie van het netwerk; centipawns vanuit wit."""

    def __init__(self, path=HERE / "nn_weights.npz"):
        self.base = LearnedTaperedUtility(HERE / "tapered_weights.npz")
        self.net = NumpyNet(path)

    def board_value(self, board: chess.Board) -> float:
        return self.base.board_value(board) + float(self.net(value_indices(board))[0]) * K
