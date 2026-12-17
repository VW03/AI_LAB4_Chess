from pathlib import Path

from fiveaichess.utilities.features import orient, policy_indices
from fiveaichess.utilities.model import NumpyNet


class Policy:
    def __init__(self, path=Path(__file__).parent / "policy_weights.npz"):
        self.net = NumpyNet(path)

    def scores(self, board, moves):
        out = self.net(policy_indices(board))
        return {m: float(out[orient(board, m.from_square)] + out[64 + orient(board, m.to_square)])
                for m in moves}
