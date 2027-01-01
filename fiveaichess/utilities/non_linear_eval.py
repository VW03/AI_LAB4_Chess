""" deprecated
Tapered (non-linear) evaluation.

Score is in centipawns (100 = one pawn) from WHITE's point of view:
high = good for white, low = good for black, 0 = equal.

Three ingredients:
  1. material      (with slightly different values in middlegame vs endgame)
  2. piece-square tables (where a piece stands matters)
  3. a game phase that smoothly blends the "middlegame" and "endgame" scores
"""
import chess
from chess import Board
import fiveaichess.utilities.game_phases as gp
from fiveaichess.utilities.utility import Utility


class TaperedUtility(Utility):

    def board_value(self, board: Board) -> float:
        mg = 0  # middlegame score (white - black)
        eg = 0  # endgame score    (white - black)
        phase = 0
        bishops = {chess.WHITE: 0, chess.BLACK: 0}

        for square, piece in board.piece_map().items():
            pt = piece.piece_type
            phase += gp.PHASE_WEIGHT.get(pt, 0)

            if piece.color == chess.WHITE:
                # tables are drawn from white's view with rank 8 on top,
                # python-chess has a1 = 0, so flip the rank: square ^ 56
                idx = square ^ 56  # XOR with 56 (111000) flips the rank, keeps the file
                mg += gp.MATERIAL_MG[pt] + gp.PST_MG[pt][idx]
                eg += gp.MATERIAL_EG[pt] + gp.PST_EG[pt][idx]
            else:
                # black: the board is already "upside down" for black,
                # so the square index can be used directly, and we subtract
                mg -= gp.MATERIAL_MG[pt] + gp.PST_MG[pt][square]
                eg -= gp.MATERIAL_EG[pt] + gp.PST_EG[pt][square]

            if pt == chess.BISHOP:
                bishops[piece.color] += 1

        # bishop pair bonus
        if bishops[chess.WHITE] >= 2:
            mg += gp.BISHOP_PAIR_MG
            eg += gp.BISHOP_PAIR_EG
        if bishops[chess.BLACK] >= 2:
            mg -= gp.BISHOP_PAIR_MG
            eg -= gp.BISHOP_PAIR_EG

        # the "tapering": blend both scores according to the game phase
        mg_weight = phase / gp.MAX_PHASE  # 1.0 = full middlegame, 0.0 = full endgame
        eg_weight = 1 - mg_weight  # the rest

        mg_part = mg * mg_weight
        eg_part = eg * eg_weight

        score = mg_part + eg_part
        return score
