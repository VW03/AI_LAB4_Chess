import chess
from chess import Board

from fiveaichess.utilities.utility import Utility


"""
Tapered (non-linear) evaluation.

Score is in centipawns (100 = one pawn) from WHITE's point of view:
high = good for white, low = good for black, 0 = equal.

Three ingredients:
  1. material      (with slightly different values in middlegame vs endgame)
  2. piece-square tables (where a piece stands matters)
  3. a game phase that smoothly blends the "middlegame" and "endgame" scores
"""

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


class TaperedUtility(Utility):

    def board_value(self, board: Board) -> float:
        mg = 0  # middlegame score (white - black)
        eg = 0  # endgame score    (white - black)
        phase = 0
        bishops = {chess.WHITE: 0, chess.BLACK: 0}

        for square, piece in board.piece_map().items():
            pt = piece.piece_type
            phase += PHASE_WEIGHT.get(pt, 0)

            if piece.color == chess.WHITE:
                # tables are drawn from white's view with rank 8 on top,
                # python-chess has a1 = 0, so flip the rank: square ^ 56
                idx = square ^ 56
                mg += MATERIAL_MG[pt] + PST_MG[pt][idx]
                eg += MATERIAL_EG[pt] + PST_EG[pt][idx]
            else:
                # black: the board is already "upside down" for black,
                # so the square index can be used directly, and we subtract
                mg -= MATERIAL_MG[pt] + PST_MG[pt][square]
                eg -= MATERIAL_EG[pt] + PST_EG[pt][square]

            if pt == chess.BISHOP:
                bishops[piece.color] += 1

        # bishop pair bonus
        if bishops[chess.WHITE] >= 2:
            mg += BISHOP_PAIR_MG
            eg += BISHOP_PAIR_EG
        if bishops[chess.BLACK] >= 2:
            mg -= BISHOP_PAIR_MG
            eg -= BISHOP_PAIR_EG

        # the "tapering": blend both scores according to the game phase
        mg_weight = phase / MAX_PHASE      # 1.0 = full middlegame, 0.0 = full endgame
        eg_weight = 1 - mg_weight          # the rest

        mg_part = mg * mg_weight
        eg_part = eg * eg_weight

        score = mg_part + eg_part
        return score