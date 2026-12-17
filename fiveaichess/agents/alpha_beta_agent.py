import time
import random

import chess

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility
from fiveaichess.agents.opening_book import build_book_counts, OPENING_LINES

"""
alpha beta pruning chess agent op de minimax algoritme

"""
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10}
MATE_SCORE = 100000

class TimeUp(Exception):
    pass

class Node:
    def __init__(self, name, children=None, value=None):
        self.name = name
        self.children = children or []
        self.value = value

class AlphaBetaAgent(Agent):

    name = "AlphaBetaAgent"

    author = "group7"

    def __init__(self, utility: Utility, time_limit_move: float, policy=None):
        super().__init__(utility, time_limit_move)
        self.policy = policy      # optioneel netwerk voor ordening en pruning
        self.table = {}           # transposition table: stelling -> (diepte, score, type, zet)
        self.deadline = 0.0
        self.nodes = 0
        self.book = build_book_counts(OPENING_LINES)


    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        # opening book: only in the first moves, otherwise search
        if board.fullmove_number <= 10:
            moves_here = self.book.get(board.epd())  # e.g. {"e2e4": 6, "d2d4": 4}
            if moves_here:
                moves = list(moves_here.keys())
                weights = list(moves_here.values())
                chosen = random.choices(moves, weights=weights)[0]
                move = chess.Move.from_uci(chosen)
                if move in board.legal_moves:
                    return move

        board = board.copy()
        start_time = time.time()
        self.deadline = start_time + self.time_limit_move * 0.9  # kleine marge
        self.nodes = 0
        self.table.clear()

        legal = list(board.legal_moves)
        best_move = legal[0]
        depth = 1

        while True:
            try:
                move, score = self.search_root(board, depth)
                if move is not None:
                    best_move = move
                # forced mate gevonden: dieper zoeken heeft geen zin
                if abs(score) >= MATE_SCORE - 100:
                    break
            except TimeUp:
                break  # gebruik het resultaat van de laatste volledige diepte
            depth += 1
            if depth > 64:
                break

        return best_move


    # ---------- zoeken ----------
    def search_root(self, board: Board, depth: int):
        alpha, beta = -float("inf"), float("inf")
        best_move, best_score = None, -float("inf")

        entry = self.table.get(board._transposition_key())
        first = entry[3] if entry else None
        for move in self.ordered_moves(board, first=first, policy=self.policy):
            board.push(move)
            try:
                score = -self.minimax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)

        self.table[board._transposition_key()] = (depth, best_score, "exact", best_move)
        return best_move, best_score

    def minimax(self, board: Board, depth: int, alpha: float, beta: float, ply: int,
                excluded: Move = None) -> float:
        self.check_time()

        if board.is_checkmate():
            return -MATE_SCORE + ply
        if board.is_stalemate() or board.is_insufficient_material() \
                or board.is_repetition(2):
            return 0

        if depth <= 0:
            return self.quiescence(board, alpha, beta)

        key = board._transposition_key()
        entry = self.table.get(key)
        tt_move = entry[3] if entry else None
        if entry and excluded is None and entry[0] >= depth and abs(entry[1]) < MATE_SCORE - 100:
            _, score, flag, _ = entry
            if flag == "exact" or (flag == "lower" and score >= beta) \
                    or (flag == "upper" and score <= alpha):
                return score

        # singular extension: is de TT-zet veel beter dan al de rest? zoek hem dan dieper
        extend = None
        if (excluded is None and depth >= 4 and ply < 20 and tt_move and entry[2] != "upper"
                and entry[0] >= depth - 2 and abs(entry[1]) < MATE_SCORE - 100):
            limit = entry[1] - 25 * depth
            others = self.minimax(board, (depth - 1) // 2, limit - 1, limit, ply, tt_move)
            if others < limit:
                extend = tt_move

        original_alpha = alpha
        best, best_move = -float("inf"), None
        in_check = board.is_check()
        # het policynetwerk is enkel de moeite hoger in de boom
        policy = self.policy if depth >= 3 else None
        for i, move in enumerate(self.ordered_moves(board, first=tt_move, policy=policy)):
            if move == excluded:
                continue
            quiet = not (board.is_capture(move) or move.promotion or board.gives_check(move))
            new_depth = depth - 1 + (move == extend)
            board.push(move)
            try:
                # pruning: late, rustige zetten eerst ondieper bekijken
                if policy and i >= 6 and quiet and not in_check:
                    score = -self.minimax(board, new_depth - 1, -alpha - 1, -alpha, ply + 1)
                    if score > alpha:  # toch goed: volledig opnieuw zoeken
                        score = -self.minimax(board, new_depth, -beta, -alpha, ply + 1)
                else:
                    score = -self.minimax(board, new_depth, -beta, -alpha, ply + 1)
            finally:
                board.pop()

            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        if best_move is None:      # enkel de uitgesloten zet was legaal
            return alpha
        if excluded is None:
            flag = "lower" if best >= beta else "upper" if best <= original_alpha else "exact"
            self.table[key] = (depth, best, flag, best_move)
        return best

    def quiescence(self, board: Board, alpha: float, beta: float) -> float:
        self.check_time()
        stand_pat = self.evaluate(board)
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)

        for move in self.ordered_moves(board, captures_only=True):
            board.push(move)
            try:
                score = -self.quiescence(board, -beta, -alpha)
            finally:
                board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    # ---------- hulpfuncties ----------
    def evaluate(self, board: Board) -> float:
        """Utility is vanuit wit gezien; negamax heeft de score vanuit de speler aan zet nodig."""
        value = self.utility.board_value(board)
        return value if board.turn == chess.WHITE else -value

    def ordered_moves(self, board: Board, captures_only: bool = False,
                      first: Move = None, policy=None):
        """Move ordering: goede zetten eerst => veel meer cutoffs."""

        def score(move: Move) -> int:
            s = 0
            if board.is_capture(move):
                victim = board.piece_type_at(move.to_square)
                attacker = board.piece_type_at(move.from_square)
                if victim is None:  # en passant
                    victim = chess.PAWN
                s += 10 * PIECE_VALUE[victim] - PIECE_VALUE[attacker] + 100  # MVV-LVA
            if move.promotion:
                s += 90 + PIECE_VALUE.get(move.promotion, 0)
            if board.gives_check(move):
                s += 50
            return s

        moves = board.generate_legal_captures() if captures_only else board.legal_moves
        moves = list(moves)
        hints = policy.scores(board, moves) if policy else {}
        # volgorde: TT-zet, dan tactische zetten, dan wat het netwerk verkiest
        return sorted(moves, key=lambda m: (m == first, score(m), hints.get(m, 0)), reverse=True)

    def check_time(self):
        self.nodes += 1
        if self.nodes % 256 == 0 and time.time() > self.deadline:
            raise TimeUp()