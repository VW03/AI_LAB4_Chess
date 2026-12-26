"""AlphaBetaAgent with a stronger search. Evaluation and opening book are unchanged."""
import time

import chess

from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent, TimeUp, MATE_SCORE, PIECE_VALUE

# Scores beyond this bound mean a forced mate was found.
MATE_BOUND = MATE_SCORE - 1000


class ImprovedAgent(AlphaBetaAgent):
    name = "ImprovedAgent"

    def __init__(self, *args, disabled=(), **kwargs):
        super().__init__(*args, **kwargs)
        # Ablation switches: null_move, lmr, pvs, check_ext, killers, history, delta, qs_check
        self.disabled = set(disabled)

    # Entry point: pick a move within the time budget.
    def calculate_move(self, board, constraints={}):
        # Opening book: play the most frequent book move without searching.
        if board.fullmove_number <= 10:
            moves_here = self.book.get(board.epd())
            if moves_here:
                return chess.Move.from_uci(max(moves_here, key=moves_here.get))

        board = board.copy()
        start = time.time()
        budget = self.time_limit_move * 0.9

        # Time management: use the clock sent over UCI, if there is one.
        if "movetime" in constraints:
            budget = constraints["movetime"] / 1000 * 0.9
        else:
            side = "w" if board.turn else "b"
            if side + "time" in constraints:
                left = constraints[side + "time"] / 1000
                inc = constraints.get(side + "inc", 0) / 1000
                budget = min(budget, left / 30 + 0.8 * inc, left / 2)
        # Reset the search memory for this move.
        self.deadline = start + budget
        self.nodes = 0
        self.table.clear()
        self.killers = [[None, None] for _ in range(128)]
        self.history = {}

        # Iterative deepening: depth 1, 2, 3, ... until time runs out.
        # An unfinished depth is thrown away.
        best = next(iter(board.legal_moves))
        for depth in range(1, 65):
            try:
                score = self.search(board.copy(), depth, -MATE_SCORE, MATE_SCORE, 0)
            except TimeUp:
                break
            best = self.table[board._transposition_key()][3]
            # Stop on a forced mate, or if the next depth is unlikely to finish.
            if abs(score) >= MATE_BOUND or time.time() - start > budget * 0.5:
                break
        return best

    # Move ordering: likely good moves first gives more alpha-beta cutoffs.
    # Order: TT move, captures (MVV-LVA), promotions, killers, history + policy.
    def order(self, board, moves, tt_move, ply, hints):
        killers = self.killers[ply]

        def key(m):
            if m == tt_move:
                return 1e9
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                return 1e8 + 10 * PIECE_VALUE[victim] - PIECE_VALUE[board.piece_type_at(m.from_square)]
            if m.promotion:
                return 9e7 + m.promotion
            if m in killers and "killers" not in self.disabled:
                return 8e7
            return self.history.get((board.turn, m.from_square, m.to_square), 0) + 100 * hints.get(m, 0)

        return sorted(moves, key=key, reverse=True)

    # Negamax alpha-beta. The score is from the side to move's point of view.
    # alpha = best we can already force, beta = most the opponent will allow.
    # ply = distance from the root, depth = remaining depth.
    def search(self, board, depth, alpha, beta, ply, null_ok=True):
        self.check_time()
        # Draws by repetition or material (never cut off at the root).
        if ply and (board.is_repetition(2) or board.is_insufficient_material()):
            return 0
        # Check extension: search one ply deeper when in check.
        in_check = board.is_check()
        if in_check and ply < 40 and "check_ext" not in self.disabled:
            depth += 1
        # At the horizon, keep searching captures only (quiescence).
        if depth <= 0 or ply >= 100:
            return self.qsearch(board, alpha, beta, ply)

        # No legal moves: checkmate (sooner mates score higher) or stalemate.
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE + ply if in_check else 0
        if ply and board.halfmove_clock >= 100:
            return 0

        # Transposition table: reuse an earlier result for this position.
        # flag: exact score, lower bound (fail high) or upper bound (fail low).
        key = board._transposition_key()
        entry = self.table.get(key)
        tt_move = entry[3] if entry else None
        if ply and entry and entry[0] >= depth and abs(entry[1]) < MATE_BOUND:
            score, flag = entry[1], entry[2]
            if flag == "exact" or (flag == "lower" and score >= beta) or (flag == "upper" and score <= alpha):
                return score


        # Null move pruning: pass the turn and search shallower. If we are still
        # above beta, cut off. Skipped in pawn endings because of zugzwang.
        has_piece = board.occupied_co[board.turn] & ~(board.pawns | board.kings)
        if ("null_move" not in self.disabled and null_ok and ply and depth >= 3 and not in_check and has_piece
                and abs(beta) < MATE_BOUND and self.evaluate(board) >= beta):
            board.push(chess.Move.null())
            score = -self.search(board, depth - 3, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if score >= beta:
                return beta

        # The policy network is only used higher in the tree, as it costs time.
        hints = self.policy.scores(board, moves) if self.policy and depth >= 3 else {}
        original_alpha = alpha
        best, best_move = -MATE_SCORE, None
        # Try every move: push = play it, pop = undo it (backtracking).
        for i, move in enumerate(self.order(board, moves, tt_move, ply, hints)):
            quiet = not (board.is_capture(move) or move.promotion)
            board.push(move)
            # The first move gets the full window.
            if i == 0:
                score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            else:

                # Late move reductions: late quiet moves are searched shallower.
                # Principal variation search: a narrow window only asks 'better than alpha?'.
                # If the answer is yes, search again more precisely.
                reduce = 0
                if "lmr" not in self.disabled and depth >= 3 and i >= 4 and quiet and not in_check and not board.is_check():
                    reduce = 2 if i >= 12 and depth >= 5 else 1
                # without PVS the first try already uses the full window
                window = beta if "pvs" in self.disabled else alpha + 1
                score = -self.search(board, depth - 1 - reduce, -window, -alpha, ply + 1)
                if reduce and score > alpha:
                    score = -self.search(board, depth - 1, -window, -alpha, ply + 1)
                if "pvs" not in self.disabled and alpha < score < beta:
                    score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            # Beta cutoff: the opponent will avoid this line, so stop here.
            # Remember quiet cutoff moves (killers and history).
            if alpha >= beta:
                if quiet:
                    if move != self.killers[ply][0]:
                        self.killers[ply] = [move, self.killers[ply][0]]
                    if "history" not in self.disabled:
                        h = (board.turn, move.from_square, move.to_square)
                        self.history[h] = self.history.get(h, 0) + depth * depth
                break

        # Store the result in the transposition table.
        flag = "lower" if best >= beta else "upper" if best <= original_alpha else "exact"
        self.table[key] = (depth, best, flag, best_move)
        return best

    # Quiescence search: only evaluate quiet positions (horizon effect).
    def qsearch(self, board, alpha, beta, ply):
        self.check_time()
        in_check = board.is_check() and "qs_check" not in self.disabled
        # In check we must respond, so search all moves.
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE_SCORE + ply
            stand = None
        else:
            # Stand pat: the side to move may also choose not to capture.
            stand = self.evaluate(board)
            if stand >= beta:
                return stand
            alpha = max(alpha, stand)
            moves = list(board.generate_legal_captures())

        for move in self.order(board, moves, None, min(ply, 127), {}):
            # Delta pruning: skip captures that cannot raise alpha even with a margin.
            if "delta" not in self.disabled and not in_check and not move.promotion:
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                if stand + 100 * PIECE_VALUE[victim] + 200 < alpha:
                    continue
            board.push(move)
            score = -self.qsearch(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha