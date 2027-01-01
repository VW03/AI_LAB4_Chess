"""AlphaBetaAgent with a stronger search."""
import time

import chess

from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent, TimeUp, MATE_SCORE, PIECE_VALUE

# Scores beyond this bound mean a forced mate was found.
# (A mate score is MATE_SCORE minus the number of plies until the mate.)
MATE_BOUND = MATE_SCORE - 1000


class ImprovedAgent(AlphaBetaAgent):
    name = "ImprovedAgent"

    def __init__(self, *args, disabled=(), **kwargs):
        super().__init__(*args, **kwargs)
        # Ablation switches: names of techniques to turn OFF, to measure their value.
        # null_move, lmr, pvs, check_ext, killers, history, delta, qs_check
        self.disabled = set(disabled)

    # ------------------------------------------------------------------
    # Entry point: called once per turn, returns the move to play.
    # ------------------------------------------------------------------
    def calculate_move(self, board, constraints={}):
        # Opening book: in the first 10 moves, play the most frequent
        # book move for this position without searching.
        if board.fullmove_number <= 10:
            # epd() = the position as text, without the move counters
            moves_here = self.book.get(board.epd())
            if moves_here:
                return chess.Move.from_uci(max(moves_here, key=moves_here.get))

        board = board.copy()
        start = time.time()
        # Seconds we may think. Only 90% of the limit, as a safety margin.
        budget = self.time_limit_move * 0.9

        # Time management: use the clock sent over UCI, if there is one.
        if "movetime" in constraints:
            budget = constraints["movetime"] / 1000 * 0.9
        else:
            side = "w" if board.turn else "b"
            if side + "time" in constraints:
                left = constraints[side + "time"] / 1000        # time left on our clock
                inc = constraints.get(side + "inc", 0) / 1000 # increment: extra time per move
                # Spend about 1/30 of what is left plus most of the increment.
                budget = min(budget, left / 30 + 0.8 * inc, left / 2)
        # Reset the search memory for this move.
        self.deadline = start + budget      # check_time() raises TimeUp after this
        self.nodes = 0                      # counter of visited positions
        self.table.clear()                  # transposition table (see search)
        self.killers = [[None, None] for _ in range(128)]   # 2 killer moves per ply
        self.history = {}                   # (colour, from, to) -> how often useful

        # Iterative deepening: search depth 1, then 2, 3, ... until time runs out.
        # Each round fills the table, which improves move ordering in the next.
        # An unfinished depth is thrown away.
        best = next(iter(board.legal_moves))
        for depth in range(1, 65):
            try:
                score = self.search(board.copy(), depth, -MATE_SCORE, MATE_SCORE, 0)
            except TimeUp:
                break
            # The best move of the current position is stored in the table (index 3).
            best = self.table[board._transposition_key()][3]
            # Stop on a forced mate, or if the next depth is unlikely to finish
            # (more than half of the time is already used).
            if abs(score) >= MATE_BOUND or time.time() - start > budget * 0.5:
                break
        return best

    # ------------------------------------------------------------------
    # Move ordering: trying good moves first gives more alpha-beta cutoffs.
    # It does not change which moves exist, only the order they are tried in.
    # ------------------------------------------------------------------
    def order(self, board, moves, tt_move, ply, hints):
        killers = self.killers[ply]

        # Higher number = tried earlier. The big numbers keep the groups apart.
        def key(m):
            # 1. TT move: best move found here in an earlier search.
            if m == tt_move:
                return 1e9
            # 2. Captures, sorted by MVV-LVA (Most Valuable Victim,
            #    Least Valuable Attacker): pawn takes queen comes first.
            if board.is_capture(m):
                # "or PAWN": with en passant the target square is empty
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                return 1e8 + 10 * PIECE_VALUE[victim] - PIECE_VALUE[board.piece_type_at(m.from_square)]
            # 3. Promotions.
            if m.promotion:
                return 9e7 + m.promotion
            # 4. Killer moves: quiet moves that caused a cutoff in another
            #    position at the same ply.
            if m in killers and "killers" not in self.disabled:
                return 8e7
            # 5. Other quiet moves: history heuristic (moves that often caused
            #    cutoffs), plus the policy network's opinion if there is one.
            return self.history.get((board.turn, m.from_square, m.to_square), 0) + 100 * hints.get(m, 0)

        return sorted(moves, key=key, reverse=True)

    # ------------------------------------------------------------------
    # Main search: negamax with alpha-beta pruning.
    # Negamax = minimax written once for both players: the score is always
    # from the side to move's point of view, so we negate it after each move
    # and swap (alpha, beta) into (-beta, -alpha).
    # ply = distance from the root, depth = remaining depth.
    # null_ok = may we try a null move here? (prevents two in a row)
    # ------------------------------------------------------------------
    def search(self, board, depth, alpha, beta, ply, null_ok=True):
        self.check_time()
        # Draws by repetition or material (not at the root: we still need a move).
        # A position seen twice is already treated as a draw.
        if ply and (board.is_repetition(2) or board.is_insufficient_material()):
            return 0
        # Check extension: search one ply deeper when in check, because the
        # replies are forced and important. The ply limit prevents endless lines.
        in_check = board.is_check()
        if in_check and ply < 40 and "check_ext" not in self.disabled:
            depth += 1
        # Horizon reached: switch to quiescence search.
        if depth <= 0 or ply >= 100:
            return self.qsearch(board, alpha, beta, ply)

        # No legal moves: checkmate (sooner mates score higher) or stalemate.
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE + ply if in_check else 0
        # Fifty-move rule: 100 plies without a capture or pawn move is a draw.
        if ply and board.halfmove_clock >= 100:
            return 0

        # Transposition table (TT): different move orders can reach the same
        # position, so we remember results. Entry = (depth, score, flag, best move).
        # flag: "exact", "lower" (fail high) or "upper" (fail low).
        key = board._transposition_key()
        entry = self.table.get(key)
        tt_move = entry[3] if entry else None
        # Reuse the score only if it was searched at least as deep as we need.
        # Mate scores are skipped, as they depend on the ply.
        if ply and entry and entry[0] >= depth and abs(entry[1]) < MATE_BOUND:
            score, flag = entry[1], entry[2]
            if flag == "exact" or (flag == "lower" and score >= beta) or (flag == "upper" and score <= alpha):
                return score

        # Null move pruning: "pass" our turn and search shallower (depth - 3).
        # If we are STILL at beta or better, a real move would very likely be
        # too, so we cut off. Not used when in check, or with only king and
        # pawns, because of zugzwang.
        # has_piece is a bitboard (one bit per square): our pieces except pawns and king.
        has_piece = board.occupied_co[board.turn] & ~(board.pawns | board.kings)
        if ("null_move" not in self.disabled and null_ok and ply and depth >= 3 and not in_check and has_piece
                and abs(beta) < MATE_BOUND and self.evaluate(board) >= beta):
            board.push(chess.Move.null())
            score = -self.search(board, depth - 3, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if score >= beta:
                return beta

        # Policy network (optional): guesses which moves are good. Only used
        # higher in the tree, as it costs time.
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
                # Late move reductions (LMR): with good ordering, late quiet
                # moves are rarely best, so search them 1 or 2 plies shallower.
                # Not when in check or when the move gives check.
                # (After push, board.is_check() means our move gives check.)
                reduce = 0
                if "lmr" not in self.disabled and depth >= 3 and i >= 4 and quiet and not in_check and not board.is_check():
                    reduce = 2 if i >= 12 and depth >= 5 else 1
                # Principal variation search (PVS): assume the first move is best
                # and only test the others with a null window, which is cheaper.
                window = beta if "pvs" in self.disabled else alpha + 1
                score = -self.search(board, depth - 1 - reduce, -window, -alpha, ply + 1)
                # A reduced move looks good after all: search it at normal depth.
                if reduce and score > alpha:
                    score = -self.search(board, depth - 1, -window, -alpha, ply + 1)
                # It beats alpha: search again with the full window for its exact score.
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
                    # Remember as killer move (newest first, keep two).
                    if move != self.killers[ply][0]:
                        self.killers[ply] = [move, self.killers[ply][0]]
                    # History heuristic: cutoffs at greater depth count more.
                    if "history" not in self.disabled:
                        h = (board.turn, move.from_square, move.to_square)
                        self.history[h] = self.history.get(h, 0) + depth * depth
                break

        # Store the result in the transposition table.
        flag = "lower" if best >= beta else "upper" if best <= original_alpha else "exact"
        self.table[key] = (depth, best, flag, best_move)
        return best

    # ------------------------------------------------------------------
    # Quiescence search: keep going until the position is "quiet".
    # Solves the horizon effect: stopping in the middle of an exchange would
    # give a very wrong score (e.g. just before our queen is taken back).
    # ------------------------------------------------------------------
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
            # Stand pat: we are not forced to capture, so the current
            # evaluation is a lower bound on our score.
            stand = self.evaluate(board)
            if stand >= beta:
                return stand
            alpha = max(alpha, stand)
            moves = list(board.generate_legal_captures())   # captures only

        for move in self.order(board, moves, None, min(ply, 127), {}):
            # Delta pruning: skip a capture if even winning the victim plus a
            # margin of 200 centipawns cannot raise alpha.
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
