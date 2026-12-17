import math, random, chess
from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent   # <- pas aan
from fiveaichess.utilities.non_linear_eval import TaperedUtility  # <- pas aan
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility

N_STARTS, TIME, MAX_PLIES = 25, 0.3, 300

def random_start(plies=6):
    while True:
        b = chess.Board()
        for _ in range(plies):
            b.push(random.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        if not b.is_game_over():
            return b

def play(white, black, board):
    board = board.copy()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
        agent = white if board.turn == chess.WHITE else black
        board.push(agent.calculate_move(board.copy()))
    return board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"

if __name__ == "__main__": #start 25/25: +18 =12 -20
    new = AlphaBetaAgent(LearnedTaperedUtility(), TIME)
    old = AlphaBetaAgent(TaperedUtility(), TIME)
    score = {"new": 0.0, "old": 0.0}
    wins = draws = losses = 0

    for g in range(N_STARTS):
        start = random_start()
        for new_is_white in (True, False):
            w, b = (new, old) if new_is_white else (old, new)
            res = play(w, b, start)
            s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
            s_new = s if new_is_white else 1 - s
            wins += s_new == 1; losses += s_new == 0; draws += s_new == 0.5
            score["new"] += s_new
        print(f"start {g+1}/{N_STARTS}: +{wins} ={draws} -{losses}")

    n = 2 * N_STARTS
    p = min(max(score["new"] / n, 0.01), 0.99)
    print(f"\nScore nieuw: {score['new']}/{n} ({p:.0%}), geschatte Elo-winst: {400*math.log10(p/(1-p)):+.0f}")