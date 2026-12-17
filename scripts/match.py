import math, random, chess
from pathlib import Path
from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent  # <- pas aan
from fiveaichess.utilities.non_linear_eval import TaperedUtility  # <- pas aan
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility

N_STARTS, TIME, MAX_PLIES = 25, 0.3, 300
# max_plies --> maximum number of plies (move by ONE color) in a game before declaring a draw


def random_start(plies=6):
    while True:
        board = chess.Board()
        for _ in range(plies):
            board.push(random.choice(list(board.legal_moves)))
            if board.is_game_over():
                break
        if not board.is_game_over():
            return board


def play(white, black, board):
    board = board.copy()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
        agent = white if board.turn == chess.WHITE else black
        board.push(agent.calculate_move(board.copy()))
    return board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"


if __name__ == "__main__":
    new = AlphaBetaAgent(LearnedTaperedUtility(Path("fiveaichess/utilities/tapered_weights.npz")), TIME)
    old = AlphaBetaAgent(TaperedUtility(), TIME)
    score = {"new": 0.0, "old": 0.0}
    wins = draws = losses = 0
    RESULT_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
    new_points = 0.0
    games_played = 0
    total_games = 2 * N_STARTS

    for i in range(N_STARTS):
        start = random_start()

        for new_is_white in (True, False):
            white, black = (new, old) if new_is_white else (old, new)
            result = play(white, black, start)

            # score vanuit het perspectief van de nieuwe agent
            white_score = RESULT_SCORE[result]
            score_new = white_score if new_is_white else 1.0 - white_score

            if score_new == 1.0:
                wins += 1
            elif score_new == 0.0:
                losses += 1
            else:
                draws += 1

            new_points += score_new
            games_played += 1

        print(f"games {games_played}/{total_games}: "
              f"+{wins} ={draws} -{losses}  "
              f"score {new_points}/{games_played} ({new_points / games_played:.0%})")

    n = 2 * N_STARTS
    n = games_played
    p = min(max(new_points / n, 0.01), 0.99)
    print(f"\nScore nieuw: {new_points}/{n} ({p:.0%}), geschatte Elo-winst: {400 * math.log10(p / (1 - p)):+.0f}")
