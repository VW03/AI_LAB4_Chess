import math, random, chess
from pathlib import Path
from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent
from fiveaichess.utilities.neural_utility import NeuralUtility
from fiveaichess.utilities.policy import Policy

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
    old = AlphaBetaAgent(NeuralUtility(), TIME)
    # verander telkens maar 1 ding tussen old en new
    new = AlphaBetaAgent(NeuralUtility(), TIME, policy=Policy())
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

"""
new data:
((.venv) ) ((.venv) ) PYTHONPATH="/home/v/PycharmProjects/AI_LAB4_Chess/.venv/lib/python3.12/site-packages" python -m fiveaichess.utilities.train_value lichess_db_eval_5gb.jsonl.zst 
4605 posities, baseline (lineair) val loss 0.01096
epoch  0  val loss 0.01093
epoch  1  val loss 0.01094
epoch  2  val loss 0.01101
epoch  3  val loss 0.01096
epoch  4  val loss 0.01091
epoch  5  val loss 0.01093
epoch  6  val loss 0.01099
epoch  7  val loss 0.01097
epoch  8  val loss 0.01082
epoch  9  val loss 0.01054
epoch 10  val loss 0.01033
epoch 11  val loss 0.01022
epoch 12  val loss 0.00979
epoch 13  val loss 0.00942
epoch 14  val loss 0.00927
epoch 15  val loss 0.00963
epoch 16  val loss 0.00929
epoch 17  val loss 0.00904
epoch 18  val loss 0.00904
epoch 19  val loss 0.00928
epoch 20  val loss 0.00927
epoch 21  val loss 0.00910
epoch 22  val loss 0.00955
epoch 23  val loss 0.00963
((.venv) ) ((.venv) ) PYTHONPATH="/home/v/PycharmProjects/AI_LAB4_Chess/.venv/lib/python3.12/site-packages" python -m fiveaichess.utilities.train_policy lichess_db_eval_5gb.jsonl.zst 
epoch  0  val loss 7.9565
epoch  1  val loss 7.4210
epoch  2  val loss 7.3459
epoch  3  val loss 7.3217
epoch  4  val loss 7.2491
epoch  5  val loss 7.2230
epoch  6  val loss 7.1792
epoch  7  val loss 7.1316
epoch  8  val loss 7.0782
epoch  9  val loss 6.9980
epoch 10  val loss 6.9174
epoch 11  val loss 6.8367
epoch 12  val loss 6.8242
epoch 13  val loss 6.7274
epoch 14  val loss 6.6507
epoch 15  val loss 6.5581
epoch 16  val loss 6.5113
epoch 17  val loss 6.4742
epoch 18  val loss 6.4233
epoch 19  val loss 6.3556
epoch 20  val loss 6.3507
epoch 21  val loss 6.3450
epoch 22  val loss 6.3312
epoch 23  val loss 6.2805
epoch 24  val loss 6.2568
epoch 25  val loss 6.2688
epoch 26  val loss 6.2659
epoch 27  val loss 6.2481
epoch 28  val loss 6.2734
epoch 29  val loss 6.3121

"""