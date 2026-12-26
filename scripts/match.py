import math, random, chess
from pathlib import Path
from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent
from fiveaichess.utilities.neural_utility import NeuralUtility
from fiveaichess.utilities.policy import Policy
from fiveaichess.agents.improved_agent import ImprovedAgent
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility


N_STARTS, TIME, MAX_PLIES = 50, 0.3, 300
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
    old = ImprovedAgent(LearnedTaperedUtility(), TIME)
    new = ImprovedAgent(LearnedTaperedUtility(), TIME, policy=Policy())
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
new training data:
((.venv) ) ((.venv) ) PYTHONPATH="/home/v/PycharmProjects/AI_LAB4_Chess/.venv/lib/python3.12/site-packages" python -m fiveaichess.utilities.train_value lichess_db_eval_5gb.jsonl.zst 
100000 posities gelezen
200000 posities gelezen
300000 posities gelezen
400000 posities gelezen
500000 posities gelezen
600000 posities gelezen
700000 posities gelezen
800000 posities gelezen
900000 posities gelezen
1000000 posities gelezen
klaar met lezen: 1000000 posities, 102 lijnen overgeslagen
662063 posities, baseline (lineair) val loss 0.01373
epoch  0  val loss 0.01065
epoch  1  val loss 0.00984
epoch  2  val loss 0.00958
epoch  3  val loss 0.00965
epoch  4  val loss 0.00967
epoch  5  val loss 0.00995
epoch  6  val loss 0.01016
epoch  7  val loss 0.01006
((.venv) ) ((.venv) ) PYTHONPATH="/home/v/PycharmProjects/AI_LAB4_Chess/.venv/lib/python3.12/site-packages" python -m fiveaichess.utilities.train_policy lichess_db_eval_5gb.jsonl.zst 
100000 posities gelezen
200000 posities gelezen
300000 posities gelezen
400000 posities gelezen
500000 posities gelezen
600000 posities gelezen
700000 posities gelezen
800000 posities gelezen
900000 posities gelezen
1000000 posities gelezen
klaar met lezen: 1000000 posities, 102 lijnen overgeslagen
epoch  0  val loss 5.0464
epoch  1  val loss 4.8253
epoch  2  val loss 4.7232
epoch  3  val loss 4.6487
epoch  4  val loss 4.5838
epoch  5  val loss 4.5478
epoch  6  val loss 4.5357
epoch  7  val loss 4.5189
epoch  8  val loss 4.5025
epoch  9  val loss 4.4867
epoch 10  val loss 4.4847
epoch 11  val loss 4.4826
epoch 12  val loss 4.4901
epoch 13  val loss 4.4755
epoch 14  val loss 4.4751
epoch 15  val loss 4.4712
epoch 16  val loss 4.4700
epoch 17  val loss 4.4771
epoch 18  val loss 4.4600
epoch 19  val loss 4.4645
epoch 20  val loss 4.4618
epoch 21  val loss 4.4587
epoch 22  val loss 4.4646
epoch 23  val loss 4.4816
epoch 24  val loss 4.4708

"""