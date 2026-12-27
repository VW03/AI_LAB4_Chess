import csv
import os

import chess
import chess.engine

from fiveaichess.agents.alpha_beta_agent import AlphaBetaAgent
from fiveaichess.agents.example_agent import ExampleAgent
from fiveaichess.agents.improved_agent import ImprovedAgent
from fiveaichess.utilities.example_utility import ExampleUtility
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from fiveaichess.utilities.non_linear_eval import TaperedUtility

SKILL_LEVELS = [1, 2, 3, 4, 5, 6]
GAMES_PER_LEVEL = 10
CSV_FILE = "stockfish_results.csv"

skill_lvl = 4
"""
Let your agent play a game against Stockfish or another UCI engine
"""
def play_other_engine(uci_engine_path: str, time_limit: float = 5.0):
    board = chess.Board()
    limit = chess.engine.Limit(time=time_limit)
    # P = pion, R = toren, N = paard, B = loper, Q = dame, K = koning

    # define your agent here
    white_player = ImprovedAgent(LearnedTaperedUtility(), 5.0) # hoofdletters

    # connect to the uci engine
    black_player = chess.engine.SimpleEngine.popen_uci(uci_engine_path) # kleine letters
    # set stockfish's skill level
    black_player.configure({'Skill Level': skill_lvl})

    running = True
    turn_white_player = True
    result = None

    # game loop
    while running:
        move = None

        if turn_white_player:
            move = white_player.calculate_move(board)
            turn_white_player = False
            print(f"{white_player.name} plays {move}")
        else:
            move = black_player.play(board, limit).move
            turn_white_player = True
            print(f"{black_player.id['name']} plays {move}")

        board.push(move)
        print(board)
        print('------------------------------')

        # check if a player has won
        if board.is_checkmate():
            running = False
            if turn_white_player:
                print('Stockfish wins! With Stockfish lvl ' + str(skill_lvl))
                result = 'loss'
            else:
                print(f'{white_player.name} wins! With Stockfish lvl ' + str(skill_lvl))
                result = 'win'

        # check for draws
        if board.is_stalemate():
            running = False
            result = 'draw'
            print('Draw by stalemate. With Stockfish lvl ' + str(skill_lvl))
        elif board.is_insufficient_material():
            running = False
            result = 'draw'
            print('Draw by insufficient material. With Stockfish lvl ' + str(skill_lvl))
        elif board.is_fivefold_repetition():
            running = False
            result = 'draw'
            print('Draw by fivefold repitition! With Stockfish lvl ' + str(skill_lvl))
        elif board.is_seventyfive_moves():
            running = False
            result = 'draw'
            print('Draw by 75-moves rule. With Stockfish lvl ' + str(skill_lvl))

    black_player.quit()
    return result


if __name__ == '__main__':

    uci_engine_path = os.getenv('UCI_ENGINE_PATH')

    if not uci_engine_path:
        raise EnvironmentError('Environment variable UCI_ENGINE_PATH not defined')

    results = []
    for skill_lvl in SKILL_LEVELS:
        wins = draws = losses = 0
        for game in range(GAMES_PER_LEVEL):
            print(f'=== Stockfish lvl {skill_lvl}, game {game + 1}/{GAMES_PER_LEVEL} ===')
            outcome = play_other_engine(uci_engine_path)
            if outcome == 'win':
                wins += 1
            elif outcome == 'draw':
                draws += 1
            else:
                losses += 1
            print(f'lvl {skill_lvl} so far: +{wins} ={draws} -{losses}')
        results.append((skill_lvl, wins, draws, losses))

    print('\nlevel  wins  draws  losses')
    for level, w, d, l in results:
        print(f'{level:5d}  {w:4d}  {d:5d}  {l:6d}')

    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['skill_level', 'wins', 'draws', 'losses'])
        writer.writerows(results)
    print(f'saved to {CSV_FILE}')