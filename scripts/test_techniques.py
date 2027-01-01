"""Test what each search technique in ImprovedAgent is worth.

    python -m scripts.test_techniques depth            quick: time and positions searched
    python -m scripts.test_techniques match lmr        full agent against the agent without lmr
"""
import csv
import math
import os
import random
import sys
import time
from datetime import datetime
from multiprocessing import Pool

import chess

from fiveaichess.agents.improved_agent import ImprovedAgent
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from scripts.match import play, random_start

TIME, N_STARTS = 0.3, 100  # 100 openings, both colours = 200 games
DEPTH = 5  # for the depth test
TECHNIQUES = ["null_move", "lmr", "pvs", "check_ext", "killers", "history", "delta", "qs_check"]
# Fixed test positions (FEN notation), so every run is comparable.
FENS = [
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 11",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 11",
    "2r3k1/5ppp/p2p4/1p1Pp3/4P3/1P3P2/P4KPP/2R5 w - - 0 30",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 11",
]


# Test 1: how much work does it take to search to a fixed depth?
# Fewer positions = more pruning. This does NOT measure playing strength.
def depth_test():
    print(f"{'switched off':14}{'seconds':>9}{'positions':>11}   (search to depth {DEPTH})")
    for name in ["nothing"] + TECHNIQUES:
        agent = ImprovedAgent(LearnedTaperedUtility(), 1e9, disabled=[name])
        seconds = nodes = 0
        for fen in FENS:
            # No time limit, and start every position with an empty search memory.
            agent.deadline, agent.nodes = float("inf"), 0
            agent.table.clear()
            agent.killers = [[None, None] for _ in range(128)]
            agent.history = {}
            start = time.time()
            # Iterative deepening, just like during a real game.
            for d in range(1, DEPTH + 1):
                agent.search(chess.Board(fen), d, -100000, 100000, 0)
            seconds += time.time() - start
            nodes += agent.nodes
        print(f"{name:14}{seconds:9.1f}{nodes:11}", flush=True)

# Play one game. Runs in a separate process.
def one_game(job):
    """Returns the points of the FULL agent in one game."""
    name, number = job
    random.seed(number // 2)  # same openings for every technique
    start = random_start()
    full = ImprovedAgent(LearnedTaperedUtility(), TIME)
    without = ImprovedAgent(LearnedTaperedUtility(), TIME, disabled=[name])
    # Swap colours every game, so neither side gets an advantage.
    full_is_white = number % 2 == 0
    result = play(full if full_is_white else without, without if full_is_white else full, start)
    # Convert the result into points for the full agent.
    white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    return white if full_is_white else 1.0 - white

# Test 2: many games. This measures actual playing strength.
def match(name):
    # Use half of the processor cores to play games at the same time.
    workers = max(1, (os.cpu_count() or 2) // 2)
    games = 2 * N_STARTS
    scores = []
    print(f"full vs without {name}: {games} games, {workers} at a time")
    with Pool(workers) as pool:
        for score in pool.imap_unordered(one_game, [(name, i) for i in range(games)]):
            scores.append(score)
            if len(scores) % 10 == 0:
                print(f"{len(scores)}/{games}: {sum(scores) / len(scores):.0%}", flush=True)

    # Average score and its 95% uncertainty margin.
    n, mean = len(scores), sum(scores) / len(scores)
    error = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in scores) / n / n)

    # Convert a score (0 to 1) into an Elo difference.
    def elo(p):
        p = min(max(p, 0.01), 0.99)
        return round(400 * math.log10(p / (1 - p)))

    # Append the result to the CSV file, so nothing gets lost.
    row = [datetime.now().strftime("%Y-%m-%d %H:%M"), name, TIME, n,
           scores.count(1.0), scores.count(0.5), scores.count(0.0),
           f"{mean:.3f}", elo(mean), elo(mean - error), elo(mean + error)]
    new_file = not os.path.exists("test_techniques_results.csv")
    with open("test_techniques_results.csv", "a", newline="") as f:
        out = csv.writer(f)
        if new_file:
            out.writerow("date switched_off TIME games wins draws losses score elo elo_low elo_high".split())
        out.writerow(row)
    print(f"{name} is worth {elo(mean):+} Elo (range {elo(mean - error):+} to {elo(mean + error):+})")

# Read the command typed in the terminal.
if __name__ == "__main__":
    if sys.argv[1:] == ["depth"]:
        depth_test()
    elif len(sys.argv) == 3 and sys.argv[1] == "match" and sys.argv[2] in TECHNIQUES:
        match(sys.argv[2])
    else:
        print(__doc__, "Techniques:", ", ".join(TECHNIQUES))
