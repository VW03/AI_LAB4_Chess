"""deprecated
Stap 2, reinforcement learning: deep Q-learning via zelfspel.
python -m fiveaichess.utilities.train_rl [aantal_partijen]

Schaken is deterministisch, dus Q(s, a) = V(stelling na zet a).
We hoeven dus enkel V te leren, geen aparte uitgang per zet.
"""
import copy
import random
import sys
from collections import deque
from pathlib import Path

import chess
import torch

from fiveaichess.utilities.features import K, N_VALUE, value_indices
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
from fiveaichess.utilities.model import ValueNetwork, dense, load_npz, save_npz

HERE = Path(__file__).parent
EPSILON, BATCH, LR, MAX_PLIES, SYNC = 0.1, 256, 1e-5, 200, 10
base = LearnedTaperedUtility(HERE / "tapered_weights.npz")


def q_values(model, board):
    """Winstkans voor wit na elke legale zet. Mat en remise zijn de echte reward."""
    moves = list(board.legal_moves)
    q = torch.zeros(len(moves)) # q is de winstkans voor wit na elke legale zet
    todo, idx, b = [], [], []
    for i, move in enumerate(moves):
        board.push(move)
        if board.is_checkmate():
            q[i] = 0.0 if board.turn == chess.WHITE else 1.0
        elif board.is_stalemate() or board.is_insufficient_material() or board.is_repetition(3):
            q[i] = 0.5
        else:
            todo.append(i)
            idx.append(value_indices(board))
            b.append(base.board_value(board) / K)
        board.pop()
    if todo:
        with torch.no_grad():
            q[todo] = torch.sigmoid(torch.tensor(b) + model(dense(idx, N_VALUE)))
    return moves, q


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    model = ValueNetwork()
    load_npz(model, HERE / "nn_weights.npz")   # start van stap 1, niet van nul
    target = copy.deepcopy(model)              # stabiel doelwit
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    buffer = deque(maxlen=50_000)              # replay buffer

    for game in range(1, games + 1):
        board = chess.Board()
        for _ in range(4):                     # willekeurige opening voor variatie
            board.push(random.choice(list(board.legal_moves)))
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
            moves, q = q_values(target, board)
            white = board.turn == chess.WHITE
            best = int(q.argmax() if white else q.argmin())
            # Q-learning doel: max (wit) of min (zwart) over de volgende zetten
            if not board.is_check() and not board.is_capture(moves[best]):
                buffer.append((value_indices(board), base.board_value(board) / K, float(q[best])))
            explore = random.random() < EPSILON
            board.push(random.choice(moves) if explore else moves[best])

            if len(buffer) >= BATCH and len(board.move_stack) % 4 == 0:
                idx, b, y = zip(*random.sample(buffer, BATCH))
                pred = torch.sigmoid(torch.tensor(b) + model(dense(idx, N_VALUE)))
                loss = torch.mean((pred - torch.tensor(y)) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()

        if game % SYNC == 0 or game == games:
            target.load_state_dict(model.state_dict())
            save_npz(model, HERE / "nn_weights_rl.npz")
            print(f"partij {game}/{games}  buffer {len(buffer)}")


if __name__ == "__main__":
    main()
