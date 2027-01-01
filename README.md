# Our chess agent (group 7)

An alpha-beta chess agent whose evaluation and move ordering are learned from the
[Lichess evaluation database](https://database.lichess.org/#evals).

## How it works

```
TRAINING (done beforehand)
  game_phases.py  -> train_tapered.py -> train_value.py -> train_rl.py     (evaluation)
                                         train_policy.py                   (move ordering / pruning)

PLAYING (every move)
  AlphaBetaAgent: iterative deepening + alpha-beta + quiescence + singular extensions
     |- policy network:                which moves first, which moves can be searched shallower
     |- linear eval + value network:   how good is this position?
```

### Search (`agents/alpha_beta_agent.py`)

- **Alpha-beta** (negamax form) with a **transposition table**.
- **Iterative deepening** is our chosen heuristic to avoid searching the whole tree: search
  depth 1, then 2, then 3, ... until the time is up and play the best move of the last finished depth.
- **Quiescence search** (captures only) and **singular extensions** to limit the horizon effect.
- **Move ordering**: TT move, then captures (MVV-LVA), promotions and checks, then the policy network.
- **Opening book** (`opening_book.py`): 11 lines, first 10 moves only.

### Evaluation (`utilities/`)

1. `game_phases.py` + `non_linear_eval.py`: hand-made tapered evaluation (material and
   piece-square tables, blended between middlegame and endgame by the game phase, plus a bishop-pair bonus).
2. `train_tapered.py`: learns the 770 weights of that evaluation (a linear regression on
   Lichess positions), starting from the hand-made values. Gives `tapered_weights.npz`.
3. `train_value.py`: a network with 3 linear layers (769 - 384 - 192 - 1) that learns a
   **correction** on top of the linear evaluation. Gives `nn_weights.npz`.
4. `train_policy.py`: a 3-layer classification network (768 - 384 - 192 - 128) that predicts the
   from-square and to-square of the best move. Gives `policy_weights.npz`.
5. `train_rl.py`: reinforcement learning (Q-learning by self-play) on the value network.
   Gives `nn_weights_rl.npz`.

`NeuralUtility` = linear evaluation + value network correction. `Policy` is the move-ordering network.

### Why not (more) reinforcement learning?

There are far too many board states to tabulate, and they are not equally common, so plain
Q-learning is impossible. We approximate the values with a network instead. Because chess is
deterministic, Q(s, a) is simply the value of the position after move a. In our experiment this
made the evaluation worse (see the results), so the supervised network is the one we play with.

## Training and testing

Run everything from the project root, with the data file `lichess_db_eval.jsonl.zst` downloaded.
Train in this order: `train_tapered.py` first, then the networks (retrain them whenever
`tapered_weights.npz` changes).

```bash
python -m fiveaichess.utilities.train_value  lichess_db_eval.jsonl.zst
python -m fiveaichess.utilities.train_policy lichess_db_eval.jsonl.zst
python -m fiveaichess.utilities.train_rl 500          # optional
python -m scripts.match                               # 50 games, old vs. new agent
```

`scripts/match.py` plays `old` against `new` from random openings (both colours) and prints the
score and an estimated Elo difference. Change only **one** thing between `old` and `new` per test.
`hyperparam_tuning.py` searches training settings for `train_tapered.py`.

### Results so far

| Test | Old -> new | Score new | Estimated Elo |
|------|-----------|-----------|---------------|
| A | linear -> linear + value network | todo | todo |
| B | no policy -> with policy network | 29/50 (58%) | +56 |
| C | value network -> after RL | 14.5/50 (29%) | -156 |

Validation loss: linear evaluation 0.0137, with value network 0.0096. Policy network 4.46
(guessing is about 8.3). With only 50 games the Elo estimates are rough (about 70 Elo margin).

## All commands (Linux, macOS, Windows)

Run everything from the project root. Only the lines that differ per system are split up;
the `python -m ...` commands are identical everywhere.

### 1. Set up (once)

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install numpy torch zstandard python-chess
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
pip install numpy torch zstandard python-chess
```

> If PowerShell refuses to run the activate script, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In the classic command prompt
> (cmd) use `.venv\Scripts\activate.bat` instead.

### 2. Download the training data (once, large file)

**Linux / macOS**

```bash
curl -O https://database.lichess.org/lichess_db_eval.jsonl.zst
```

**Windows (PowerShell)**: write `curl.exe`, because plain `curl` is a different command there

```powershell
curl.exe -O https://database.lichess.org/lichess_db_eval.jsonl.zst
```

### 3. Train (same on every system)

Step 0 (`train_tapered.py`) comes first; run it the way you always did. Then:

```bash
python -m fiveaichess.utilities.train_value  lichess_db_eval.jsonl.zst
python -m fiveaichess.utilities.train_policy lichess_db_eval.jsonl.zst
python -m fiveaichess.utilities.train_rl 500
```

`train_rl` is optional and did not improve our agent.

### 4. Test (same on every system)

```bash
python -m scripts.match
```

### 5. Play against Stockfish

Point `UCI_ENGINE_PATH` to the Stockfish binary, then start `play_engine`.

**Linux**

```bash
export UCI_ENGINE_PATH=/path/to/stockfish
python -m scripts.play_engine
```

**macOS** (Homebrew: `brew install stockfish`)

```bash
export UCI_ENGINE_PATH=$(which stockfish)
python -m scripts.play_engine
```

**Windows (PowerShell)**

```powershell
$env:UCI_ENGINE_PATH = "C:\path\to\stockfish.exe"
python -m scripts.play_engine
```

**Windows (cmd)**

```bat
set UCI_ENGINE_PATH=C:\path\to\stockfish.exe
python -m scripts.play_engine
```

### 6. Run the engine yourself (UCI)

**Linux / macOS**

```bash
chmod +x fiveaichess.sh     # once
./fiveaichess.sh
```

**Windows**

```powershell
.\fiveaichess.bat
```

Type `uci` to check that it answers.

---

# 5AI Labs: Chess Project

In this lab you will build an artificially intelligent chess agent.

This repository provides a light-weight framework built on top of `python-chess`, which implements the core chess logic. The framework hides the quirky details of this library and implements the Universal Chess Interface (UCI), an open communication protocol that enables chess engines to communicate with user interfaces and other software.

Follow the instructions below to install, run, and extend the framework.

## Gettting started

Make sure your virtual environment is active if you use one.

To ensure the `fiveaichess` package from your project folder can be discovered from anywhere on your system, install it in **editable mode** by running the following command from your project root folder:

```bash
pip install -e .
```

This will automatically install the `python-chess` package. You can also install it manually:

```bash
pip install python-chess
```

Our agent also needs `numpy`, `torch` and `zstandard` (for training). Or use `requirements.txt` if you have more dependencies in your project:

```bash
pip install -r requirements.txt
```

Once installed, you can run your chess engine using `fiveaichess.bat` (Windows) and `fiveaichess.sh` (Linux). These scripts wrap the following command:

```bash
python -m fiveaichess.engines.example_engine

./fiveaichess.sh
.\fiveaichess.bat
```

> **Note**: On Linux and macOS, make sure your script is executable with `chmod +x fiveaichess.sh`

Verify the installation by running the engine and typing the command `uci` in the console.

The engine should respond with:

```
id name AlphaBetaAgent
id author group7
uciok
```

## Documentation

The framework includes base classes and example implementations for **Agents**, **Utilities**, and **Engines**.

> **Note:** The provided example implementation is intentionally simple and naïve. Your task in this lab is to improve it with the techniques discussed in class and by looking into state-of-the-art solution to this problem.

### Agents

An Agent encapsulates the decision-making logic used to search the game tree and select moves during gameplay. This is the appropriate location to implement search algorithms such as minimax or alpha-beta pruning. During search, the agent queries a Utility to obtain an evaluation score for each game state, and uses these evaluations to determine which move to play according to the selected search strategy.

### Utilities

A Utility is responsible for assigning heuristic values to board positions. A utility may implement simple heuristics, such as material count, or more advanced evaluation functions that consider positional factors including piece mobility, king safety, development, and phase of the game. Modifying or replacing the utility directly influences the playing strength and style of the agent.

### Engines

An Engine wraps an Agent and enables interaction with UCI-compatible graphical user interfaces or other software. The `uci_engine.py` module provides a UCI protocol implementation and _generally does not require modification_. The `example_engine.py` module demonstrates how to construct a UCIEngine by combining custom Agent and Utility classes.

## Examples

The `scripts` folder contains example scripts that show how to use the framework.


| Script | Purpose |
|--------|---------|
| `play_self.py` | Lets two agents play a game against each other |
| `play_engine.py` | Lets your agent play against a UCI-compatible chess engine (e.g., Stockfish) |
| `replay_pgn.py` | Reads PGN files and replays recorded chess games |
| `match.py` | Plays an old against a new agent and estimates the Elo difference |


> **Note:** `play_engine.py` uses the `UCI_ENGINE_PATH` environment variable to locate the engine.

## Stockfish

[Stockfish](https://stockfishchess.org) is a free and open-source chess engine and is among the strongest chess engines in the world today.

Download it from the official website, unzip the files and set `UCI_ENGINE_PATH` to the binary:

**Windows (PowerShell)**

```powershell
$env:UCI_ENGINE_PATH = "C:\path\to\stockfish\binary"
```

**Windows (cmd)**

```bat
set UCI_ENGINE_PATH=C:\path\to\stockfish\binary
```

**Linux / macOS**

```bash
export UCI_ENGINE_PATH=/path/to/stockfish/binary
```

## Chess GUI

You can play against your own egine (or see it in action against other engines) with any UCI-compatible GUI.

We recommend [En Croissant](https://encroissant.org), a free and open-source chess GUI.

Follow the [Getting Started](https://encroissant.org/docs/getting-started) guide to install the application. See [Configure Engines](https://encroissant.org/docs/guides/configure-engines) for more information on how to set up chess engines.

### Adding your own engine

En Croissant's engine selection dialog expects an executable file. It does not allow to register your engine using the provided `fiveaichess.bat` (Windows) or `fiveaichess.sh` (Linux) scripts. Therefore you should manually edit `engines.json` to set up your engine:

- Run En Croissant at least once, then close it before manually modifying the configuration
- Open `engines.json` at the following location (unless you have configured a custom engines directory):

**Windows**

```text
%APPDATA%\org.encroissant.app\engines\engines.json
```

**Linux**

```text
~/.local/share/org.encroissant.app/engines/engines.json
```

**macOS**

```text
~/Library/Application Support/org.encroissant.app/engines/engines.json
```

- Add an engine entry to the JSON array, keeping any existing entries.

**Windows**

```json
{
  "type": "local",
  "id": "8f9cb50e-1cb6-4e57-a73b-a48a75f214d9",
  "name": "5AIChessAgent",
  "version": "1.0",
  "path": "C:\\path\\to\\chess-project\\fiveaichess.bat",
  "loaded": true,
  "settings": []
}
```

**Linux**

```json
{
  "type": "local",
  "id": "8f9cb50e-1cb6-4e57-a73b-a48a75f214d9",
  "name": "5AIChessAgent",
  "version": "1.0",
  "path": "/home/user/chess-project/fiveaichess.sh",
  "loaded": true,
  "settings": []
}
```

On macOS use the Linux entry with your own path to `fiveaichess.sh`.

- Replace `path` with the absolute path to your script and use a unique `id` (UUID v4) for each engine. 
- Save the file, restart En Croissant, and select your engine to play or analyze a game

> **Note**: On Windows, backslashes must be escaped (`\\`) in JSON.

> **Note**: The GUI does not have an option to set the Python interpreter. The app will run `fiveaichess.bat` (Windows) or `fiveaichess.sh` (Linux) as provided. If you use a virtual environment, adapt the script to use the Python interpreter from your virtual environment (e.g. `.venv/bin/python`) instead of the system-wide Python interpreter (e.g. `python`). This ensures the dependencies installled in your environment can be imported.

**Have fun building your chess AI!**