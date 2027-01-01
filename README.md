# Our chess agent (group 7)

A chess engine built on the 5AI Labs framework. It searches with alpha-beta and scores positions with a
tapered evaluation whose weights we learned from the
[Lichess evaluation database](https://database.lichess.org/#evals).

**The agent we play with:** `ImprovedAgent` + `LearnedTaperedUtility`, 5 s per move (`engines/example_engine.py`).
It uses no neural network.

```
TRAINING (once, beforehand)
  game_phases.py (hand-made values) -> train_tapered.py -> tapered_weights.npz

PLAYING (every move)
  opening book (first 10 moves), otherwise
  ImprovedAgent (search) --asks for a score--> LearnedTaperedUtility (evaluation)
```

## What we did

1. **Hand-made evaluation.** Material and piece-square tables, separate for middlegame and endgame,
   blended by game phase, plus a bishop-pair bonus.
2. **Learned its weights.** We kept the formula but fitted the 770 numbers on Lichess positions.
3. **Built an alpha-beta search** (`AlphaBetaAgent`) and then a stronger one (`ImprovedAgent`).
4. **Experimented with neural networks:** a value network, reinforcement learning and a policy network.
5. **Measured** by self-play, by switching techniques off one at a time, and against Stockfish.

## Project structure

```
fiveaichess/
  agents/
    agent.py                        base class (framework)
    example_agent.py                naive example (framework)
    alpha_beta_agent.py             first search; base class of ImprovedAgent
    improved_agent.py               the search we play with
    opening_book.py                 11 opening lines
  engines/
    uci_engine.py                   UCI protocol (framework)
    example_engine.py               starts our agent
  utilities/
    utility.py                      base class (framework)
    example_utility.py              piece counting (framework)
    game_phases.py                  hand-made values and tables
    train_tapered.py                learns the evaluation weights
    hyperparam_tuning.py            random search over training settings
    learned_utility.py              the evaluation we play with
    features.py, model.py           network inputs and architectures
    train_policy.py, policy.py      optional move-ordering network
    *_deprecated.py                 earlier experiments, see below
scripts/
    match.py                        AlphaBetaAgent vs ImprovedAgent
    weight_change.py                helper script for the weights
    test_techniques.py              value of each search technique
    play_self.py                    AlphaBetaAgent vs ExampleAgent
    play_engine.py                  one game against Stockfish
    play_multiple_engine.py         series against Stockfish levels 1-6
```

## Evaluation

The score is in centipawns (100 = one pawn) from White's point of view:

`score = phase * middlegame + (1 - phase) * endgame`

`phase` runs from 1 (all pieces) to 0 (only kings and pawns): knights and bishops count 1,
rooks 2, queens 4, divided by 24 and capped at 1.

The 770 weights are 6 piece types x 64 squares for middlegame and for endgame, plus 2 bishop-pair bonuses.

### How we learned them (`train_tapered.py`)

- **Data:** every 20th line of the database, at most 300 000 positions with a Stockfish score.
- **Filter:** we skip positions in check, or where the best move is a capture, promotion or check.
  A static evaluation cannot judge these; the search has to.
- **Target:** the score (clipped to +/-1500) turned into a win probability, `sigmoid(cp / 400)`.
- **Loss:** mean squared error, optimised with Adam. The model is linear in its weights, with a sigmoid on top.
- **Starting point:** our hand-made values, with a small penalty (1e-7) for moving away from them.
  The king tables are not learned.
- **Validation:** 5% of the positions is held out; we stop after 8 epochs without improvement.

`hyperparam_tuning.py` tries random settings and saves the best weights as `tapered_weights_tuned.npz`.
The agent only loads `tapered_weights.npz`, so tuned weights are not used automatically.

## Search

Both agents use negamax alpha-beta, iterative deepening, a transposition table, quiescence search
and the opening book.

`ImprovedAgent` adds or changes:

| Technique | What it does |
|-----------|--------------|
| Null-move pruning | Skip our turn; if we are still good enough, cut off |
| Late move reductions | Search late quiet moves less deep |
| Principal variation search | Test later moves with a cheap null window |
| Check extension | Search one ply deeper when in check |
| Move ordering | TT move, captures (MVV-LVA), promotions, killer moves, history heuristic |
| Delta pruning | In quiescence, skip captures that cannot raise alpha |
| Checks in quiescence | When in check, search all replies |
| Time management | Uses the UCI clock; stops deepening after half the time budget |

`AlphaBetaAgent` has **singular extensions**; `ImprovedAgent` does not. In the book, `ImprovedAgent`
always plays the most frequent move, `AlphaBetaAgent` picks randomly by frequency.

## Neural network experiments

All networks have 3 linear layers with ReLU.

| Experiment | Idea | Status |
|------------|------|--------|
| Value network (769-384-192-1) | Learn a correction on top of the linear evaluation | Deprecated |
| Reinforcement learning | Improve the value network by self-play | Deprecated |
| Policy network (768-384-192-128) | Predict from- and to-square of the best move, to order moves | Optional, off by default |

**Value network.** Validation loss went from 0.0137 (linear) to 0.0096. A lower loss does not by itself
mean stronger play, and we have no match result for it.

**Reinforcement learning.** Deep Q-learning with a replay buffer, a target network and 10% random moves.
Chess is deterministic, so Q(s, a) is the value of the position after move a. It scored 14.5/50 against
the value network before RL (about -156 Elo).

**Policy network.** Validation loss 4.46 (guessing is about 8.3). It scored 29/50 (about +56 Elo) against
the agent without it. With 50 games that is too uncertain to call it an improvement.

### Deprecated files

| File | What it did | Replaced by |
|------|-------------|-------------|
| `non_linear_eval_deprecated.py` | Tapered evaluation with the hand-made values | `learned_utility.py` |
| `train_value_deprecated.py` | Trained the value network (`nn_weights.npz`) | no replacement |
| `neural_utility_deprecated.py` | Linear evaluation + value network correction | `learned_utility.py` |
| `train_rl_deprecated.py` | Reinforcement learning (`nn_weights_rl.npz`) | no replacement |

## Results

### Against Stockfish (`play_multiple_engine.py`)

10 games per level, 5 s per move, our agent always White.

| Skill level | Wins | Draws | Losses | Score |
|-------------|------|-------|--------|-------|
| 1 | 9 | 0 | 1 | 90% |
| 2 | 7 | 0 | 3 | 70% |
| 3 | 4 | 1 | 5 | 45% |
| 4 | 5 | 0 | 5 | 50% |
| 5 | 6 | 0 | 4 | 60% |
| 6 | 3 | 1 | 6 | 35% |
| **Total** | **34** | **2** | **24** | **58%** |

10 games per level is very few, which explains why level 5 looks easier than level 3.

### Value of each search technique (`test_techniques.py`)

Full agent against the agent with one technique switched off: 200 games each, 0.3 s per move.
Positive Elo means the technique helps. The range is the 95% interval.

| Switched off | W / D / L | Score | Elo | Range |
|--------------|-----------|-------|-----|-------|
| lmr | 90 / 26 / 84 | 51.5% | +10 | -35 to +56 |
| null_move | 84 / 32 / 84 | 50.0% | +0 | -44 to +44 |
| qs_check | 77 / 44 / 79 | 49.5% | -3 | -46 to +39 |
| history | 82 / 30 / 88 | 48.5% | -10 | -55 to +34 |
| killers | 94 / 24 / 82 | 53.0% | +21 | -24 to +67 |
| check_ext | 87 / 26 / 87 | 50.0% | +0 | -45 to +45 |
| delta | 94 / 24 / 82 | 53.0% | +21 | -24 to +67 |
| pvs | 80 / 24 / 96 | 46.0% | -28 | -74 to +17 |
| lmr | 86 / 35 / 79 | 51.7% | +12 | -32 to +56 |

**Every range includes 0**, so this test does not show that any single technique makes a measurable
difference. That does not prove they are useless: 200 games cannot detect differences much smaller than
about 45 Elo, and at longer thinking times the results may differ. `lmr` was run twice.

## Limitations

- Against Stockfish we only played White.
- The king tables are still the hand-made ones.
- The opening book is small (11 lines).

## All commands (Linux, macOS, Windows)

Run everything from the project root. Only the lines that differ per system are split up;
the `python -m ...` commands are identical everywhere.

### 1. Set up (once)

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
pip install -r requirements.txt
```

> If PowerShell refuses to run the activate script, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In the classic command prompt
> (cmd) use `.venv\Scripts\activate.bat` instead.

### 2. Download the training data (once)

The full database is very large, so we only downloaded the first 5 GB.

**Linux / macOS**

```bash
curl -r 0-5000000000 -o lichess_db_eval_5gb.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
```

**Windows (PowerShell)**: write `curl.exe`, because plain `curl` is a different command there

```powershell
curl.exe -r 0-5000000000 -o lichess_db_eval_5gb.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
```

Put the file in `fiveaichess/utilities/`. It is cut off at the end; the training scripts stop reading there.

### 3. Train (same on every system)

```bash
python fiveaichess/utilities/train_tapered.py fiveaichess/utilities/lichess_db_eval_5gb.jsonl.zst

# optional
python fiveaichess/utilities/hyperparam_tuning.py fiveaichess/utilities/lichess_db_eval_5gb.jsonl.zst --trials 30 --n 150000
# we also ran it with --trials 100
python -m fiveaichess.utilities.train_policy fiveaichess/utilities/lichess_db_eval_5gb.jsonl.zst
```

### 4. Test (same on every system)

```bash
python -m scripts.match                          # 200 games, AlphaBetaAgent vs ImprovedAgent
python -m scripts.test_techniques depth          # time and positions searched
python -m scripts.test_techniques match lmr      # 200 games with and without one technique
python -m scripts.play_self
python scripts/weight_change.py
```

Quick check of the evaluation: remove the black queen, the score should be clearly positive.

```bash
python -c "
import chess
from fiveaichess.utilities.learned_utility import LearnedTaperedUtility
b = chess.Board(); b.remove_piece_at(chess.D8)
print(LearnedTaperedUtility().board_value(b))"
```

`test_techniques match` appends to `test_techniques_results.csv`.

### 5. Play against Stockfish

Point `UCI_ENGINE_PATH` to the Stockfish binary, then start `play_engine`.

Install Stockfish with `sudo pacman -S stockfish` (Arch) or `sudo apt install stockfish` (Debian/Ubuntu).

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

For the series over levels 1-6, run `python -m scripts.play_multiple_engine` instead
(writes `stockfish_results.csv`).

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

### 7. Problems we ran into (Linux)

**Import errors with `typing_extensions` or `torch`**: Python picked up packages from outside the virtual
environment. Point it to the environment's own packages (adjust the Python version if needed):

```bash
PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages" python -m scripts.match
```

*todo?*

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
id name ImprovedAgent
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
| `play_multiple_engine.py` | Plays a series against several Stockfish levels |
| `test_techniques.py` | Measures the value of each search technique |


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