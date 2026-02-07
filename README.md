# Sudoku RL — Learning to Solve Sudoku with Deep Reinforcement Learning

A deep RL agent that learns to solve Sudoku step-by-step using DQN with a CNN backbone.

## Design rationale

### Why CNN?

The first question when choosing an architecture is: **what kind of data am I looking at?**

- Images/grids → CNN (exploits spatial locality)
- Sequences → RNN/Transformer (exploits ordering)
- Graphs → GNN (exploits relational structure)
- Flat features → MLP (no structure to exploit)

A Sudoku board is a 2D grid, so CNN is the natural starting point. But does the spatial locality assumption hold? A cell at (0,0) is constrained by:
- Its **row**: (0,1) through (0,8) — spans the full width
- Its **column**: (1,0) through (8,0) — spans the full height
- Its **box**: (0,0)-(2,2) — this one is local

Sudoku has a mix of local constraints (box) and global constraints (row/col). A single 3x3 conv filter only sees immediate neighbors. To cover the whole board, we need enough layers for the **receptive field** to reach 9x9:

```
Layer 1: sees 3×3 of input
Layer 2: sees 5×5 (each cell already covers 3×3)
Layer 3: sees 7×7
Layer 4: sees 9×9 ← full board coverage
```

Each layer adds 1 cell of reach per direction (+2 total), so 4 layers is exactly enough. Fewer layers and a neuron literally cannot access information from the far side of the board.

A Transformer (every cell attends to every cell) would handle global constraints more naturally, but is heavier machinery for a 9×9 grid. A GNN with edges for row/col/box constraints is elegant but adds implementation complexity. CNN is the simplest architecture that works.

### Why one-hot encoding?

Raw digits (0-9) as a single channel implies ordinal relationships — 3 is "closer to" 4 than to 7. But Sudoku digits are categorical, not ordinal. One-hot encoding (10 channels: empty + digits 1-9) removes this false assumption. The network sees a tensor of shape `(10, 9, 9)`, like a 10-channel image.

### Why this model size (~4M params)?

An expert sizes the network by thinking about problem complexity:

- **The rules are simple**: three constraints (row, column, box). The model needs to learn rules, not memorize boards.
- **Input/output ratio**: input is 810 values (10×9×9), output is 729 values (81 cells × 9 digits). The network shouldn't bottleneck between these.
- **Start small**: the smallest network that plausibly works. You can always scale up; debugging an oversized network is painful.

Most parameters live in the flatten→FC transition (5184→729 = ~3.8M params). The conv layers themselves are lightweight (~300K). The FC hidden layer uses 729 units — matching the output size — rather than an arbitrary bottleneck, since each cell's Q-values depend on distinct spatial information that aggressive compression could lose.

Going deeper (more conv layers) has diminishing returns past full receptive field coverage. Going wider (more filters per layer) isn't needed either — there aren't that many distinct spatial patterns in Sudoku (row constraint, column constraint, box constraint, combinations).

### What is a Q-value?

`Q(state, action)` answers: **"If I'm in this state and take this action, what total reward do I expect from here until the episode ends?"**

For example, if the board is nearly solved and the agent places the correct last digit:
- Q ≈ +1 (correct) + 10 (completion) = 11

If it places a wrong digit:
- Q ≈ -1 (wrong) + whatever future steps yield

The agent's strategy: **always pick the action with the highest Q-value.** The neural network learns to predict Q-values accurately — that's what "Deep Q-Network" means.

### Why 729 output neurons?

An action is "place digit D in cell (R, C)". The possible actions:

- 81 cells × 9 digits = **729 possible actions**

Each output neuron is the Q-value for one action. The agent looks at all 729, masks out illegal ones (already-filled cells), and picks the highest. Index 0 = "place 1 at (0,0)", index 728 = "place 9 at (8,8)".

## Architecture: CNN-based DQN

### Input representation
- One-hot encode each cell: 10 channels (0=empty, 1-9=digits)
- Input shape: `(10, 9, 9)` — works naturally with conv layers
- Configurable: for size N, input is `(N+1, N, N)`

### Network
- 4 conv layers: `Conv2d(10, 64, 3, padding=1)` → `Conv2d(64, 128, 3, padding=1)` → `Conv2d(128, 128, 3, padding=1)` → `Conv2d(128, 64, 3, padding=1)`, each followed by ReLU
- Flatten → FC(64×9×9, 729) → ReLU → FC(729, 729)
- Output: 729 Q-values (81 cells × 9 digits)
- ~4M parameters

### DQN components
- **Policy network** + **target network** (copy updated periodically)
- **Replay buffer** storing `(state, action, reward, next_state, done)` transitions
- **Epsilon-greedy** exploration: start ε=1.0, decay to 0.05
- **Action masking**: mask out cells that already have values (given clues + already placed)

### Reward scheme
- `+1` correct digit placed
- `-1` wrong digit placed
- `+10` board completed
- Invalid actions (filled cells) masked out, never chosen

### Curriculum learning
- Difficulty = number of empty cells (fewer clues = harder)
- **Start**: 6 empty cells (75 clues) — nearly trivial
- **Progression**: track solve rate over last 50 episodes. When rate ≥ 70%, drop `num_clues` by 2
- **Epsilon reset**: on promotion, epsilon resets to 0.3 so the agent explores at the new difficulty level before settling into exploitation
- **End**: ~25-30 clues (standard hard Sudoku)

### Training loop
1. Generate a puzzle at current difficulty
2. Agent interacts step-by-step: observe board → pick action → get reward → observe new board
3. Store transitions in replay buffer
4. Sample mini-batches, compute TD loss, update policy network
5. Periodically sync target network
6. After each episode, update solve rate and adjust difficulty if threshold met

### Training log

Training outputs a JSONL file (one JSON object per line, per step) for step-by-step replay and analysis:

```json
{
  "episode": 42,
  "step": 3,
  "difficulty": 75,
  "epsilon": 0.82,
  "board": [0,0,3,...],
  "givens": [false,false,true,...],
  "action": {"cell": 15, "digit": 7},
  "correct": true,
  "reward": 1.0,
  "done": false,
  "solved": false
}
```

Every step is logged. No Q-values are stored — only the chosen action and whether it was correct. The `frontend/index.html` viewer can visualize individual steps, with correct placements in green and wrong ones in red.

### Device handling

Training runs on Apple M1 Max (MPS backend). The code auto-detects the available device:

```python
if torch.cuda.is_available():
    device = torch.device("cuda")    # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = torch.device("mps")     # Apple Silicon
else:
    device = torch.device("cpu")     # fallback
```

All tensors and models use `.to(device)`. Switching to CUDA (e.g. RTX 3080, HPC) requires zero code changes — just run on a machine with an NVIDIA GPU.

## Project structure
- `sudoku.py` — Puzzle generator and board representation
- `model.py` — CNN network definition (PyTorch)
- `env.py` — Sudoku RL environment (gym-like interface)
- `train.py` — DQN training loop with replay buffer
- `frontend/index.html` — Board visualizer

## Next steps

### Continue-on-wrong for harder puzzles

The current end-on-wrong policy creates a training signal problem at harder difficulties. When the agent makes a wrong first move, the episode terminates after 1 step — producing a single training sample. A successful solve of a 19-cell puzzle produces 19 samples. The agent over-learns from easy puzzles it can solve and under-learns from the hard ones it fails on.

At 62 clues (19 empty cells), solve rate plateaus around 50% and won't reach the promotion threshold. The agent is bimodal: either a perfect solve or an early death with almost no learning.

The fix: **don't terminate the episode on wrong moves at harder difficulties.** Give the penalty (-1) but let the agent continue. This means:
- Failed episodes produce 15-19 training samples instead of 1-2
- The agent sees more board states and learns from its mistakes
- It can learn "what comes after a mistake" instead of only learning from perfect runs

This could be difficulty-gated — end-on-wrong for easy puzzles (where it teaches precision) and continue-on-wrong for harder puzzles (where training signal matters more).

## Dependencies
- Python 3.12+
- PyTorch
- NumPy
