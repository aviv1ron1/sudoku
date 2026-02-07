# Agents

## DQN Agent

A Deep Q-Network agent that learns to solve Sudoku puzzles step-by-step.

### How it works

The agent observes the current board state and selects an action: placing a digit (1-9) in an empty cell. It receives reward feedback after each placement and continues until the board is full or a step limit is reached. One full puzzle = one episode.

### Observation space

The board is one-hot encoded into a tensor of shape `(10, 9, 9)`:
- Channel 0: empty cells (1 where cell is 0)
- Channels 1-9: digit presence (channel `d` is 1 where cell value is `d`)

This avoids implying ordinal relationships between digits.

### Action space

729 discrete actions (81 cells × 9 digits):
- Action index `i` maps to cell `(i // 9)` and digit `(i % 9) + 1`
- Actions targeting already-filled cells are masked out and never selected

### Policy

Epsilon-greedy over Q-values:
- With probability ε: pick a random valid action (exploration)
- With probability 1-ε: pick the valid action with the highest Q-value (exploitation)
- ε starts at 1.0 and decays to 0.05 over training

### Reward scheme

| Event | Reward |
|---|---|
| Correct digit placed | +1 |
| Wrong digit placed | -1 |
| Board completed | +10 |

### Learning algorithm: DQN

Two copies of the same CNN:
- **Policy network**: updated every training step via gradient descent
- **Target network**: a frozen copy, synced periodically (every N steps)

Training uses a **replay buffer** — a queue of past transitions `(state, action, reward, next_state, done)`. At each training step:
1. Sample a mini-batch from the replay buffer
2. Compute target: `r + γ * max_a' Q_target(next_state, a')` (or just `r` if done)
3. Compute loss: MSE between `Q_policy(state, action)` and target
4. Backpropagate and update policy network

The target network provides stable targets, preventing the feedback loop of the network chasing its own changing predictions.

### Network architecture

```
Input:  (10, 9, 9)  — one-hot encoded board
  ↓
Conv2d(10, 64, 3, padding=1) + ReLU     → (64, 9, 9)    receptive field: 3×3
  ↓
Conv2d(64, 128, 3, padding=1) + ReLU    → (128, 9, 9)   receptive field: 5×5
  ↓
Conv2d(128, 128, 3, padding=1) + ReLU   → (128, 9, 9)   receptive field: 7×7
  ↓
Conv2d(128, 64, 3, padding=1) + ReLU    → (64, 9, 9)    receptive field: 9×9
  ↓
Flatten                                  → (5184)
  ↓
Linear(5184, 729) + ReLU                → (729)
  ↓
Linear(729, 729)                        → (729)          Q-values
```

~4.6M parameters. 4 conv layers give a 9×9 receptive field — enough for each output neuron to "see" the entire board. ReLU activations introduce non-linearity (without them, stacked linear layers collapse into one).

### Curriculum learning

Difficulty is controlled by `num_clues` — more clues means fewer empty cells to fill.

- **Start**: 75 clues (6 empty cells) — nearly trivial
- **Progression**: track solve rate over last 50 episodes. When rate ≥ 90%, reduce clues by 1
- **End**: ~25-30 clues (standard hard Sudoku)

This prevents the agent from facing problems it has no chance of solving early in training.

### Training log

Every step is logged to a JSONL file with:
- `episode`, `step`: position in training
- `difficulty`, `epsilon`: current training parameters
- `board`, `givens`: board state before the action
- `action`: `{cell, digit}` — what the model chose
- `correct`: whether the digit matched the solution
- `reward`: reward received
- `done`, `solved`: whether the episode ended and whether the puzzle was fully solved

No Q-values are logged — only the top prediction (chosen action). This keeps log files small while providing full step-by-step replay capability through the frontend viewer.

### Training device

Auto-detected at startup:
1. CUDA (NVIDIA GPU) — if available
2. MPS (Apple Silicon) — if available
3. CPU — fallback

Current development uses Apple M1 Max (64GB, 32-core GPU, MPS backend). The model is small enough (~4.6M params) that any modern hardware trains it comfortably. Switching to CUDA requires zero code changes.
