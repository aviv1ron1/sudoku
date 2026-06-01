# Teaching a Neural Network to Solve Sudoku — From Zero to 86% on the Hardest Puzzles

*A weekend project that turned into a deep dive into reinforcement learning, curriculum training, and the surprising gap between "learning rules" and "solving puzzles."*

## The Idea

I wanted to see if a small neural network could learn to solve Sudoku from scratch — no hardcoded rules, no search trees, just reinforcement learning. The model would look at a board, pick a cell and a digit, get told whether it was right or wrong, and hopefully learn the game.

What I didn't expect was how many iterations it would take to get there, and how much the training strategy would matter more than the model itself.

## Day 1, Morning: The Foundation

The whole project started on a Friday morning. Within two hours I had the core pieces in place:

- **A CNN model** (~4M parameters) — 4 convolutional layers followed by fully connected layers. The board is one-hot encoded into 10 channels (empty + digits 1-9), giving an input shape of `(10, 9, 9)`. The key insight: 4 conv layers with 3x3 kernels gives exactly a 9x9 receptive field. Layer 1 sees 3x3, layer 2 sees 5x5, layer 3 sees 7x7, layer 4 sees 9x9 — full board coverage. Fewer layers and a neuron literally cannot see information from the far side of the board.

```
                         SudokuDQN Architecture (~4M params)

  INPUT                                                               OUTPUT
  ─────                                                               ──────

  ┌─────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
  │ Sudoku  │     │  Conv2d  │     │  Conv2d  │     │  Conv2d  │     │  Conv2d  │
  │  Board  │────▶│ 10 → 64  │────▶│ 64 → 128 │────▶│128 → 128 │────▶│128 → 64  │
  │ 10×9×9  │     │  3×3 pad │     │  3×3 pad │     │  3×3 pad │     │  3×3 pad │
  └─────────┘     │  + ReLU  │     │  + ReLU  │     │  + ReLU  │     │  + ReLU  │
                  └──────────┘     └──────────┘     └──────────┘     └──────────┘
  One-hot           sees 3×3        sees 5×5         sees 7×7         sees 9×9
  encoded           (local)         (neighbors)      (almost all)     (FULL BOARD)
                                                                          │
                                                                          │ Flatten
                                                                          ▼
                  ┌──────────┐     ┌──────────┐     ┌──────────┐
                  │  Q-values│     │  Linear  │     │  Linear  │
                  │   729    │◀────│ 729→729  │◀────│5184→729  │
                  │ (81×9)   │     │          │     │  + ReLU  │
                  └──────────┘     └──────────┘     └──────────┘
                       │
                       ▼
              ┌─────────────────┐
              │  Action Masking │  Mask invalid moves
              │  (constraints)  │  (filled cells + row/col/box violations)
              └─────────────────┘
                       │
                       ▼
              ┌─────────────────┐
              │    argmax Q     │  Pick the best legal move
              │  → cell, digit  │
              └─────────────────┘
```

- **A Sudoku RL environment** — gym-like interface where the agent observes the board, picks one of 729 actions (81 cells x 9 digits), and gets a reward (+1 for correct, -1 for wrong, +10 for completing the puzzle).

- **A DQN training loop** with replay buffer, epsilon-greedy exploration, and curriculum learning that starts the agent on nearly-trivial puzzles (75 clues, only 6 empty cells) and gradually ramps up difficulty.

The curriculum learning was critical from the start. Throwing a model at a standard Sudoku puzzle (17-25 clues) from the beginning would be like teaching a child calculus before arithmetic. The agent needs to experience success to learn what success looks like.

## Day 1, Afternoon: The Iteration Grind

This is where it got interesting. The first model trained (what I'd call "take 1") worked — sort of. It could solve easy puzzles but plateaued hard when difficulty increased. What followed was a rapid iteration cycle, each "take" exploring a different training hypothesis.

### Take 2: Baseline DQN
The straightforward implementation. Curriculum learning with epsilon-greedy exploration. Solve rate on the hardest benchmarks (17 clues): **79%**. A decent start, but the model needed too many backtracks to find solutions — averaging 429 backtracks per puzzle.

### Take 3: Constraint-Based Action Masking + Double DQN
Two changes that made a real difference:

1. **Action masking**: Instead of just hiding filled cells, I computed which digits were *actually valid* for each empty cell based on row/column/box constraints. The agent could only choose from constraint-legal moves. This is like telling a chess player "you can't move into check" — it doesn't solve the game for you, but it eliminates obviously illegal moves.

2. **Double DQN**: Using the policy network to *select* actions but the target network to *evaluate* them. This reduces the well-known overestimation bias in standard DQN where the max operator uses the same values for selection and evaluation.

Result: **80%** solve rate. Only a modest improvement in accuracy, but the model was more efficient — fewer backtracks needed per puzzle.

### Take 4: The Sweet Spot
This run nailed the hyperparameters. More aggressive curriculum progression (drop 3 clues instead of 2 when promoted), tuned epsilon decay, and longer training at each difficulty level.

At 1,000 episodes: **83% solve rate** with only 332 avg backtracks — the best model yet. But here's the funny thing: training longer actually hurt. At 10,000 episodes, the same approach dropped to 80%. The model was *overfitting to its training difficulty distribution*.

### Take 5: Dueling DQN
I tried a fancier architecture — dueling DQN that separates state value from action advantage. The theory is elegant: the model learns "how good is this board state?" independently from "how much better is this specific action than average?"

Result: **81%** at 1k episodes. Worse than take 4's simpler approach. More architecture doesn't always mean better learning. Sometimes the bottleneck isn't the model — it's the training signal.

### Take 6: Random Clue Sizes
This was the breakthrough. Instead of training at a fixed difficulty level and promoting when the agent got good enough, I randomized the number of clues during training. The agent would see a mix of easy and hard puzzles continuously, building robust generalization.

The results told the story:

| Checkpoint | Episodes | Solve Rate | Avg Backtracks |
|-----------|----------|------------|----------------|
| take6_1k  | 1,000    | 81%        | 385            |
| take6_2k  | 2,000    | 83%        | 338            |
| **take6_4k** | **4,000** | **86%** | **280**        |
| take6_6k  | 6,000    | 83%        | 347            |

**86% solve rate on 17-clue puzzles** — the hardest possible Sudoku (17 is the minimum number of clues for a unique solution). And the sweet spot was at 4,000 episodes — after that, performance degraded again. More training wasn't better; the *right amount* of training was better.

## The Solver: Logic + Learning

The raw model output is just Q-values — a ranking of how good each possible move looks. To actually solve puzzles reliably, I wrapped it in a hybrid solver that combines classical logic with the learned model:

1. **Logical deduction first**: Apply naked singles (cells with only one candidate) and hidden singles (digits that fit in only one cell in a row/column/box). These are free, guaranteed-correct moves that any Sudoku player learns first.

2. **Model-guided search**: When logic can't make progress, ask the model for its best guess. If the guess turns out wrong during solving, mask it and try the next-best prediction.

3. **Smart backtracking**: Only backtrack when all model predictions at a given depth are exhausted. This is much more efficient than brute-force backtracking.

This hybrid approach is key. The logical deduction handles maybe 30% of the work for free, and the model provides intelligent heuristics for the genuinely ambiguous decisions where logic alone can't determine the answer.

## The End-on-Wrong Bottleneck

One of the most interesting training dynamics I observed: the **end-on-wrong policy** creates an asymmetric training signal at hard difficulties.

When the agent makes a wrong first move, the episode terminates after 1 step — producing a single training sample. But a successful solve of a 19-cell puzzle produces 19 samples. The replay buffer fills with easy successes and barely learns from hard failures.

At 62 clues (19 empty cells), the solve rate plateaued around 50% and refused to reach the promotion threshold. The agent was bimodal: either a perfect solve or immediate death.

The fix I considered: don't terminate episodes on wrong moves at harder difficulties. Give the penalty but let the agent continue. Failed episodes would produce 15-19 training samples instead of 1-2. The randomized clue approach (take 6) partially solved this by ensuring the model always had easier puzzles to learn from alongside the hard ones.

## The Chrome Extension: From Model to Product

Once the model was good enough, I wanted to see it work in the real world. So I built a Chrome extension that solves puzzles on livesudoku.com.

The architecture is a three-layer injection:

1. **Background service worker** — handles navigation and injects scripts
2. **Content script** — bridges the extension and the page
3. **Page script** (injected into MAIN world) — extracts the puzzle state from livesudoku.com's JavaScript globals and fills in the solution by calling the site's own `displaycell()` function

A local Flask server wraps the solve.py solver, accepting POST requests with the board state and returning the solution. The extension extracts the puzzle, sends it to localhost, gets the answer back, and fills it in.

Watching the model instantly solve a puzzle that would take me 20 minutes was deeply satisfying — and slightly unsettling.

## What the Benchmarks Reveal

All benchmarks were run against 1,000 puzzles with 17 clues (minimum for a unique solution), filtered to exclude puzzles solvable by logic alone. This means every benchmark puzzle genuinely requires reasoning beyond simple elimination.

| Model | Solve Rate | Avg Model Queries | Avg Backtracks |
|-------|-----------|-------------------|----------------|
| take2_1k | 79% | 229 | 429 |
| take3_1k | 80% | 216 | 403 |
| **take4_1k** | **83%** | **182** | **332** |
| take4_10k | 80% | 210 | 388 |
| take5_1k | 81% | 208 | 386 |
| take6_2k | 83% | 185 | 338 |
| **take6_4k** | **86%** | **156** | **280** |
| take6_6k | 83% | 189 | 347 |

Two patterns stand out:

1. **Training longer doesn't always help.** Take 4 peaked at 1k episodes and degraded at 10k. Take 6 peaked at 4k and degraded at 6k. There's a sweet spot where the model has learned useful patterns but hasn't overfit to its training distribution.

2. **The best model isn't just more accurate — it's more efficient.** Take6_4k doesn't just solve more puzzles, it does so with 35% fewer backtracks than take2. Better training produces a model with better intuition, not just better memorization.

## Working with Ralph: AI-Driven Development

Here's the part I haven't mentioned yet: I didn't write most of this code by hand. I used [Ralph](https://github.com/anthropics/ralph), an autonomous coding agent, to implement each feature from structured PRDs (Product Requirement Documents). My workflow was: I think about what I want, write a `prd.json` describing it with user stories and acceptance criteria, hand it to Ralph, and Ralph creates a branch, implements the code, and verifies it passes all the criteria.

This is what that looked like in practice.

### Step 1: The Core DQN Pipeline

The first PRD I wrote had 6 user stories — the entire RL foundation:

| Story | What I Asked For | What Ralph Built |
|-------|-----------------|-----------------|
| US-001 | CNN model definition | `model.py` — SudokuDQN with exact layer specs, smoke test |
| US-002 | Sudoku RL environment | `env.py` — gym-like env with one-hot encoding, device auto-detection |
| US-003 | Replay buffer | ReplayBuffer class in `train.py` |
| US-004 | DQN training loop | Policy + target networks, epsilon-greedy, TD loss |
| US-005 | Curriculum learning | Automatic difficulty progression from 75 to 25 clues |
| US-006 | JSONL training logger | Step-by-step logging for replay and analysis |

Each acceptance criterion was specific and testable: *"Forward pass accepts input shape (batch, 10, 9, 9) and returns (batch, 729)"*, *"When solve rate >= 90%, num_clues decreases by 1"*. Ralph implemented all six stories, ran the smoke tests, and the whole pipeline worked on the first pass. Branch: `ralph/sudoku-dqn`.

The key here is that I did the thinking — I chose CNN over Transformer, decided on one-hot encoding, calculated the 4-layer receptive field requirement, designed the reward scheme. Ralph executed the implementation. I was the architect; Ralph was the builder.

### Step 2: Training Replay Viewer

After the first training runs, I needed to *see* what the agent was doing. I wrote a PRD for an HTML-based training replay viewer with 4 stories:

1. **JSONL file loader** — load button, parse each line, count episodes
2. **Board rendering** — 9x9 grid with thick box borders, green/red highlighting for correct/wrong moves
3. **Playback controls** — play, pause, stop, speed slider, step forward/back
4. **Step info panel** — episode number, difficulty, epsilon, reward, action taken

Ralph built the whole thing as a self-contained `frontend/replay.html`. Branch: `ralph/training-replay-viewer`. Being able to watch the agent learn step-by-step was crucial for debugging the training dynamics — I could see *exactly* where and why the agent was making bad decisions.

### Step 3: Reward Shaping Experiments

Now the iterative phase began. I'd watch the training replays, form a hypothesis about what was going wrong, write a PRD, and let Ralph implement it.

**Hypothesis: "The agent doesn't get a clear enough signal when it's wrong."**

PRD for `ralph/env-reward-shaping`:
- US-001: End episode immediately on wrong placement (don't let it corrupt the board)
- US-002: Differentiate penalties — -0.5 for a plausible wrong guess, -1.0 for a constraint-violating one

The acceptance criteria were surgical: *"Wrong placement returns the board state unchanged (no call to self.puzzle.set())"*, *"Constraint check uses current puzzle state (not solution)"*. Ralph implemented both, and the reward shaping gave the agent a richer learning signal.

**Hypothesis: "Maybe ending on wrong is too harsh — let the agent retry."**

PRD for `ralph/retry-on-wrong`:
- US-001: Don't end episode on wrong placement, allow retries
- US-002: Update smoke test to verify the new behavior

Result: worse performance. Turns out letting the agent continue after mistakes at easy difficulties just taught it to be sloppy. The end-on-wrong policy was better for precision. I noted the result and moved on — that's the value of fast iteration. Branch created, experiment run, conclusion drawn, all in under 30 minutes.

### Step 4: Constraint Masking + Double DQN

**Hypothesis: "The agent wastes capacity learning to avoid obviously invalid moves."**

PRD for `ralph/constraint-masking-ddqn`:
- US-001: Constraint-based action masking — only allow moves that don't violate row/column/box rules
- US-002: Switch back to end-on-wrong (confirmed it was better)
- US-003: Implement Double DQN (use policy net to select, target net to evaluate)

This was the "take 3" that brought solve rate to 80%. The action masking was the bigger win — it meant the agent never wasted a training step on a move that was obviously illegal.

### Step 5: Benchmarking Infrastructure

To stop guessing and start measuring, I needed repeatable benchmarks. PRD for `ralph/benchmark`:

- US-001: `benchmark_create.py` — generate puzzle sets filtered to exclude logic-solvable ones, save as JSON with seeds for reproducibility
- US-002: `benchmark_run.py` — run a model against a benchmark, output CSV with solve rate, avg queries, avg backtracks

The key detail in the acceptance criteria: *"Puzzles that are fully solvable by logical deduction alone (naked singles + hidden singles) are discarded and regenerated."* This ensured the benchmark only tested the model's actual reasoning ability, not its ability to apply simple rules the solver handles for free. The append-to-CSV design meant I could run different checkpoints against the same benchmark and build up a comparison table over time.

### Step 6: Random Clue Training (The Breakthrough)

After watching take 4 plateau and take 5 underperform, I had a new idea: what if the model trained on a *mix* of difficulties simultaneously instead of a fixed curriculum?

PRD for `ralph/random-clues`:
- US-001: Each episode samples a random clue count between the frontier difficulty and the start difficulty. Only frontier-difficulty episodes count toward promotion.
- US-002: More aggressive curriculum defaults (promote at 60% instead of 70%, drop 3 clues instead of 2, higher epsilon reset)

The acceptance criteria were precise about the subtleties: *"The solve rate window (recent_solves) is only updated for episodes at the frontier difficulty (where sampled clues == num_clues), since easier puzzles shouldn't count toward promotion."* This was the crucial detail — without it, the model would get promoted based on easy puzzle performance and fail at the frontier.

This produced take 6, and the 4k-episode checkpoint hit 86% — the best model in the project.

### Step 7: The Chrome Extension

The final PRD was the most fun. Three user stories to go from a Python model to a browser tool:

- US-001: Local HTTP server (`solve_server.py`) — stdlib `http.server`, CORS headers, POST `/solve`, model loaded once at startup
- US-002: Chrome extension popup — difficulty dropdown, start/stop button, status line
- US-003: Content script — extract puzzle from livesudoku.com's globals, call the server, fill in answers with a 100ms delay between cells for visual effect

The PRD specified the exact page globals to read (`window.fixedcells`, `window.cellcontent`), the three-layer injection architecture (background worker → content script → page script), and even the user-facing status messages. Ralph built it across 4 files (`manifest.json`, `popup.js`, `background.js`, `content.js`, `page_script.js`), and after a bit of debugging, it worked. The commit message says it all: *"it works"*.

### The Ralph Workflow in Practice

The pattern that emerged:

1. **I think** — analyze training results, watch replays, form a hypothesis
2. **I write a PRD** — user stories with precise acceptance criteria
3. **Ralph implements** — creates a branch, writes the code, runs smoke tests
4. **I evaluate** — train the model, run benchmarks, check results
5. **Loop** — the result informs the next hypothesis

Each cycle took 30-60 minutes. The PRDs forced me to think precisely about what I wanted before any code was written. The acceptance criteria served as both specification and test — if Ralph's implementation met all the criteria, it was correct by definition.

Over 7 PRDs and ~20 user stories, Ralph implemented the entire codebase. My job was the creative work: choosing architectures, designing experiments, interpreting results, and deciding what to try next. Ralph's job was the mechanical work: turning precise specifications into working code.

The total project — from empty repo to a Chrome extension solving real Sudoku puzzles at 86% accuracy — took two days. Not because the code was simple, but because the bottleneck was thinking, not typing.

## The Duel Mode

For fun, I built a terminal-based duel mode where you play against the model side-by-side. Split screen, curses UI, the model auto-plays with a configurable delay between moves. You use arrow keys and type digits.

Spoiler: the model is faster than me. Much faster.

## What I Learned

**Architecture matters less than training strategy.** The CNN architecture barely changed across 6 takes. What changed was *how* the model was trained — curriculum pacing, action masking, difficulty randomization. The model that worked best (take 6) used the same basic architecture as the one that worked worst.

**Curriculum learning is non-obvious.** The intuition "start easy, get harder" is correct, but the details matter enormously. Fixed difficulty promotion vs. randomized difficulty exposure produced dramatically different results. The randomized approach won because it maintained training signal diversity throughout the process.

**Hybrid approaches beat pure approaches.** The solver that combines logical deduction with learned heuristics massively outperforms either approach alone. Logic handles the easy deductions for free; the model provides intelligent guesses for the genuinely hard decisions.

**More training can hurt.** This was counterintuitive. But it makes sense: the model starts overfitting to its current difficulty distribution, losing the general reasoning capability it built earlier. Early stopping isn't just for supervised learning.

**The whole thing took two days.** From first commit to a working Chrome extension that solves real Sudoku puzzles in the browser. The model training runs on an M1 Mac — no cloud GPUs needed. The 4M parameter model fits comfortably in memory and runs inference in milliseconds.

## The Numbers

- **Model size**: ~4M parameters
- **Architecture**: 4-layer CNN + 2 FC layers
- **Training**: 4,000 episodes, ~30 minutes on Apple M1 Max
- **Best solve rate**: 86% on 17-clue puzzles (the hardest possible)
- **Benchmark**: 1,000 puzzles, logic-only-solvable puzzles excluded
- **Total project time**: 2 days (Feb 7-8, 2026)

---

*The code is available on GitHub. The model checkpoint is included — you can run the solver or the Chrome extension yourself.*
