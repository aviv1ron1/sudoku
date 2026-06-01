"""Training infrastructure for Sudoku DQN agent."""

import json
import random
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from model import SudokuDQN
from env import SudokuEnv


class ReplayBuffer:
    """Fixed-size buffer to store experience tuples for DQN training.
    
    Stores transitions (state, action, reward, next_state, done) and provides
    random sampling for training. When capacity is reached, oldest transitions
    are automatically dropped (FIFO).
    """
    
    def __init__(self, capacity: int, device: torch.device):
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            device: Device to create tensors on (cuda/mps/cpu)
        """
        self.buffer: deque = deque(maxlen=capacity)
        self.device = device
    
    def push(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool
    ) -> None:
        """Add a transition to the buffer.
        
        Args:
            state: Current state tensor (10, 9, 9)
            action: Action taken (0-728)
            reward: Reward received
            next_state: Next state tensor (10, 9, 9)
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[
        torch.Tensor,  # states
        torch.Tensor,  # actions
        torch.Tensor,  # rewards
        torch.Tensor,  # next_states
        torch.Tensor   # dones
    ]:
        """Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones) as tensors
            - states: (batch_size, 10, 9, 9)
            - actions: (batch_size,)
            - rewards: (batch_size,)
            - next_states: (batch_size, 10, 9, 9)
            - dones: (batch_size,)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Stack states and next_states into batched tensors
        states_tensor = torch.stack(states).to(self.device)
        next_states_tensor = torch.stack(next_states).to(self.device)
        
        # Convert actions, rewards, dones to tensors
        actions_tensor = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device)
        
        return states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)


if __name__ == "__main__":
    # Smoke test
    print("Running ReplayBuffer smoke test...")
    
    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Create buffer
    buffer = ReplayBuffer(capacity=1000, device=device)
    
    # Add some transitions
    for i in range(10):
        state = torch.randn(10, 9, 9)
        action = i * 10
        reward = float(i)
        next_state = torch.randn(10, 9, 9)
        done = i == 9
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer size after 10 pushes: {len(buffer)}")
    assert len(buffer) == 10, "Buffer should contain 10 transitions"
    
    # Sample a batch
    batch_size = 4
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)
    
    print(f"Sampled batch shapes:")
    print(f"  states: {states.shape}")
    print(f"  actions: {actions.shape}")
    print(f"  rewards: {rewards.shape}")
    print(f"  next_states: {next_states.shape}")
    print(f"  dones: {dones.shape}")
    
    assert states.shape == (batch_size, 10, 9, 9), f"Expected states shape (4, 10, 9, 9), got {states.shape}"
    assert actions.shape == (batch_size,), f"Expected actions shape (4,), got {actions.shape}"
    assert rewards.shape == (batch_size,), f"Expected rewards shape (4,), got {rewards.shape}"
    assert next_states.shape == (batch_size, 10, 9, 9), f"Expected next_states shape (4, 10, 9, 9), got {next_states.shape}"
    assert dones.shape == (batch_size,), f"Expected dones shape (4,), got {dones.shape}"
    
    # Test capacity limit
    buffer_small = ReplayBuffer(capacity=5, device=device)
    for i in range(10):
        state = torch.randn(10, 9, 9)
        buffer_small.push(state, i, float(i), state, False)
    
    print(f"Small buffer size after 10 pushes (capacity=5): {len(buffer_small)}")
    assert len(buffer_small) == 5, "Buffer should be capped at capacity"
    
    print("\n✓ All smoke tests passed!")



def save_checkpoint(
    path: str,
    policy_net: SudokuDQN,
    target_net: SudokuDQN,
    optimizer: optim.Adam,
    epsilon: float,
    num_clues: int,
    episode: int,
    recent_solves: deque,
) -> None:
    """Save training checkpoint to disk."""
    torch.save({
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epsilon': epsilon,
        'num_clues': num_clues,
        'episode': episode,
        'recent_solves': list(recent_solves),
    }, path)


def load_checkpoint(path: str, device: torch.device):
    """Load training checkpoint from disk. Returns the checkpoint dict."""
    return torch.load(path, map_location=device, weights_only=False)


def train_dqn(
    num_episodes: int = 1000,
    batch_size: int = 32,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.9995,
    learning_rate: float = 1e-4,
    target_update_freq: int = 10,
    buffer_capacity: int = 10000,
    min_buffer_size: int = 1000,
    num_clues_start: int = 75,
    num_clues_min: int = 25,
    curriculum_window: int = 50,
    curriculum_threshold: float = 0.6,
    curriculum_drop: int = 3,
    epsilon_on_promote: float = 0.4,
    clue_range_enabled: bool = True,
    max_steps: int = 100,
    log_path: Optional[str] = "logs/train.jsonl",
    log_freq: int = 20,
    save_path: str = "checkpoints/latest.pt",
    load_path: Optional[str] = None,
    checkpoint_freq: int = 50,
) -> None:
    """
    Train DQN agent to solve Sudoku puzzles with curriculum learning.
    
    Args:
        num_episodes: Number of episodes to train
        batch_size: Batch size for training
        gamma: Discount factor
        epsilon_start: Initial exploration rate
        epsilon_end: Final exploration rate
        epsilon_decay: Epsilon decay rate per episode
        learning_rate: Learning rate for optimizer
        target_update_freq: Episodes between target network updates
        buffer_capacity: Replay buffer capacity
        min_buffer_size: Minimum buffer size before training starts
        num_clues_start: Starting number of clues (easier puzzles)
        num_clues_min: Minimum number of clues (hardest puzzles)
        curriculum_window: Number of episodes to track for solve rate
        curriculum_threshold: Solve rate threshold to increase difficulty
        curriculum_drop: Number of clues to drop when promoting difficulty
        epsilon_on_promote: Reset epsilon to this value on difficulty promotion
        max_steps: Maximum steps per episode
        log_path: Path to JSONL log file (None to disable logging)
        log_freq: Log every N episodes (default 20)
        save_path: Path to save checkpoints
        load_path: Path to load checkpoint from (None to start fresh)
        checkpoint_freq: Save checkpoint every N episodes
    """
    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Initialize environment
    env = SudokuEnv()
    
    # Initialize networks
    policy_net = SudokuDQN().to(device)
    target_net = SudokuDQN().to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()  # Target network is always in eval mode
    
    # Initialize optimizer and loss
    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # Initialize replay buffer
    replay_buffer = ReplayBuffer(capacity=buffer_capacity, device=device)
    
    # Training state
    epsilon = epsilon_start
    num_clues = num_clues_start
    start_episode = 0

    # Curriculum learning: track solve rate over recent episodes
    recent_solves: deque = deque(maxlen=curriculum_window)

    # Load from checkpoint if requested
    if load_path:
        ckpt_file = Path(load_path)
        if ckpt_file.exists():
            ckpt = load_checkpoint(load_path, device)
            policy_net.load_state_dict(ckpt['policy_net'])
            target_net.load_state_dict(ckpt['target_net'])
            optimizer.load_state_dict(ckpt['optimizer'])
            epsilon = ckpt['epsilon']
            num_clues = ckpt['num_clues']
            start_episode = ckpt['episode'] + 1
            recent_solves = deque(ckpt['recent_solves'], maxlen=curriculum_window)
            print(f"Loaded checkpoint: {load_path} (episode {start_episode}, epsilon={epsilon:.3f}, clues={num_clues})")
        else:
            print(f"No checkpoint found at {load_path}, starting fresh")

    # Ensure save directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_file = None
    if log_path:
        log_file_path = Path(log_path)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_file_path, 'a')
        print(f"Logging to: {log_file_path}")

    end_episode = start_episode + num_episodes
    print(f"\nTraining episodes {start_episode} to {end_episode - 1} ({num_episodes} episodes)...")
    print(f"Epsilon: {epsilon:.3f} -> {epsilon_end} (decay: {epsilon_decay})")
    clue_range_status = "enabled" if clue_range_enabled else "disabled"
    print(f"Curriculum: clues={num_clues} -> {num_clues_min} (threshold: {curriculum_threshold * 100:.0f}% over {curriculum_window} episodes, drop {curriculum_drop}, epsilon reset to {epsilon_on_promote}, clue range: {clue_range_status})")

    for episode in range(start_episode, end_episode):
        # Sample random clue count from range [num_clues, num_clues_start] if enabled
        actual_clues = random.randint(num_clues, num_clues_start) if clue_range_enabled else num_clues
        
        # Reset environment
        state = env.reset(num_clues=actual_clues)
        episode_reward = 0.0
        episode_steps = 0
        solved = False
        
        for step in range(max_steps):
            # Get valid actions (action masking)
            valid_actions = env.get_valid_actions()
            
            if not valid_actions:
                # No valid actions left (board is full)
                break
            
            # Epsilon-greedy action selection with masking
            if random.random() < epsilon:
                # Exploration: random valid action
                action = random.choice(valid_actions)
            else:
                # Exploitation: best valid action according to Q-values
                with torch.no_grad():
                    state_batch = state.unsqueeze(0)  # Add batch dimension
                    q_values = policy_net(state_batch).squeeze(0)  # (729,)
                    
                    # Mask invalid actions with very negative values
                    masked_q_values = torch.full((729,), float('-inf'), device=device)
                    masked_q_values[valid_actions] = q_values[valid_actions]
                    
                    # Select action with highest Q-value among valid actions
                    action = int(masked_q_values.argmax().item())
            
            # Take action
            next_state, reward, done, info = env.step(action)
            episode_reward += reward
            episode_steps += 1
            
            if info.get('solved', False):
                solved = True
            
            # Log step to JSONL file (only sampled episodes)
            if log_file and env.puzzle is not None and episode % log_freq == 0:
                # Decode action to cell and digit
                action_cell = action // 9
                action_digit = (action % 9) + 1
                
                # Get board and givens as flat arrays from cells
                board_flat = []
                givens_flat = []
                for row in env.puzzle.cells:
                    for cell in row:
                        board_flat.append(cell.value)
                        givens_flat.append(cell.given)
                
                log_entry = {
                    "episode": episode,
                    "step": step,
                    "difficulty": actual_clues,
                    "epsilon": epsilon,
                    "board": board_flat,
                    "givens": givens_flat,
                    "action": {
                        "cell": action_cell,
                        "digit": action_digit
                    },
                    "correct": info.get('correct', False),
                    "reward": reward,
                    "done": done,
                    "solved": solved
                }
                log_file.write(json.dumps(log_entry) + '\n')
                log_file.flush()
            
            # Store transition in replay buffer
            replay_buffer.push(state, action, reward, next_state, done)
            
            # Move to next state
            state = next_state
            
            # Train if buffer has enough samples
            if len(replay_buffer) >= min_buffer_size:
                # Sample batch from replay buffer
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
                
                # Compute current Q-values: Q(s, a)
                current_q_values = policy_net(states)  # (batch, 729)
                current_q_values = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # (batch,)
                
                # Compute target Q-values using Double DQN: r + gamma * Q_target(s', argmax_a' Q_policy(s', a'))
                with torch.no_grad():
                    # Use policy network to select best actions
                    policy_next_q_values = policy_net(next_states)  # (batch, 729)
                    best_actions = policy_next_q_values.argmax(1)  # (batch,)
                    
                    # Use target network to evaluate those actions
                    target_next_q_values = target_net(next_states)  # (batch, 729)
                    max_next_q_values = target_next_q_values.gather(1, best_actions.unsqueeze(1)).squeeze(1)  # (batch,)
                    
                    target_q_values = rewards + gamma * max_next_q_values * (1 - dones)
                
                # Compute loss
                loss = criterion(current_q_values, target_q_values)
                
                # Optimize
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()
            
            if done:
                break
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        # Curriculum learning: track solve rate and adjust difficulty
        # Only track solves at frontier difficulty (hardest unlocked)
        if actual_clues == num_clues:
            recent_solves.append(solved)
        
        if len(recent_solves) == curriculum_window:
            solve_rate = sum(recent_solves) / len(recent_solves)
            
            if solve_rate >= curriculum_threshold and num_clues > num_clues_min:
                num_clues = max(num_clues_min, num_clues - curriculum_drop)
                old_epsilon = epsilon
                epsilon = max(epsilon, epsilon_on_promote)
                print(f"\n{'='*60}")
                print(f"Difficulty increased! New difficulty: {num_clues} clues (dropped {curriculum_drop})")
                print(f"Solve rate over last {curriculum_window} episodes: {solve_rate * 100:.1f}%")
                print(f"Epsilon reset: {old_epsilon:.3f} -> {epsilon:.3f}")
                print(f"{'='*60}\n")
                # Clear the window to start fresh at new difficulty
                recent_solves.clear()
        
        # Update target network
        if (episode + 1) % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())
            print(f"Episode {episode + 1}: Target network updated")

        # Save checkpoint periodically
        if (episode + 1) % checkpoint_freq == 0:
            save_checkpoint(save_path, policy_net, target_net, optimizer,
                            epsilon, num_clues, episode, recent_solves)

        # Print progress
        if (episode + 1) % 10 == 0:
            solve_rate = sum(recent_solves) / len(recent_solves) if recent_solves else 0.0
            difficulty_str = f"{actual_clues} clues" if actual_clues == num_clues else f"{actual_clues} clues (frontier: {num_clues})"
            print(f"Episode {episode + 1}/{end_episode} | "
                  f"Difficulty: {difficulty_str} | "
                  f"Steps: {episode_steps} | "
                  f"Reward: {episode_reward:.1f} | "
                  f"Solved: {solved} | "
                  f"Solve rate: {solve_rate * 100:.1f}% | "
                  f"Epsilon: {epsilon:.3f} | "
                  f"Buffer: {len(replay_buffer)}")

    # Save final checkpoint
    final_episode = end_episode - 1 if num_episodes > 0 else start_episode
    save_checkpoint(save_path, policy_net, target_net, optimizer,
                    epsilon, num_clues, final_episode, recent_solves)
    print(f"Checkpoint saved to: {save_path}")

    # Close log file
    if log_file:
        log_file.close()
        print(f"\nLog file closed: {log_path}")

    print("\nTraining complete!")

    if log_path:
        from analyze import analyze
        summary = analyze(log_path)
        print()
        print(summary)
        output_path = Path(log_path).with_suffix(".txt")
        output_path.write_text(summary + "\n")
        print(f"\nAnalysis saved to: {output_path}")


if __name__ == "__main__":
    # Check if we're running the smoke test or training
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] in ("train", "resume"):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        parser.add_argument("-n", "--episodes", type=int, default=100)
        parser.add_argument("--save", default="checkpoints/latest.pt", help="path to save checkpoints")
        parser.add_argument("--load", default=None, help="path to load checkpoint from")
        parser.add_argument("--log-freq", type=int, default=20, help="log every N episodes (default 20)")
        parser.add_argument("--curriculum-threshold", type=float, default=0.6, help="solve rate to promote difficulty (default 0.6)")
        parser.add_argument("--curriculum-drop", type=int, default=3, help="clues to drop per promotion (default 3)")
        parser.add_argument("--epsilon-on-promote", type=float, default=0.4, help="reset epsilon to this on promotion (default 0.4)")
        parser.add_argument("--no-clue-range", action="store_true", help="disable random clue range (always train at frontier)")
        args = parser.parse_args()
        # For 'resume', default --load to same as --save if not specified
        load = args.load
        if args.command == "resume" and load is None:
            load = args.save
        # Generate timestamped log filename
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"logs/train_{timestamp}.jsonl"
        train_dqn(
            num_episodes=args.episodes,
            num_clues_start=80,
            num_clues_min=25,
            log_freq=args.log_freq,
            log_path=log_path,
            curriculum_window=50,
            curriculum_threshold=args.curriculum_threshold,
            curriculum_drop=args.curriculum_drop,
            epsilon_on_promote=args.epsilon_on_promote,
            clue_range_enabled=not args.no_clue_range,
            save_path=args.save,
            load_path=load,
        )
    else:
        # Run smoke test for ReplayBuffer
        print("Running ReplayBuffer smoke test...")
        
        # Detect device
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"Using device: {device}")
        
        # Create buffer
        buffer = ReplayBuffer(capacity=1000, device=device)
        
        # Add some transitions
        for i in range(10):
            state = torch.randn(10, 9, 9)
            action = i * 10
            reward = float(i)
            next_state = torch.randn(10, 9, 9)
            done = i == 9
            buffer.push(state, action, reward, next_state, done)
        
        print(f"Buffer size after 10 pushes: {len(buffer)}")
        assert len(buffer) == 10, "Buffer should contain 10 transitions"
        
        # Sample a batch
        batch_size = 4
        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        
        print(f"Sampled batch shapes:")
        print(f"  states: {states.shape}")
        print(f"  actions: {actions.shape}")
        print(f"  rewards: {rewards.shape}")
        print(f"  next_states: {next_states.shape}")
        print(f"  dones: {dones.shape}")
        
        assert states.shape == (batch_size, 10, 9, 9), f"Expected states shape (4, 10, 9, 9), got {states.shape}"
        assert actions.shape == (batch_size,), f"Expected actions shape (4,), got {actions.shape}"
        assert rewards.shape == (batch_size,), f"Expected rewards shape (4,), got {rewards.shape}"
        assert next_states.shape == (batch_size, 10, 9, 9), f"Expected next_states shape (4, 10, 9, 9), got {next_states.shape}"
        assert dones.shape == (batch_size,), f"Expected dones shape (4,), got {dones.shape}"
        
        # Test capacity limit
        buffer_small = ReplayBuffer(capacity=5, device=device)
        for i in range(10):
            state = torch.randn(10, 9, 9)
            buffer_small.push(state, i, float(i), state, False)
        
        print(f"Small buffer size after 10 pushes (capacity=5): {len(buffer_small)}")
        assert len(buffer_small) == 5, "Buffer should be capped at capacity"
        
        print("\n✓ All smoke tests passed!")
        print("\nTo run training:  uv run python train.py train -n 1000")
        print("To resume:        uv run python train.py resume -n 1000")
        print("Load & save diff: uv run python train.py resume -n 1000 --load ckpt/v1.pt --save ckpt/v2.pt")
