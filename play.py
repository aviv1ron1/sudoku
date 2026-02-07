"""Run a trained DQN model on a single Sudoku puzzle and log to JSONL."""

import argparse
import json
from pathlib import Path

import torch

from env import SudokuEnv
from model import SudokuDQN


def play_puzzle(
    num_clues: int,
    model_path: str,
    output_path: str,
    max_steps: int = 200,
) -> None:
    """
    Run a trained model on a single puzzle and log to JSONL.
    
    Args:
        num_clues: Number of clues in the puzzle
        model_path: Path to checkpoint .pt file
        output_path: Path to output .jsonl file
        max_steps: Maximum number of steps (default 200)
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
    
    # Initialize model
    policy_net = SudokuDQN().to(device)
    
    # Load checkpoint
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    
    print(f"Loading checkpoint: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    policy_net.load_state_dict(checkpoint['policy_net'])
    policy_net.eval()  # Set to evaluation mode
    
    print(f"Checkpoint loaded (episode {checkpoint.get('episode', 'unknown')})")
    
    # Generate puzzle
    print(f"Generating puzzle with {num_clues} clues...")
    state = env.reset(num_clues=num_clues)
    
    # Ensure output directory exists
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Open log file
    with open(output_path, 'w') as log_file:
        print(f"Logging to: {output_path}")
        
        # Run episode
        episode_reward = 0.0
        episode_steps = 0
        solved = False
        correct_count = 0
        
        for step in range(max_steps):
            # Get valid actions (action masking)
            valid_actions = env.get_valid_actions()
            
            if not valid_actions:
                # No valid actions left
                print(f"No valid actions remaining at step {step}")
                break
            
            # Greedy action selection (epsilon = 0.0)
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
            
            if info.get('correct', False):
                correct_count += 1
            
            if info.get('solved', False):
                solved = True
            
            # Log step to JSONL file
            if env.puzzle is not None:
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
                    "episode": 0,  # Always 0 for play mode
                    "step": step,
                    "difficulty": num_clues,
                    "epsilon": 0.0,  # Pure exploitation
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
            
            # Move to next state
            state = next_state
            
            if done:
                break
        
        # Print summary
        accuracy = (correct_count / episode_steps * 100) if episode_steps > 0 else 0.0
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(f"Puzzle difficulty: {num_clues} clues")
        print(f"Solved: {'YES' if solved else 'NO'}")
        print(f"Steps taken: {episode_steps}")
        print(f"Total reward: {episode_reward:.1f}")
        print(f"Accuracy: {accuracy:.1f}% ({correct_count}/{episode_steps} correct)")
        print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a trained DQN model on a single Sudoku puzzle"
    )
    parser.add_argument(
        "--clues",
        type=int,
        required=True,
        help="Number of clues in the puzzle (e.g., 70)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to checkpoint .pt file (e.g., checkpoints/latest.pt)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output .jsonl file (e.g., logs/play_test.jsonl)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum number of steps (default: 200)"
    )
    
    args = parser.parse_args()
    
    play_puzzle(
        num_clues=args.clues,
        model_path=args.model,
        output_path=args.output,
        max_steps=args.max_steps,
    )
