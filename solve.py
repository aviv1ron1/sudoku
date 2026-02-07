"""
Constraint-based Sudoku solver with model-guided search.

This solver doesn't require knowing the solution - it uses:
1. Logical deduction (naked singles, hidden singles)
2. DQN model predictions for move ordering
3. Backtracking when contradictions are detected
"""

import numpy as np
import torch
from typing import Optional, Tuple, List
from model import SudokuDQN
from env import one_hot_encode


def get_candidates(board: np.ndarray, row: int, col: int) -> set[int]:
    """Get valid digit candidates for a cell based on Sudoku constraints."""
    if board[row, col] != 0:
        return set()
    
    # Start with all digits
    candidates = set(range(1, 10))
    
    # Remove digits in same row
    candidates -= set(board[row, :])
    
    # Remove digits in same column
    candidates -= set(board[:, col])
    
    # Remove digits in same 3x3 box
    box_row, box_col = 3 * (row // 3), 3 * (col // 3)
    box = board[box_row:box_row+3, box_col:box_col+3]
    candidates -= set(box.flatten())
    
    # Remove 0 (empty cell marker)
    candidates.discard(0)
    
    return candidates


def has_contradiction(board: np.ndarray) -> bool:
    """Check if board has any empty cell with no valid candidates."""
    for row in range(9):
        for col in range(9):
            if board[row, col] == 0:
                if len(get_candidates(board, row, col)) == 0:
                    return True
    return False


def is_complete(board: np.ndarray) -> bool:
    """Check if board is completely filled."""
    return not np.any(board == 0)


def is_valid_move(board: np.ndarray, row: int, col: int, digit: int) -> bool:
    """Check if placing digit at (row, col) violates Sudoku constraints."""
    if board[row, col] != 0:
        return False
    
    return digit in get_candidates(board, row, col)


def find_naked_single(board: np.ndarray) -> Optional[Tuple[int, int, int]]:
    """
    Find a cell with only one valid candidate (naked single).
    Returns (row, col, digit) or None.
    """
    for row in range(9):
        for col in range(9):
            if board[row, col] == 0:
                candidates = get_candidates(board, row, col)
                if len(candidates) == 1:
                    return (row, col, candidates.pop())
    return None


def find_hidden_single(board: np.ndarray) -> Optional[Tuple[int, int, int]]:
    """
    Find a digit that can only go in one cell within a row/col/box (hidden single).
    Returns (row, col, digit) or None.
    """
    # Check rows
    for row in range(9):
        for digit in range(1, 10):
            if digit in board[row, :]:
                continue
            possible_cols = [col for col in range(9) 
                           if board[row, col] == 0 and digit in get_candidates(board, row, col)]
            if len(possible_cols) == 1:
                return (row, possible_cols[0], digit)
    
    # Check columns
    for col in range(9):
        for digit in range(1, 10):
            if digit in board[:, col]:
                continue
            possible_rows = [row for row in range(9)
                           if board[row, col] == 0 and digit in get_candidates(board, row, col)]
            if len(possible_rows) == 1:
                return (possible_rows[0], col, digit)
    
    # Check 3x3 boxes
    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            box = board[box_row:box_row+3, box_col:box_col+3]
            for digit in range(1, 10):
                if digit in box:
                    continue
                possible_cells = []
                for r in range(3):
                    for c in range(3):
                        row, col = box_row + r, box_col + c
                        if board[row, col] == 0 and digit in get_candidates(board, row, col):
                            possible_cells.append((row, col))
                if len(possible_cells) == 1:
                    row, col = possible_cells[0]
                    return (row, col, digit)
    
    return None


def apply_logical_deduction(board: np.ndarray) -> bool:
    """
    Apply one logical deduction move (naked or hidden single).
    Returns True if a move was made, False otherwise.
    """
    # Try naked single first (faster)
    move = find_naked_single(board)
    if move:
        row, col, digit = move
        board[row, col] = digit
        return True
    
    # Try hidden single
    move = find_hidden_single(board)
    if move:
        row, col, digit = move
        board[row, col] = digit
        return True
    
    return False


def get_model_predictions_with_mask(board: np.ndarray, model: SudokuDQN, device: torch.device, 
                                   tried_moves: set) -> List[Tuple[int, int, int, float]]:
    """
    Get model predictions for the current board state, excluding tried moves.
    Returns list of (row, col, digit, q_value) sorted by Q-value descending.
    """
    # Encode board for model
    state = one_hot_encode(board)
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    
    # Get Q-values
    with torch.no_grad():
        q_values = model(state_tensor).squeeze(0).cpu().numpy()
    
    # Create action mask (only empty cells and not tried moves)
    mask = np.ones(729, dtype=bool)
    for i in range(81):
        row, col = i // 9, i % 9
        if board[row, col] != 0:
            # Mask out all actions for filled cells
            mask[i*9:(i+1)*9] = False
    
    # Mask out tried moves
    for row, col, digit in tried_moves:
        action = row * 81 + col * 9 + (digit - 1)
        mask[action] = False
    
    # Get all valid actions sorted by Q-value
    masked_q = np.where(mask, q_values, -np.inf)
    sorted_actions = np.argsort(masked_q)[::-1]
    
    predictions = []
    for action in sorted_actions:
        if masked_q[action] == -np.inf:
            break
        
        cell = action // 9
        digit = (action % 9) + 1
        row, col = cell // 9, cell % 9
        q_value = q_values[action]
        
        # Only include if it's a valid move
        if is_valid_move(board, row, col, digit):
            predictions.append((row, col, digit, q_value))
    
    return predictions


def solve_recursive(board: np.ndarray, model: SudokuDQN, device: torch.device, 
                   depth: int, max_depth: int, max_attempts: int,
                   stats: dict) -> Tuple[Optional[np.ndarray], bool]:
    """
    Recursively solve using iterative masking:
    1. Try best guess
    2. If fails, mask it out and try next best
    3. Only backtrack when no more guesses available
    """
    # Safety checks
    if depth > max_depth:
        return None, False
    
    if stats['model_queries'] >= max_attempts:
        return None, False
    
    # Step 1: Apply logical deduction
    while apply_logical_deduction(board):
        stats['logical_moves'] += 1
    
    # Step 2: Check if solved
    if is_complete(board):
        return board.copy(), True
    
    # Step 3: Check for contradictions
    if has_contradiction(board):
        stats['backtracks'] += 1
        return None, False
    
    # Step 4: Try guesses iteratively with masking
    tried_moves = set()
    
    while stats['model_queries'] < max_attempts:
        # Get best prediction (excluding tried moves)
        stats['model_queries'] += 1
        predictions = get_model_predictions_with_mask(board, model, device, tried_moves)
        
        if not predictions:
            # No more valid moves at this level - backtrack to parent
            stats['backtracks'] += 1
            return None, False
        
        # Take the best prediction
        row, col, digit, q_value = predictions[0]
        move = (row, col, digit)
        
        # Mark this move as tried at this level
        tried_moves.add(move)
        
        # Create checkpoint
        checkpoint = board.copy()
        
        # Make the move
        board[row, col] = digit
        
        # Recursive solve (fresh tried_moves for next level)
        result, success = solve_recursive(
            board, model, device, depth + 1, max_depth, max_attempts, stats
        )
        
        if success:
            return result, True
        
        # This guess failed - restore checkpoint and try next
        board[:] = checkpoint
        stats['backtracks'] += 1
        # Loop continues to try next best guess
    
    # Exceeded max attempts
    return None, False


def solve_puzzle(board: np.ndarray, model: SudokuDQN, device: torch.device, 
                max_depth: int = 100, max_attempts: int = 1000) -> Tuple[Optional[np.ndarray], bool, dict]:
    """
    Solve a Sudoku puzzle without knowing the solution.
    
    Args:
        board: 9x9 numpy array with 0 for empty cells
        model: Trained SudokuDQN model
        device: torch device (cpu/cuda/mps)
        max_depth: Maximum recursion depth
        max_attempts: Maximum number of model queries
    
    Returns:
        (solved_board, success, stats)
    """
    # Work on a copy
    board_copy = board.copy()
    
    # Initialize stats
    stats = {
        'logical_moves': 0,
        'model_queries': 0,
        'backtracks': 0,
        'max_depth': 0
    }
    
    # Solve
    result, success = solve_recursive(board_copy, model, device, 0, max_depth, max_attempts, stats)
    
    return result, success, stats


def print_board(board: np.ndarray) -> None:
    """Pretty print a Sudoku board."""
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("-" * 21)
        for j in range(9):
            if j % 3 == 0 and j != 0:
                print("|", end=" ")
            print(board[i, j] if board[i, j] != 0 else ".", end=" ")
        print()


if __name__ == "__main__":
    import sys
    import argparse
    from sudoku import generate_puzzle
    
    parser = argparse.ArgumentParser(
        description="Solve Sudoku puzzles using a trained DQN model with constraint-based search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python solve.py                                      # Use default settings
  python solve.py --num-clues 25 --max-attempts 2000  # Hard puzzle, allow more attempts
  python solve.py --checkpoint checkpoints/best.pt    # Use specific checkpoint
  python solve.py --help                              # Show this help message
        """
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='checkpoints/latest.pt',
        help='Path to model checkpoint (default: checkpoints/latest.pt)'
    )
    parser.add_argument(
        '--num-clues',
        type=int,
        default=30,
        help='Number of clues in the puzzle (default: 30, range: 17-81)'
    )
    parser.add_argument(
        '--max-attempts',
        type=int,
        default=1000,
        help='Maximum number of model queries before giving up (default: 1000)'
    )
    parser.add_argument(
        '--max-depth',
        type=int,
        default=100,
        help='Maximum recursion depth (default: 100)'
    )
    
    args = parser.parse_args()
    
    # Validate
    if args.num_clues < 17 or args.num_clues > 81:
        print(f"Error: num-clues must be between 17 and 81, got {args.num_clues}")
        sys.exit(1)
    
    if args.max_attempts < 1:
        print(f"Error: max-attempts must be at least 1, got {args.max_attempts}")
        sys.exit(1)
    
    # Setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = SudokuDQN().to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['policy_net'])
    model.eval()
    
    print(f"Loaded model from {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Settings: {args.num_clues} clues, max {args.max_attempts} attempts, max depth {args.max_depth}")
    print()
    
    # Generate puzzle
    puzzle_obj, solution_obj = generate_puzzle(size=9, num_clues=args.num_clues)
    puzzle = np.array([[puzzle_obj.get(r, c) for c in range(9)] for r in range(9)])
    
    print("Puzzle:")
    print_board(puzzle)
    print()
    
    # Solve
    print("Solving...")
    solved, success, stats = solve_puzzle(puzzle, model, device, max_depth=args.max_depth, max_attempts=args.max_attempts)
    
    print()
    if success:
        print("✓ Solved!")
        print_board(solved)
        print()
        print(f"Stats:")
        print(f"  Logical moves: {stats['logical_moves']}")
        print(f"  Model queries: {stats['model_queries']}")
        print(f"  Backtracks: {stats['backtracks']}")
    else:
        print("✗ Failed to solve")
        print(f"Stats:")
        print(f"  Logical moves: {stats['logical_moves']}")
        print(f"  Model queries: {stats['model_queries']}")
        print(f"  Backtracks: {stats['backtracks']}")