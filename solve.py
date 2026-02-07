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
from model import DQN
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


def get_model_predictions(board: np.ndarray, model: DQN, device: torch.device, top_k: int = 5) -> List[Tuple[int, int, int, float]]:
    """
    Get top-k model predictions for the current board state.
    Returns list of (row, col, digit, q_value) sorted by Q-value descending.
    """
    # Encode board for model
    state = one_hot_encode(board)
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    
    # Get Q-values
    with torch.no_grad():
        q_values = model(state_tensor).squeeze(0).cpu().numpy()
    
    # Create action mask (only empty cells)
    mask = np.ones(729, dtype=bool)
    for i in range(81):
        row, col = i // 9, i % 9
        if board[row, col] != 0:
            # Mask out all actions for filled cells
            mask[i*9:(i+1)*9] = False
    
    # Get top-k valid actions
    masked_q = np.where(mask, q_values, -np.inf)
    top_actions = np.argsort(masked_q)[-top_k:][::-1]
    
    predictions = []
    for action in top_actions:
        cell = action // 9
        digit = (action % 9) + 1
        row, col = cell // 9, cell % 9
        q_value = q_values[action]
        
        # Only include if it's a valid move
        if is_valid_move(board, row, col, digit):
            predictions.append((row, col, digit, q_value))
    
    return predictions


def solve_recursive(board: np.ndarray, model: DQN, device: torch.device, 
                   depth: int = 0, max_depth: int = 100) -> Tuple[Optional[np.ndarray], bool, dict]:
    """
    Recursively solve the Sudoku puzzle using model-guided search with backtracking.
    
    Returns:
        (solved_board, success, stats)
    """
    stats = {
        'logical_moves': 0,
        'model_queries': 0,
        'backtracks': 0,
        'max_depth': depth
    }
    
    # Safety check for infinite recursion
    if depth > max_depth:
        return None, False, stats
    
    # Step 1: Apply logical deduction until no more progress
    while apply_logical_deduction(board):
        stats['logical_moves'] += 1
    
    # Step 2: Check if solved
    if is_complete(board):
        return board.copy(), True, stats
    
    # Step 3: Check for contradictions
    if has_contradiction(board):
        stats['backtracks'] += 1
        return None, False, stats
    
    # Step 4: Query model for predictions
    stats['model_queries'] += 1
    predictions = get_model_predictions(board, model, device, top_k=5)
    
    if not predictions:
        # No valid moves available
        stats['backtracks'] += 1
        return None, False, stats
    
    # Step 5: Try each prediction with backtracking
    for row, col, digit, q_value in predictions:
        # Create checkpoint
        checkpoint = board.copy()
        
        # Make the move
        board[row, col] = digit
        
        # Recursive solve
        result, success, sub_stats = solve_recursive(board, model, device, depth + 1, max_depth)
        
        # Merge stats
        for key in ['logical_moves', 'model_queries', 'backtracks']:
            stats[key] += sub_stats[key]
        stats['max_depth'] = max(stats['max_depth'], sub_stats['max_depth'])
        
        if success:
            return result, True, stats
        
        # Backtrack: restore checkpoint
        board[:] = checkpoint
        stats['backtracks'] += 1
    
    # All predictions failed
    return None, False, stats


def solve_puzzle(board: np.ndarray, model: DQN, device: torch.device, 
                max_depth: int = 100) -> Tuple[Optional[np.ndarray], bool, dict]:
    """
    Solve a Sudoku puzzle without knowing the solution.
    
    Args:
        board: 9x9 numpy array with 0 for empty cells
        model: Trained DQN model
        device: torch device (cpu/cuda/mps)
        max_depth: Maximum recursion depth
    
    Returns:
        (solved_board, success, stats)
        - solved_board: 9x9 array with solution (or None if failed)
        - success: True if puzzle was solved
        - stats: Dictionary with solving statistics
    """
    # Work on a copy to avoid modifying input
    board_copy = board.copy()
    
    # Solve
    result, success, stats = solve_recursive(board_copy, model, device, depth=0, max_depth=max_depth)
    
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
    # Demo: solve a puzzle
    import sys
    from sudoku import generate_puzzle
    
    # Setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = DQN().to(device)
    
    # Load checkpoint
    checkpoint_path = "checkpoints/latest.pt"
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['policy_net'])
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"Device: {device}")
    print()
    
    # Generate a puzzle
    num_clues = 30  # Hard puzzle
    solution, puzzle = generate_puzzle(num_clues)
    
    print("Puzzle:")
    print_board(puzzle)
    print()
    
    # Solve
    print("Solving...")
    solved, success, stats = solve_puzzle(puzzle, model, device)
    
    print()
    if success:
        print("✓ Solved!")
        print_board(solved)
        print()
        print(f"Stats:")
        print(f"  Logical moves: {stats['logical_moves']}")
        print(f"  Model queries: {stats['model_queries']}")
        print(f"  Backtracks: {stats['backtracks']}")
        print(f"  Max depth: {stats['max_depth']}")
    else:
        print("✗ Failed to solve")
        print(f"Stats:")
        print(f"  Logical moves: {stats['logical_moves']}")
        print(f"  Model queries: {stats['model_queries']}")
        print(f"  Backtracks: {stats['backtracks']}")
        print(f"  Max depth: {stats['max_depth']}")
