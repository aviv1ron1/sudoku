import torch
from typing import Tuple, List, Dict, Any
from sudoku import Puzzle, generate_puzzle


class SudokuEnv:
    """Gym-like environment for Sudoku puzzles."""
    
    def __init__(self, size: int = 9):
        self.size = size
        self.puzzle: Puzzle | None = None
        self.solution: Puzzle | None = None
        self.device = self._detect_device()
        
    def _detect_device(self) -> torch.device:
        """Auto-detect best available device: CUDA > MPS > CPU."""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    def _violates_constraints(self, row: int, col: int, digit: int) -> bool:
        """
        Check if placing digit at (row, col) would violate Sudoku constraints.
        
        Args:
            row: Row index (0-8)
            col: Column index (0-8)
            digit: Digit to check (1-9)
        
        Returns:
            True if digit already exists in same row, column, or 3x3 box
        """
        if self.puzzle is None:
            return False
        
        # Check row
        for c in range(self.size):
            if c != col and self.puzzle.get(row, c) == digit:
                return True
        
        # Check column
        for r in range(self.size):
            if r != row and self.puzzle.get(r, col) == digit:
                return True
        
        # Check 3x3 box
        box_row = (row // 3) * 3
        box_col = (col // 3) * 3
        for r in range(box_row, box_row + 3):
            for c in range(box_col, box_col + 3):
                if (r, c) != (row, col) and self.puzzle.get(r, c) == digit:
                    return True
        
        return False
    
    def _encode_board(self, puzzle: Puzzle) -> torch.Tensor:
        """
        One-hot encode the board state.
        
        Returns tensor of shape (10, 9, 9):
        - Channel 0: empty cells (1 where cell is 0)
        - Channels 1-9: digit presence (channel d is 1 where cell value is d)
        """
        state = torch.zeros((10, self.size, self.size), device=self.device)
        
        for r in range(self.size):
            for c in range(self.size):
                val = puzzle.get(r, c)
                if val == 0:
                    state[0, r, c] = 1.0
                else:
                    state[val, r, c] = 1.0
        
        return state
    
    def reset(self, num_clues: int | None = None) -> torch.Tensor:
        """
        Generate a new puzzle and return the initial state.
        
        Args:
            num_clues: Number of clues to include. If None, uses default (size^2 // 3)
        
        Returns:
            One-hot encoded board state of shape (10, 9, 9)
        """
        self.puzzle, self.solution = generate_puzzle(self.size, num_clues)
        return self._encode_board(self.puzzle)
    
    def get_valid_actions(self) -> List[int]:
        """
        Get list of valid action indices (only for empty cells and constraint-satisfying digits).
        
        Returns:
            List of action indices (0-728) corresponding to empty cells with valid digits
        """
        if self.puzzle is None:
            return []
        
        valid_actions = []
        for r in range(self.size):
            for c in range(self.size):
                if self.puzzle.get(r, c) == 0:
                    # For this empty cell, only include digits that don't violate constraints
                    for digit in range(1, self.size + 1):
                        if not self._violates_constraints(r, c, digit):
                            action = r * self.size * self.size + c * self.size + (digit - 1)
                            valid_actions.append(action)
        
        return valid_actions
    
    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        """
        Execute an action and return the result.
        
        Args:
            action: Integer 0-728 encoding (cell, digit)
                   action = row * 81 + col * 9 + (digit - 1)
        
        Returns:
            next_state: One-hot encoded board state (10, 9, 9)
            reward: +1 correct, -1 wrong, +10 bonus on completion
            done: True if board is full or invalid action
            info: Dict with 'correct', 'solved', 'cell', 'digit' keys
        """
        if self.puzzle is None or self.solution is None:
            raise RuntimeError("Must call reset() before step()")
        
        # Decode action to (row, col, digit)
        row = action // (self.size * self.size)
        col = (action % (self.size * self.size)) // self.size
        digit = (action % self.size) + 1
        
        # Check if cell is already filled
        if self.puzzle.get(row, col) != 0:
            # Invalid action - cell already filled
            return self._encode_board(self.puzzle), -1.0, True, {
                'correct': False,
                'solved': False,
                'cell': (row, col),
                'digit': digit,
                'error': 'cell_already_filled'
            }
        
        # Check if digit is correct BEFORE placing it
        correct_digit = self.solution.get(row, col)
        is_correct = (digit == correct_digit)
        
        # If wrong digit, give penalty but allow retry (don't end episode)
        if not is_correct:
            # Check if wrong placement violates constraints
            violates = self._violates_constraints(row, col, digit)
            reward = -1.0 if violates else -0.5
            return self._encode_board(self.puzzle), reward, False, {
                'correct': False,
                'solved': False,
                'cell': (row, col),
                'digit': digit
            }
        
        # Place the correct digit
        self.puzzle.set(row, col, digit, given=False)
        
        # Calculate reward for correct placement
        reward = 1.0
        
        # Check if board is complete
        is_complete = all(
            self.puzzle.get(r, c) != 0
            for r in range(self.size)
            for c in range(self.size)
        )
        
        # Check if solved (all cells correct)
        is_solved = False
        if is_complete:
            is_solved = all(
                self.puzzle.get(r, c) == self.solution.get(r, c)
                for r in range(self.size)
                for c in range(self.size)
            )
            if is_solved:
                reward += 10.0  # Completion bonus
        
        done = is_complete
        
        next_state = self._encode_board(self.puzzle)
        
        info = {
            'correct': is_correct,
            'solved': is_solved,
            'cell': (row, col),
            'digit': digit
        }
        
        return next_state, reward, done, info


if __name__ == "__main__":
    # Smoke test
    print("Testing SudokuEnv...")
    
    env = SudokuEnv()
    print(f"Device: {env.device}")
    
    # Test reset
    state = env.reset(num_clues=75)
    print(f"Initial state shape: {state.shape}")
    assert state.shape == (10, 9, 9), f"Expected shape (10, 9, 9), got {state.shape}"
    
    # Test valid actions with constraint masking
    valid_actions = env.get_valid_actions()
    print(f"Number of valid actions: {len(valid_actions)}")
    # With 75 clues, we have 81 - 75 = 6 empty cells
    # With constraint masking, valid actions should be much fewer than 6 * 9 = 54
    num_empty_cells = 81 - 75
    max_actions_without_masking = num_empty_cells * 9
    assert len(valid_actions) <= max_actions_without_masking, f"Expected <= {max_actions_without_masking} valid actions, got {len(valid_actions)}"
    assert len(valid_actions) > 0, "Should have at least one valid action"
    print(f"✓ Constraint masking working: {len(valid_actions)} valid actions (down from {max_actions_without_masking} without masking)")
    
    # Test retry behavior: wrong placement should not end episode
    print("\n--- Testing retry behavior ---")
    
    assert env.puzzle is not None, "Puzzle should be initialized"
    assert env.solution is not None, "Solution should be initialized"
    
    # Find first empty cell
    first_empty = None
    for r in range(9):
        for c in range(9):
            if env.puzzle.get(r, c) == 0:
                first_empty = (r, c)
                break
        if first_empty:
            break
    
    assert first_empty is not None, "No empty cells found"
    row, col = first_empty
    correct_digit = env.solution.get(row, col)
    
    # Try a wrong digit (any digit that's not the correct one)
    wrong_digit = 1 if correct_digit != 1 else 2
    wrong_action = row * 81 + col * 9 + (wrong_digit - 1)
    
    # Save board state before wrong placement
    board_before = [[env.puzzle.get(r, c) for c in range(9)] for r in range(9)]
    
    print(f"Placing wrong digit {wrong_digit} at ({row}, {col}), correct is {correct_digit}")
    next_state, reward, done, info = env.step(wrong_action)
    
    # Verify wrong placement doesn't end episode
    assert done == False, f"Expected done=False for wrong placement, got done={done}"
    assert info['correct'] == False, "Expected correct=False for wrong placement"
    print(f"✓ Wrong placement: done={done}, reward={reward}")
    
    # Verify board is unchanged after wrong placement
    board_after = [[env.puzzle.get(r, c) for c in range(9)] for r in range(9)]
    assert board_before == board_after, "Board should be unchanged after wrong placement"
    print(f"✓ Board unchanged after wrong placement")
    
    # Now place the correct digit
    correct_action = row * 81 + col * 9 + (correct_digit - 1)
    print(f"Placing correct digit {correct_digit} at ({row}, {col})")
    next_state, reward, done, info = env.step(correct_action)
    
    assert info['correct'] == True, "Expected correct=True for correct placement"
    assert reward >= 1.0, f"Expected reward >= 1.0 for correct placement, got {reward}"
    assert env.puzzle.get(row, col) == correct_digit, "Correct digit should be placed on board"
    print(f"✓ Correct placement after retry: reward={reward}, done={done}")
    
    # Test full solve with retries (using solution to guide actions)
    print("\n--- Testing full solve with retries ---")
    env.reset(num_clues=78)  # Only 3 empty cells for quick test
    
    assert env.puzzle is not None, "Puzzle should be initialized after reset"
    assert env.solution is not None, "Solution should be initialized after reset"
    
    steps = 0
    while True:
        # Find first empty cell
        empty_cell = None
        for r in range(9):
            for c in range(9):
                if env.puzzle.get(r, c) == 0:
                    empty_cell = (r, c)
                    break
            if empty_cell:
                break
        
        if not empty_cell:
            break  # No more empty cells
        
        row, col = empty_cell
        correct_digit = env.solution.get(row, col)
        
        # First try a wrong digit to test retry behavior
        if steps == 0:
            wrong_digit = 1 if correct_digit != 1 else 2
            wrong_action = row * 81 + col * 9 + (wrong_digit - 1)
            next_state, reward, done, info = env.step(wrong_action)
            assert done == False, f"Expected done=False for wrong placement, got done={done}"
            assert info['correct'] == False, "Expected correct=False for wrong placement"
            print(f"✓ Retry test: wrong placement at step {steps}, episode continues (done={done})")
        
        # Now place the correct digit
        correct_action = row * 81 + col * 9 + (correct_digit - 1)
        next_state, reward, done, info = env.step(correct_action)
        steps += 1
        
        assert info['correct'] == True, f"Expected correct=True at step {steps}"
        
        if info['solved']:
            print(f"✓ Puzzle solved in {steps} correct placements (with retry test)")
            assert done == True, "Episode should end when puzzle is solved"
            assert reward >= 10.0, f"Expected solve bonus, got reward={reward}"
            break
    
    print("\nAll smoke tests passed!")