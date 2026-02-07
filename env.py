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
        Get list of valid action indices (only for empty cells).
        
        Returns:
            List of action indices (0-728) corresponding to empty cells
        """
        if self.puzzle is None:
            return []
        
        valid_actions = []
        for r in range(self.size):
            for c in range(self.size):
                if self.puzzle.get(r, c) == 0:
                    # For this empty cell, all 9 digits are potentially valid actions
                    for digit in range(1, self.size + 1):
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
        
        # If wrong digit, end episode immediately without placing it
        if not is_correct:
            # Check if wrong placement violates constraints
            violates = self._violates_constraints(row, col, digit)
            reward = -1.0 if violates else -0.5
            return self._encode_board(self.puzzle), reward, True, {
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
    
    # Test valid actions
    valid_actions = env.get_valid_actions()
    print(f"Number of valid actions: {len(valid_actions)}")
    # With 75 clues, we have 81 - 75 = 6 empty cells, so 6 * 9 = 54 valid actions
    expected_actions = (81 - 75) * 9
    assert len(valid_actions) == expected_actions, f"Expected {expected_actions} valid actions, got {len(valid_actions)}"
    
    # Test step with a valid action
    if valid_actions:
        action = valid_actions[0]
        next_state, reward, done, info = env.step(action)
        print(f"Step result: reward={reward}, done={done}, correct={info['correct']}")
        assert next_state.shape == (10, 9, 9), f"Expected shape (10, 9, 9), got {next_state.shape}"
        assert isinstance(reward, float), f"Expected float reward, got {type(reward)}"
        assert isinstance(done, bool), f"Expected bool done, got {type(done)}"
    
    print("\nAll smoke tests passed!")