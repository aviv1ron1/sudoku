"""
Generate and save a benchmark puzzle set for model evaluation.

Creates a set of difficulty-filtered Sudoku puzzles that require more than
just logical deduction to solve. Puzzles are saved to disk for reuse across
multiple model evaluations.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from sudoku import generate_puzzle
from solve import apply_logical_deduction, is_complete


def is_logically_solvable(puzzle_board: np.ndarray) -> bool:
    """
    Check if a puzzle can be fully solved using only logical deduction.
    
    Args:
        puzzle_board: 9x9 numpy array with 0 for empty cells
    
    Returns:
        True if the puzzle can be completely solved with logical deduction alone
    """
    board = puzzle_board.copy()
    
    # Apply logical deduction until no more moves can be made
    while apply_logical_deduction(board):
        pass
    
    # Check if the board is complete
    return is_complete(board)


def generate_filtered_puzzles(num_puzzles: int, num_clues: int, seed: int) -> tuple[list[dict], int, int]:
    """
    Generate puzzles that require more than just logical deduction.
    
    Args:
        num_puzzles: Number of puzzles to generate
        num_clues: Number of clues per puzzle
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (puzzles list, generated_count, filtered_count)
    """
    random.seed(seed)
    
    puzzles: list[dict] = []
    generated_count = 0
    filtered_count = 0
    
    while len(puzzles) < num_puzzles:
        # Generate a puzzle
        puzzle_obj, solution_obj = generate_puzzle(size=9, num_clues=num_clues)
        generated_count += 1
        
        # Convert to numpy array for filtering
        puzzle_board = np.array([[puzzle_obj.get(r, c) for c in range(9)] for r in range(9)])
        
        # Filter out puzzles that are fully solvable by logical deduction
        if is_logically_solvable(puzzle_board):
            filtered_count += 1
            continue
        
        # Convert to nested lists for JSON serialization
        board = [[puzzle_obj.get(r, c) for c in range(9)] for r in range(9)]
        solution = [[solution_obj.get(r, c) for c in range(9)] for r in range(9)]
        
        puzzles.append({
            "board": board,
            "solution": solution
        })
        
        # Progress indicator
        if len(puzzles) % 10 == 0:
            print(f"Generated {len(puzzles)}/{num_puzzles} puzzles (filtered {filtered_count})...")
    
    return puzzles, generated_count, filtered_count


def main():
    parser = argparse.ArgumentParser(
        description="Generate and save a benchmark puzzle set",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark_create.py --output benchmarks/hard30.json --num-puzzles 50 --num-clues 30
  python benchmark_create.py --output benchmarks/medium40.json --num-puzzles 100 --num-clues 40 --seed 123
        """
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to save the benchmark file (e.g., benchmarks/hard30.json)'
    )
    parser.add_argument(
        '--num-puzzles',
        type=int,
        required=True,
        help='Number of puzzles to generate'
    )
    parser.add_argument(
        '--num-clues',
        type=int,
        required=True,
        help='Number of clues per puzzle (17-81)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.num_puzzles < 1:
        print(f"Error: num-puzzles must be at least 1, got {args.num_puzzles}")
        sys.exit(1)
    
    if args.num_clues < 17 or args.num_clues > 81:
        print(f"Error: num-clues must be between 17 and 81, got {args.num_clues}")
        sys.exit(1)
    
    # Create parent directories if they don't exist
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {args.num_puzzles} puzzles with {args.num_clues} clues (seed: {args.seed})...")
    print(f"Filtering out puzzles solvable by logical deduction alone...")
    print()
    
    # Generate puzzles
    puzzles, generated_count, filtered_count = generate_filtered_puzzles(
        args.num_puzzles,
        args.num_clues,
        args.seed
    )
    
    # Create benchmark structure
    benchmark = {
        "config": {
            "num_puzzles": args.num_puzzles,
            "num_clues": args.num_clues,
            "seed": args.seed
        },
        "puzzles": puzzles
    }
    
    # Save to file
    with open(output_path, 'w') as f:
        json.dump(benchmark, f, indent=2)
    
    print()
    print(f"✓ Benchmark created successfully!")
    print(f"  Total puzzles generated: {generated_count}")
    print(f"  Puzzles filtered out: {filtered_count}")
    print(f"  Puzzles saved: {len(puzzles)}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
