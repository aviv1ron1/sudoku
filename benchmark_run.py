"""
Run a model checkpoint against a saved benchmark and output CSV statistics.

Evaluates a single model against a previously generated benchmark puzzle set
and outputs aggregate performance metrics to a CSV file for comparison.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from model import SudokuDQN
from solve import solve_puzzle


def load_benchmark(benchmark_path: str) -> tuple[dict, list[np.ndarray]]:
    """
    Load benchmark JSON and reconstruct boards as numpy arrays.
    
    Args:
        benchmark_path: Path to benchmark JSON file
    
    Returns:
        Tuple of (config dict, list of puzzle boards as numpy arrays)
    """
    with open(benchmark_path, 'r') as f:
        benchmark = json.load(f)
    
    config = benchmark['config']
    boards = [np.array(puzzle['board']) for puzzle in benchmark['puzzles']]
    
    return config, boards


def run_benchmark(boards: list[np.ndarray], model: SudokuDQN, device: torch.device,
                 max_attempts: int, max_depth: int) -> dict:
    """
    Run model on all benchmark puzzles and collect statistics.
    
    Args:
        boards: List of puzzle boards as numpy arrays
        model: Trained SudokuDQN model
        device: torch device
        max_attempts: Maximum model queries per puzzle
        max_depth: Maximum recursion depth
    
    Returns:
        Dictionary with aggregate statistics
    """
    total_puzzles = len(boards)
    solved_count = 0
    total_model_queries = 0
    total_backtracks = 0
    total_logical_moves = 0
    
    for i, board in enumerate(boards, 1):
        print(f"Solving puzzle {i}/{total_puzzles}...")
        
        result, success, stats = solve_puzzle(
            board, model, device,
            max_depth=max_depth,
            max_attempts=max_attempts
        )
        
        if success:
            solved_count += 1
        
        total_model_queries += stats['model_queries']
        total_backtracks += stats['backtracks']
        total_logical_moves += stats['logical_moves']
    
    # Calculate aggregates
    solve_rate = solved_count / total_puzzles
    avg_model_queries = total_model_queries / total_puzzles
    avg_backtracks = total_backtracks / total_puzzles
    avg_logical_moves = total_logical_moves / total_puzzles
    
    return {
        'solved': solved_count,
        'solve_rate': solve_rate,
        'avg_model_queries': avg_model_queries,
        'avg_backtracks': avg_backtracks,
        'avg_logical_moves': avg_logical_moves
    }


def write_csv_results(output_path: Path, checkpoint_name: str, config: dict, stats: dict):
    """
    Write or append results to CSV file.
    
    Args:
        output_path: Path to output CSV file
        checkpoint_name: Name of the checkpoint file (basename only)
        config: Benchmark config dict
        stats: Statistics dict from run_benchmark
    """
    # Create parent directories if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if file exists to determine if we need to write header
    file_exists = output_path.exists()
    
    # Prepare row data
    row = {
        'checkpoint': checkpoint_name,
        'num_puzzles': config['num_puzzles'],
        'num_clues': config['num_clues'],
        'solved': stats['solved'],
        'solve_rate': round(stats['solve_rate'], 2),
        'avg_model_queries': round(stats['avg_model_queries'], 1),
        'avg_backtracks': round(stats['avg_backtracks'], 1),
        'avg_logical_moves': round(stats['avg_logical_moves'], 1)
    }
    
    # Write to CSV
    with open(output_path, 'a', newline='') as f:
        fieldnames = ['checkpoint', 'num_puzzles', 'num_clues', 'solved', 
                     'solve_rate', 'avg_model_queries', 'avg_backtracks', 'avg_logical_moves']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        # Write header only if file is new
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Run a model checkpoint against a saved benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark_run.py --benchmark benchmarks/hard30.json --checkpoint checkpoints/take5_1k.pt --output results/hard30_results.csv
  python benchmark_run.py --benchmark benchmarks/hard30.json --checkpoint checkpoints/take5_2k.pt --output results/hard30_results.csv --max-attempts 2000
        """
    )
    parser.add_argument(
        '--benchmark',
        type=str,
        required=True,
        help='Path to benchmark JSON file created by benchmark_create.py'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model .pt file'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output .csv file'
    )
    parser.add_argument(
        '--max-attempts',
        type=int,
        default=1000,
        help='Maximum number of model queries per puzzle (default: 1000)'
    )
    parser.add_argument(
        '--max-depth',
        type=int,
        default=100,
        help='Maximum recursion depth (default: 100)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not Path(args.benchmark).exists():
        print(f"Error: Benchmark file not found: {args.benchmark}")
        sys.exit(1)
    
    if not Path(args.checkpoint).exists():
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        sys.exit(1)
    
    if args.max_attempts < 1:
        print(f"Error: max-attempts must be at least 1, got {args.max_attempts}")
        sys.exit(1)
    
    if args.max_depth < 1:
        print(f"Error: max-depth must be at least 1, got {args.max_depth}")
        sys.exit(1)
    
    # Setup device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = SudokuDQN().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['policy_net'])
    model.eval()
    print(f"Model loaded successfully (device: {device})")
    print()
    
    # Load benchmark
    print(f"Loading benchmark from {args.benchmark}...")
    config, boards = load_benchmark(args.benchmark)
    print(f"Loaded {len(boards)} puzzles with {config['num_clues']} clues each")
    print()
    
    # Run benchmark
    print(f"Running benchmark (max_attempts={args.max_attempts}, max_depth={args.max_depth})...")
    print()
    stats = run_benchmark(boards, model, device, args.max_attempts, args.max_depth)
    
    # Print summary
    print()
    print("=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Checkpoint:         {os.path.basename(args.checkpoint)}")
    print(f"Puzzles:            {config['num_puzzles']}")
    print(f"Clues:              {config['num_clues']}")
    print(f"Solved:             {stats['solved']}/{config['num_puzzles']}")
    print(f"Solve rate:         {stats['solve_rate']:.2f}")
    print(f"Avg model queries:  {stats['avg_model_queries']:.1f}")
    print(f"Avg backtracks:     {stats['avg_backtracks']:.1f}")
    print(f"Avg logical moves:  {stats['avg_logical_moves']:.1f}")
    print("=" * 60)
    print()
    
    # Write to CSV
    output_path = Path(args.output)
    checkpoint_name = os.path.basename(args.checkpoint)
    write_csv_results(output_path, checkpoint_name, config, stats)
    
    print(f"✓ Results written to {output_path}")
    if output_path.exists():
        # Show if we appended or created new file
        with open(output_path, 'r') as f:
            line_count = sum(1 for _ in f)
        if line_count > 2:
            print(f"  (appended to existing file, now {line_count - 1} result rows)")
        else:
            print(f"  (created new file)")


if __name__ == "__main__":
    main()
