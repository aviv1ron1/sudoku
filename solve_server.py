#!/usr/bin/env python3
"""
Local HTTP server that wraps solve.py for solving Sudoku puzzles.

Usage:
    python solve_server.py [--port PORT] [--checkpoint PATH]

Example:
    python solve_server.py --checkpoint checkpoints/take4_1000.pt --port 5555
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
import hashlib

import numpy as np
import torch

from model import SudokuDQN
from solve import solve_puzzle


class SolveHandler(BaseHTTPRequestHandler):
    """HTTP request handler for solving Sudoku puzzles."""
    
    # Class variables set by main()
    model: Optional[SudokuDQN] = None
    device: Optional[torch.device] = None
    
    def log_message(self, format: str, *args) -> None:
        """Override to customize logging format."""
        # Suppress default logging - we'll do our own
        pass
    
    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
    
    def do_POST(self) -> None:
        """Handle POST requests to /solve endpoint."""
        if self.path != '/solve':
            self.send_error(404, "Not Found")
            return
        
        try:
            # Read request body
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            
            # Parse JSON
            data = json.loads(body.decode('utf-8'))
            
            if 'board' not in data:
                self.send_error(400, "Missing 'board' field in request")
                return
            
            board_list = data['board']
            
            # Validate board structure
            if not isinstance(board_list, list) or len(board_list) != 9:
                self.send_error(400, "Board must be a 9x9 array")
                return
            
            for row in board_list:
                if not isinstance(row, list) or len(row) != 9:
                    self.send_error(400, "Board must be a 9x9 array")
                    return
                for cell in row:
                    if not isinstance(cell, int) or cell < 0 or cell > 9:
                        self.send_error(400, "Board cells must be integers 0-9")
                        return
            
            # Convert to numpy array
            board = np.array(board_list, dtype=np.int32)
            
            # Compute puzzle hash for logging
            puzzle_hash = hashlib.md5(board.tobytes()).hexdigest()[:8]
            
            print(f"Solving puzzle {puzzle_hash}...", flush=True)
            
            # Solve the puzzle
            solution, success, stats = solve_puzzle(
                board, 
                self.model, 
                self.device,
                max_depth=100,
                max_attempts=1000
            )
            
            # Prepare response
            response = {
                'success': success,
                'solution': solution.tolist() if success else None,
                'stats': {
                    'logical_moves': stats['logical_moves'],
                    'model_queries': stats['model_queries'],
                    'backtracks': stats['backtracks']
                }
            }
            
            # Log result
            if success:
                print(f"✓ Puzzle {puzzle_hash} solved - "
                      f"logical: {stats['logical_moves']}, "
                      f"queries: {stats['model_queries']}, "
                      f"backtracks: {stats['backtracks']}", flush=True)
            else:
                print(f"✗ Puzzle {puzzle_hash} failed - "
                      f"logical: {stats['logical_moves']}, "
                      f"queries: {stats['model_queries']}, "
                      f"backtracks: {stats['backtracks']}", flush=True)
            
            # Send response
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
            
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
        except Exception as e:
            print(f"Error processing request: {e}", file=sys.stderr, flush=True)
            self.send_error(500, f"Internal server error: {str(e)}")


def main():
    parser = argparse.ArgumentParser(
        description="Local HTTP server for solving Sudoku puzzles",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python solve_server.py                                      # Use defaults
  python solve_server.py --port 8080                          # Custom port
  python solve_server.py --checkpoint checkpoints/best.pt    # Custom checkpoint
        """
    )
    parser.add_argument(
        '--port',
        type=int,
        default=5555,
        help='Port to listen on (default: 5555)'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='checkpoints/latest.pt',
        help='Path to model checkpoint (default: checkpoints/latest.pt)'
    )
    
    args = parser.parse_args()
    
    # Validate port
    if args.port < 1 or args.port > 65535:
        print(f"Error: port must be between 1 and 65535, got {args.port}", file=sys.stderr)
        sys.exit(1)
    
    # Setup device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...", flush=True)
    try:
        model = SudokuDQN().to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['policy_net'])
        model.eval()
        print(f"✓ Model loaded successfully", flush=True)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Set class variables for handler
    SolveHandler.model = model
    SolveHandler.device = device
    
    # Start server
    server_address = ('localhost', args.port)
    httpd = HTTPServer(server_address, SolveHandler)
    
    print(f"Server listening on http://localhost:{args.port}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Ready to solve puzzles!", flush=True)
    print()
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...", flush=True)
        httpd.shutdown()
        sys.exit(0)


if __name__ == "__main__":
    main()
