#!/usr/bin/env python3
"""
HTTP server that wraps solve.py for use by the Chrome extension.

Usage:
    python solve_server.py [--port PORT] [--checkpoint PATH]

Example:
    python solve_server.py --checkpoint checkpoints/take4_1000.pt
"""

import argparse
import json
import hashlib
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

import numpy as np
import torch

from model import SudokuDQN
from solve import solve_puzzle


class SolveHandler(BaseHTTPRequestHandler):
    """HTTP request handler for /solve endpoint."""
    
    # Class variables set by main()
    model: Optional[SudokuDQN] = None
    device: Optional[torch.device] = None
    max_attempts: int = 1000
    
    def log_message(self, format, *args):
        """Override to customize logging format."""
        sys.stdout.write(f"[{self.log_date_time_string()}] {format % args}\n")
    
    def _set_cors_headers(self):
        """Set CORS headers to allow Chrome extension access."""
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
    
    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()
    
    def do_POST(self):
        """Handle POST requests to /solve."""
        if self.path != '/solve':
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error": "Not found"}')
            return
        
        try:
            # Read request body
            content_length = int(self.headers['Content-Length'])
            body = self.rfile.read(content_length)
            data = json.loads(body)
            
            # Validate request
            if 'board' not in data:
                self.send_response(400)
                self._set_cors_headers()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error": "Missing board field"}')
                return
            
            board_list = data['board']
            print(f"Received board: {json.dumps(board_list)[:200]}")

            # Validate board structure
            if not isinstance(board_list, list) or len(board_list) != 9:
                self.send_response(400)
                self._set_cors_headers()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error": "Board must be 9x9 array"}')
                return
            
            for row in board_list:
                if not isinstance(row, list) or len(row) != 9:
                    self.send_response(400)
                    self._set_cors_headers()
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{"error": "Board must be 9x9 array"}')
                    return
            
            # Convert to numpy array
            board = np.array(board_list, dtype=np.int32)
            
            # Compute puzzle hash for logging
            puzzle_hash = hashlib.md5(board.tobytes()).hexdigest()[:8]
            
            print(f"Solving puzzle {puzzle_hash}...")
            
            # Solve the puzzle
            solution, success, stats = solve_puzzle(
                board, 
                self.model, 
                self.device,
                max_depth=100,
                max_attempts=self.max_attempts
            )
            
            # Prepare response
            if success:
                response = {
                    'success': True,
                    'solution': solution.tolist(),
                    'stats': {
                        'logical_moves': stats['logical_moves'],
                        'model_queries': stats['model_queries'],
                        'backtracks': stats['backtracks']
                    }
                }
                print(f"Puzzle {puzzle_hash} solved! "
                      f"(logical: {stats['logical_moves']}, "
                      f"queries: {stats['model_queries']}, "
                      f"backtracks: {stats['backtracks']})")
            else:
                response = {
                    'success': False,
                    'solution': None,
                    'stats': {
                        'logical_moves': stats['logical_moves'],
                        'model_queries': stats['model_queries'],
                        'backtracks': stats['backtracks']
                    }
                }
                print(f"Puzzle {puzzle_hash} failed to solve "
                      f"(logical: {stats['logical_moves']}, "
                      f"queries: {stats['model_queries']}, "
                      f"backtracks: {stats['backtracks']})")
            
            # Send response
            self.send_response(200)
            self._set_cors_headers()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
            
        except json.JSONDecodeError:
            self.send_response(400)
            self._set_cors_headers()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"error": "Invalid JSON"}')
        except Exception as e:
            print(f"Error processing request: {e}")
            self.send_response(500)
            self._set_cors_headers()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            error_msg = json.dumps({'error': str(e)})
            self.wfile.write(error_msg.encode('utf-8'))


def main():
    """Start the HTTP server."""
    parser = argparse.ArgumentParser(
        description='HTTP server that wraps solve.py for Chrome extension',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python solve_server.py                                    # Default: port 5555, latest.pt
  python solve_server.py --port 8080                        # Custom port
  python solve_server.py --checkpoint checkpoints/best.pt   # Custom checkpoint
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
    parser.add_argument(
        '--max-attempts',
        type=int,
        default=1000,
        help='Maximum model queries per puzzle (default: 1000)'
    )

    args = parser.parse_args()
    
    # Setup device
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = SudokuDQN().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['policy_net'])
    model.eval()
    
    # Set class variables for handler
    SolveHandler.model = model
    SolveHandler.device = device
    SolveHandler.max_attempts = args.max_attempts
    
    # Start server
    server = HTTPServer(('localhost', args.port), SolveHandler)
    print(f"Server started on http://localhost:{args.port}")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Ready to solve puzzles via POST /solve")
    print()
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.shutdown()


if __name__ == '__main__':
    main()
