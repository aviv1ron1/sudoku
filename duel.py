"""Human vs Model duel: solve the same Sudoku puzzle side by side."""

import argparse
import copy
import curses
import time
from pathlib import Path

import torch

from env import SudokuEnv
from model import SudokuDQN
from sudoku import Puzzle


def copy_puzzle(puzzle: Puzzle) -> Puzzle:
    """Deep copy a puzzle."""
    new = Puzzle(puzzle.size)
    for r in range(puzzle.size):
        for c in range(puzzle.size):
            cell = puzzle.cells[r][c]
            new.cells[r][c].value = cell.value
            new.cells[r][c].given = cell.given
    return new


def count_empty(puzzle: Puzzle) -> int:
    return sum(
        1
        for r in range(puzzle.size)
        for c in range(puzzle.size)
        if puzzle.cells[r][c].value == 0
    )


def is_solved(puzzle: Puzzle, solution: Puzzle) -> bool:
    for r in range(puzzle.size):
        for c in range(puzzle.size):
            if puzzle.cells[r][c].value != solution.cells[r][c].value:
                return False
    return True


def draw_board(win, puzzle, solution, cursor_r, cursor_c, title, show_cursor,
               last_r=-1, last_c=-1, last_correct=None):
    """Draw a 9x9 Sudoku board in the given curses window."""
    h, w = win.getmaxyx()
    win.erase()

    # Title
    win.addstr(0, 1, title[:w - 2], curses.A_BOLD)

    # Board geometry: each cell is 2 chars wide + separators
    # Row template: | x x x | x x x | x x x |
    top = "+---------+---------+---------+"
    sep = top

    y = 2
    if y < h:
        win.addstr(y, 1, top[:w - 2])
    y += 1

    for r in range(9):
        if r > 0 and r % 3 == 0:
            if y < h:
                win.addstr(y, 1, sep[:w - 2])
            y += 1
        if y >= h:
            break

        x = 1
        line_parts = []
        for c in range(9):
            if c % 3 == 0:
                line_parts.append("|")

            cell = puzzle.cells[r][c]
            val = cell.value
            ch = str(val) if val != 0 else "."

            line_parts.append(" ")
            line_parts.append((ch, r, c))
            line_parts.append(" ")
        line_parts.append("|")

        col = 1
        for part in line_parts:
            if isinstance(part, tuple):
                ch, cr, cc = part
                cell = puzzle.cells[cr][cc]
                attr = curses.A_NORMAL

                if show_cursor and cr == cursor_r and cc == cursor_c:
                    attr = curses.A_REVERSE
                elif cr == last_r and cc == last_c and last_correct is not None:
                    attr = (curses.color_pair(1) | curses.A_BOLD) if last_correct else (curses.color_pair(2) | curses.A_BOLD)
                elif cell.given:
                    attr = curses.A_DIM
                elif val != 0:
                    # Check correctness
                    if cell.value == solution.cells[cr][cc].value:
                        attr = curses.color_pair(1)  # green
                    else:
                        attr = curses.color_pair(2)  # red

                if col < w - 1:
                    win.addstr(y, col, ch, attr)
                col += 1
            else:
                s = part
                if col + len(s) <= w:
                    win.addstr(y, col, s)
                col += len(s)
        y += 1

    if y < h:
        win.addstr(y, 1, top[:w - 2])
    y += 2

    return y  # return next available row


def draw_stats(win, y, correct, wrong, remaining, solved):
    h, w = win.getmaxyx()
    if y < h:
        win.addstr(y, 1, f"Correct: {correct}  Wrong: {wrong}")
    if y + 1 < h:
        win.addstr(y + 1, 1, f"Remaining: {remaining}")
    if solved and y + 2 < h:
        win.addstr(y + 2, 1, "SOLVED!", curses.color_pair(1) | curses.A_BOLD)


def draw_help(win, y):
    h, w = win.getmaxyx()
    lines = [
        "Arrow keys: move cursor",
        "1-9: place digit",
        "0/Backspace: clear cell",
        "q: quit",
    ]
    for i, line in enumerate(lines):
        if y + i < h:
            win.addstr(y + i, 1, line, curses.A_DIM)


def model_step(env, policy_net, state, invalid_actions, device):
    """Run one model inference step. Returns (action, next_state, correct, done, solved)."""
    valid_actions = env.get_valid_actions()
    valid_actions = [a for a in valid_actions if a not in invalid_actions]

    if not valid_actions:
        return None, state, False, True, False

    with torch.no_grad():
        state_batch = state.unsqueeze(0)
        q_values = policy_net(state_batch).squeeze(0)
        masked_q = torch.full((729,), float('-inf'), device=device)
        masked_q[valid_actions] = q_values[valid_actions]
        action = int(masked_q.argmax().item())

    next_state, reward, done, info = env.step(action)
    correct = info.get('correct', False)
    solved = info.get('solved', False)

    if not correct:
        invalid_actions.add(action)
        r = action // 9 // 9
        c = (action // 9) % 9
        if env.puzzle is not None:
            env.puzzle.cells[r][c].value = 0
        next_state = env._encode_board(env.puzzle)
        done = False

    return action, next_state, correct, done, solved


def main(stdscr, args):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(50)  # 50ms poll

    # Init colors
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_GREEN, -1)
    curses.init_pair(2, curses.COLOR_RED, -1)
    curses.init_pair(3, curses.COLOR_YELLOW, -1)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Load model
    policy_net = SudokuDQN().to(device)
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    policy_net.load_state_dict(checkpoint['policy_net'])
    policy_net.eval()

    # Generate puzzle
    env = SudokuEnv()
    state = env.reset(num_clues=args.clues)
    assert env.puzzle is not None and env.solution is not None

    # Copy puzzle for human side
    human_puzzle = copy_puzzle(env.puzzle)
    solution = env.solution

    # Model state
    model_correct = 0
    model_wrong = 0
    model_solved = False
    model_done = False
    model_invalid = set()
    model_last_r, model_last_c = -1, -1
    model_last_correct = None
    last_model_time = time.time()

    # Human state
    human_correct = 0
    human_wrong = 0
    human_solved = False
    cursor_r, cursor_c = 0, 0
    # Move cursor to first empty cell
    for r in range(9):
        for c in range(9):
            if not human_puzzle.cells[r][c].given and human_puzzle.cells[r][c].value == 0:
                cursor_r, cursor_c = r, c
                break
        else:
            continue
        break

    # Split screen
    max_h, max_w = stdscr.getmaxyx()
    half_w = max_w // 2

    left_win = curses.newwin(max_h, half_w, 0, 0)
    right_win = curses.newwin(max_h, max_w - half_w, 0, half_w)

    winner = None

    while True:
        now = time.time()

        # --- Model auto-play ---
        if not model_done and not model_solved and now - last_model_time >= args.delay:
            last_model_time = now
            action, state, correct, model_done, model_solved = model_step(
                env, policy_net, state, model_invalid, device
            )
            if action is not None:
                model_last_r = action // 9 // 9
                model_last_c = (action // 9) % 9
                model_last_correct = correct
                if correct:
                    model_correct += 1
                else:
                    model_wrong += 1

            if model_solved and winner is None:
                winner = "model"

        # --- Human input ---
        key = stdscr.getch()
        if key == ord('q'):
            break
        elif key == curses.KEY_UP and cursor_r > 0:
            cursor_r -= 1
        elif key == curses.KEY_DOWN and cursor_r < 8:
            cursor_r += 1
        elif key == curses.KEY_LEFT and cursor_c > 0:
            cursor_c -= 1
        elif key == curses.KEY_RIGHT and cursor_c < 8:
            cursor_c += 1
        elif key in (ord('0'), curses.KEY_BACKSPACE, 127, 8):
            cell = human_puzzle.cells[cursor_r][cursor_c]
            if not cell.given:
                cell.value = 0
        elif ord('1') <= key <= ord('9') and not human_solved:
            cell = human_puzzle.cells[cursor_r][cursor_c]
            if not cell.given:
                digit = key - ord('0')
                correct_digit = solution.cells[cursor_r][cursor_c].value
                if digit == correct_digit:
                    cell.value = digit
                    human_correct += 1
                    if is_solved(human_puzzle, solution):
                        human_solved = True
                        if winner is None:
                            winner = "human"
                else:
                    human_wrong += 1
                    # Flash red briefly - just increment wrong counter, don't place

        # --- Draw ---
        # Left: Model
        y = draw_board(
            left_win, env.puzzle, solution, -1, -1,
            f"  MODEL ({Path(args.model).stem})",
            show_cursor=False,
            last_r=model_last_r, last_c=model_last_c,
            last_correct=model_last_correct,
        )
        model_remaining = count_empty(env.puzzle) if env.puzzle else 0
        draw_stats(left_win, y, model_correct, model_wrong, model_remaining, model_solved)
        left_win.noutrefresh()

        # Right: Human
        y = draw_board(
            right_win, human_puzzle, solution, cursor_r, cursor_c,
            "  YOU",
            show_cursor=True,
        )
        human_remaining = count_empty(human_puzzle)
        draw_stats(right_win, y, human_correct, human_wrong, human_remaining, human_solved)
        draw_help(right_win, y + 4)
        right_win.noutrefresh()

        # Winner banner
        if winner:
            msg = f" {'MODEL' if winner == 'model' else 'YOU'} WON! (press q to quit) "
            bx = max(0, (max_w - len(msg)) // 2)
            stdscr.addstr(0, bx, msg, curses.color_pair(3) | curses.A_BOLD | curses.A_REVERSE)
            stdscr.noutrefresh()

        curses.doupdate()

        if human_solved and model_solved:
            # Both done, wait for quit
            stdscr.nodelay(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human vs Model Sudoku duel")
    parser.add_argument("--clues", type=int, required=True, help="Number of clues")
    parser.add_argument("--model", type=str, required=True, help="Path to checkpoint .pt")
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds between model moves (default: 0.5)"
    )
    args = parser.parse_args()

    curses.wrapper(main, args)
