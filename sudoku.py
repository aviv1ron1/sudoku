import json
import math
import os
import random
import copy


class Cell:
    def __init__(self, value=0, given=False):
        self.value = value
        self.given = given
        self.has_error = False


class Puzzle:
    def __init__(self, size=9):
        box = int(math.isqrt(size))
        if box * box != size:
            raise ValueError(f"Size must be a perfect square, got {size}")
        self.size = size
        self.box = box
        self.cells = [[Cell() for _ in range(size)] for _ in range(size)]

    def get(self, row, col):
        return self.cells[row][col].value

    def set(self, row, col, value, given=False):
        self.cells[row][col].value = value
        self.cells[row][col].given = given

    def validate(self):
        for row in self.cells:
            for cell in row:
                cell.has_error = False

        errors = []

        for r in range(self.size):
            seen = {}
            for c in range(self.size):
                val = self.get(r, c)
                if val == 0:
                    continue
                if val < 1 or val > self.size:
                    self.cells[r][c].has_error = True
                    errors.append({"type": "invalid_value", "row": r, "col": c, "value": val})
                elif val in seen:
                    self.cells[r][c].has_error = True
                    self.cells[r][seen[val]].has_error = True
                    errors.append({"type": "row_duplicate", "row": r, "cols": [seen[val], c], "value": val})
                else:
                    seen[val] = c

        for c in range(self.size):
            seen = {}
            for r in range(self.size):
                val = self.get(r, c)
                if val == 0:
                    continue
                if val in seen:
                    self.cells[r][c].has_error = True
                    self.cells[seen[val]][c].has_error = True
                    errors.append({"type": "col_duplicate", "col": c, "rows": [seen[val], r], "value": val})
                else:
                    seen[val] = r

        for br in range(0, self.size, self.box):
            for bc in range(0, self.size, self.box):
                seen = {}
                for r in range(br, br + self.box):
                    for c in range(bc, bc + self.box):
                        val = self.get(r, c)
                        if val == 0:
                            continue
                        if val in seen:
                            self.cells[r][c].has_error = True
                            pr, pc = seen[val]
                            self.cells[pr][pc].has_error = True
                            errors.append({
                                "type": "box_duplicate",
                                "box": [br, bc],
                                "cells": [seen[val], [r, c]],
                                "value": val,
                            })
                        else:
                            seen[val] = [r, c]

        return errors

    def print(self):
        width = len(str(self.size))
        h_sep = "+".join(["-" * (self.box * (width + 1) + 1) for _ in range(self.box)])
        for r in range(self.size):
            if r > 0 and r % self.box == 0:
                print(h_sep)
            row_parts = []
            for b in range(self.box):
                cells = []
                for c in range(b * self.box, (b + 1) * self.box):
                    val = self.get(r, c)
                    cells.append(str(val).rjust(width) if val != 0 else ".".rjust(width))
                row_parts.append(" ".join(cells))
            print(" | ".join(row_parts))

    def export(self):
        data = {
            "size": self.size,
            "puzzle": [self.get(r, c) for r in range(self.size) for c in range(self.size)],
            "givens": [self.cells[r][c].given for r in range(self.size) for c in range(self.size)],
            "errors": [self.cells[r][c].has_error for r in range(self.size) for c in range(self.size)],
        }
        return json.dumps(data)


def generate_puzzle(size=9, num_clues=None):
    box = int(math.isqrt(size))
    if box * box != size:
        raise ValueError(f"Size must be a perfect square, got {size}")
    if num_clues is None:
        num_clues = size * size // 3

    board = [[0] * size for _ in range(size)]

    def _is_valid(row, col, num):
        if num in board[row]:
            return False
        if any(board[r][col] == num for r in range(size)):
            return False
        box_r, box_c = (row // box) * box, (col // box) * box
        for r in range(box_r, box_r + box):
            for c in range(box_c, box_c + box):
                if board[r][c] == num:
                    return False
        return True

    def _fill():
        for r in range(size):
            for c in range(size):
                if board[r][c] == 0:
                    nums = list(range(1, size + 1))
                    random.shuffle(nums)
                    for num in nums:
                        if _is_valid(r, c, num):
                            board[r][c] = num
                            if _fill():
                                return True
                            board[r][c] = 0
                    return False
        return True

    _fill()

    # Build the solution puzzle
    solution = Puzzle(size)
    for r in range(size):
        for c in range(size):
            solution.set(r, c, board[r][c], given=True)

    # Build the puzzle by removing cells
    puzzle = copy.deepcopy(solution)
    cells = [(r, c) for r in range(size) for c in range(size)]
    random.shuffle(cells)
    to_remove = size * size - num_clues
    for r, c in cells:
        if to_remove <= 0:
            break
        puzzle.set(r, c, 0, given=False)
        to_remove -= 1

    return puzzle, solution


if __name__ == "__main__":
    size = int(os.environ.get("SUDOKU_SIZE", "9"))

    print(f"Generating {size}x{size} Sudoku...\n")

    puzzle, solution = generate_puzzle(size)

    print("Puzzle:")
    puzzle.print()
    print("\nSolution:")
    solution.print()

    print(f"\nSerialized:\n{puzzle.export()}")
