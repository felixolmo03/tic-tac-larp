"""Tic-tac-toe rules and the bot's move choice (perfect play via minimax).

A board is a 9-character string, cell 1 first, row by row - the same format
the classifier and collect.py use:  'x' = X, 'o' = O, '.' = empty.
    "x.o.x...." ->  X . O
                    . X .
                    . . .
Cells are numbered 1-9 everywhere outside this file (matching aim.json).

    python3 game.py           # play against the bot in the terminal
"""

import random
from functools import lru_cache

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
         (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
         (0, 4, 8), (2, 4, 6)]              # diagonals
# When several moves are equally good, prefer the center, then corners, then edges.
PREFERENCE = [4, 0, 2, 6, 8, 1, 3, 5, 7]


def other(player):
    return "o" if player == "x" else "x"


def winner(board):
    """'x' or 'o' if someone has three in a row, 'draw' if the board is full, else None."""
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return "draw" if "." not in board else None


def empty_cells(board):
    """Empty cells as 1-9."""
    return [i + 1 for i, ch in enumerate(board) if ch == "."]


def place(board, cell, player):
    """Return a new board with player's piece in cell (1-9)."""
    i = cell - 1
    if board[i] != ".":
        raise ValueError(f"cell {cell} is taken")
    return board[:i] + player + board[i + 1:]


def whose_turn(board, first="x"):
    """Who moves next, given who went first. Raises if the counts are impossible."""
    n_first, n_second = board.count(first), board.count(other(first))
    if n_first == n_second:
        return first
    if n_first == n_second + 1:
        return other(first)
    raise ValueError(f"impossible board {board!r}: {first} went first but counts are "
                     f"{first}={n_first}, {other(first)}={n_second}")


@lru_cache(maxsize=None)
def _score(board, to_move, me):
    """Minimax value of the position for `me`: + wins, - losses, 0 draw.
    Faster wins and slower losses score better (depth = empty cells left)."""
    w = winner(board)
    if w == me:
        return 1 + board.count(".")
    if w == other(me):
        return -1 - board.count(".")
    if w == "draw":
        return 0
    scores = [_score(place(board, c, to_move), other(to_move), me) for c in empty_cells(board)]
    return max(scores) if to_move == me else min(scores)


def best_move(board, me, mistake_rate=0.0):
    """Cell (1-9) the bot should play as `me` ('x' or 'o').

    mistake_rate > 0 makes the bot play a random legal move that often (easy mode).
    """
    if winner(board):
        raise ValueError(f"game is already over: {winner(board)}")
    moves = empty_cells(board)
    if mistake_rate and random.random() < mistake_rate:
        return random.choice(moves)
    scored = {c: _score(place(board, c, me), other(me), me) for c in moves}
    best = max(scored.values())
    return next(i + 1 for i in PREFERENCE if (i + 1) in scored and scored[i + 1] == best)


def show(board):
    rows = []
    for r in range(3):
        rows.append(" " + " | ".join(board[r * 3 + c].upper() if board[r * 3 + c] != "." else str(r * 3 + c + 1)
                                     for c in range(3)))
    return "\n---+---+---\n".join(rows)


def play_terminal():
    me = input("Bot plays x or o? [x] ").strip().lower() or "x"
    first = input("Who goes first, x or o? [x] ").strip().lower() or "x"
    board = "........."
    while not winner(board):
        print("\n" + show(board))
        turn = whose_turn(board, first)
        if turn == me:
            cell = best_move(board, me)
            print(f"\nBot ({me.upper()}) plays cell {cell}")
        else:
            try:
                cell = int(input(f"\nYour move ({turn.upper()}), cell 1-9: "))
                board = place(board, cell, turn)
            except (ValueError, IndexError) as e:
                print("Invalid move:", e)
            continue
        board = place(board, cell, turn)
    print("\n" + show(board))
    w = winner(board)
    print("\nDraw!" if w == "draw" else f"\n{w.upper()} wins!")


if __name__ == "__main__":
    play_terminal()
