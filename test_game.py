"""Checks for game.py.   python3 test_game.py"""

from game import best_move, other, place, whose_turn, winner


def test_takes_the_win():
    # X has 1 and 2; cell 3 wins (O threatens 4-5-6 too, but winning comes first).
    assert best_move("xx.oo....", "x") == 3


def test_blocks_the_loss():
    # O threatens 1-2-3; X must block at 3.
    assert best_move("oo.x.....", "x") == 3


def test_blocks_the_column():
    # X has corners 1 and 9; O has 2 and 5, threatening the 2-5-8 column. X must take 8.
    assert best_move("xo..o...x", "x") == 8


def test_opening_is_center():
    assert best_move(".........", "x") == 5


def test_turns_and_bad_counts():
    assert whose_turn(".........", "x") == "x"
    assert whose_turn("x........", "x") == "o"
    assert whose_turn("o........", "o") == "x"
    try:
        whose_turn("xx.......", "x")
        raise AssertionError("should reject two X with no O")
    except ValueError:
        pass


def test_never_loses_exhaustive():
    """Play the bot against EVERY possible opponent move sequence, as X and as O,
    going first and second. The bot must never lose."""
    games = 0

    def explore(board, bot, turn):
        nonlocal games
        w = winner(board)
        if w:
            games += 1
            assert w != other(bot), f"bot {bot} lost: {board}"
            return
        if turn == bot:
            explore(place(board, best_move(board, bot), bot), bot, other(turn))
        else:
            for i, ch in enumerate(board):
                if ch == ".":
                    explore(place(board, i + 1, turn), bot, other(turn))

    for bot in "xo":
        for first in "xo":
            explore(".........", bot, first)
    print(f"  checked {games} complete games: bot never lost")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
