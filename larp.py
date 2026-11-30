"""Autonomous tic-tac-toe turret - competition main program.

    python3 larp.py                 # our symbol worked out each game (see below)
    python3 larp.py --me x          # force our symbol
    python3 larp.py --dry-run       # do everything except pull the trigger

Match flow (follows the hackathon rules):
  * Start-up: turret goes to the SAFE pose (pointing at the floor).
  * The ONLY input during a match is the turn button: the SPACE key, one press per
    turn. Presses during a turn, and extra presses queued up, are thrown away.
  * Each turn, inside the 60-second clock:
        1. move to HOME (camera sees the board)
        2. read the board until it's stable (detect.py, no training)
        3. choose the move (minimax in game.py, written by us)
        4. aim at that square (aim.json) and fire exactly one dart
        5. log: board seen, move chosen, time to fire  -> logs/
  * Camera unplugged or unreadable: stop, go to SAFE, wait for it to come back.
  * Ctrl+C (or the physical e-stop on the blaster): turret goes to SAFE.

Our symbol: with --me auto (default), on our first turn of each game an empty
board means we go first, so we're X; otherwise we're the opposite of the
symbol already on the board. Misses mean X/O counts don't have to alternate,
so after that we never infer turns from counts - we just play our symbol.
"""

import argparse
import json
import select
import sys
import termios
import time
import tty
from collections import Counter
from pathlib import Path

import cv2

import detect
from game import best_move, other, winner
from turret import Turret
from vision import ROTATE_180, load_board, open_camera

TURN_KEY = " "              # the turn button (single key on the laptop, allowed by the rules)
TURN_LIMIT = 60.0           # seconds per turn
FIRE_DEADLINE = 55.0        # never fire after this: a late shot could land in the other team's turn
READ_TIMEOUT = 15.0         # max seconds spent waiting for a stable board read
STABLE_FRAMES = 5           # identical reads in a row = stable
AIM_SETTLE = 0.6            # seconds to let the turret stop wobbling before firing
LOG_DIR = Path(__file__).with_name("logs")


class CameraLost(Exception):
    pass


# ---------------------------------------------------------------- logging

class TurnLog:
    """One JSON line per event in logs/turns_<date>.jsonl, plus the board image for every turn."""

    def __init__(self):
        LOG_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = LOG_DIR / f"turns_{stamp}.jsonl"
        self.img_dir = LOG_DIR / f"images_{stamp}"
        self.img_dir.mkdir(exist_ok=True)

    def write(self, event, **fields):
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{row['time'][11:]}] {event}: " + ", ".join(f"{k}={v}" for k, v in fields.items()), flush=True)

    def image(self, name, img):
        path = self.img_dir / f"{name}.jpg"
        cv2.imwrite(str(path), img)
        return str(path)


# ---------------------------------------------------------------- turn button

class TurnButton:
    """Reads single key presses from the terminal without needing ENTER."""

    def __enter__(self):
        self.old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)

    def pressed(self, timeout):
        """True if the turn key was pressed within `timeout` seconds."""
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready) and sys.stdin.read(1) == TURN_KEY

    def discard_extra_presses(self):
        """Rules: ignore any extra presses in the same turn - drop everything typed so far."""
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


# ---------------------------------------------------------------- live overlay window

class Display:
    """Live window: detected cells with X/O, the square we chose, and a status line.
    SPACE pressed in this window also counts as the turn button."""

    WINDOW = "turret view (SPACE = turn button)"

    def __init__(self):
        self.status, self.move = "Waiting for SPACE", None

    def show(self, labels, info, status=None, move=None):
        """Draw one frame. Returns the key pressed in the window (or 255 for none)."""
        if status is not None:
            self.status = status
        if move is not None:
            self.move = move
        img = detect.draw(labels, info, with_mask=False)
        if self.move:  # thick magenta box on the square we're shooting
            x0, y0, x1, y1 = info["boxes"][self.move - 1]
            cv2.rectangle(img, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (255, 0, 255), 5)
        cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, self.status, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(self.WINDOW, img)
        return cv2.waitKey(1) & 0xFF

    def drain_keys(self):
        """Throw away keys pressed in the window during the turn (rules: ignore extra presses)."""
        for _ in range(30):
            cv2.waitKey(1)


# ---------------------------------------------------------------- vision

def grab(cap):
    """One fresh frame; raises CameraLost if the camera stopped answering."""
    for _ in range(3):  # throw away buffered (old) frames
        cap.grab()
    ok, frame = cap.read()
    if not ok or frame is None:
        raise CameraLost("camera returned no frame")
    return cv2.rotate(frame, cv2.ROTATE_180) if ROTATE_180 else frame  # webcam is mounted upside down


def stable_read(cap, board, deadline, display):
    """Read the board until STABLE_FRAMES identical reads in a row (hands/darts moving
    break the streak). If time runs out, use the most common read."""
    seen, streak, last, info = Counter(), 0, None, None
    while time.time() < deadline:
        labels, info = detect.read_board(grab(cap), board)
        display.show(labels, info, status=f"Reading board... ({streak}/{STABLE_FRAMES} stable)")
        if not info["grid_found"]:
            continue  # don't trust frames where the grid wasn't found
        key = "".join(labels)
        seen[key] += 1
        streak = streak + 1 if key == last else 1
        last = key
        if streak >= STABLE_FRAMES:
            return key, info, True
    if seen:
        return seen.most_common(1)[0][0], info, False
    # Grid never found: fall back to a read at the calibrated position.
    labels, info = detect.read_board(grab(cap), board)
    return "".join(labels), info, False


# ---------------------------------------------------------------- one turn

def decide_symbol(board_str, me_arg, current):
    """Our symbol for this game (see module docstring)."""
    if me_arg != "auto":
        return me_arg
    if current:
        return current
    pieces = set(board_str) - {"."}
    if not pieces:
        return "x"                 # empty board on our first turn: we go first = X
    if len(pieces) == 1:
        return other(pieces.pop())  # only the opponent's symbol is up there
    return "x"                     # shouldn't happen on our first turn; X is the safer guess


def play_turn(turret, cap, board_cfg, log, state, args, turn_no, display):
    """Everything between one button press and the dart leaving the blaster."""
    t0 = time.time()
    display.move = None
    turret.home()                                   # camera needs the HOME view of the board
    time.sleep(0.3)                                 # let it stop shaking before reading
    board_str, info, stable = stable_read(cap, board_cfg, t0 + READ_TIMEOUT, display)
    img = log.image(f"turn{turn_no:03d}", detect.draw(list(board_str), info))

    # An empty board (the referee clears it between games) or our first press = a new game.
    if board_str == "........." or state["game"] == 0:
        state["game"] += 1
        state["me"] = None
    state["me"] = decide_symbol(board_str, args.me, state["me"])
    me = state["me"]

    result = winner(board_str)
    if result:
        display.show(list(board_str), info, status=f"Game over: {result.upper() if result != 'draw' else 'draw'}")
        log.write("game_over", game=state["game"], board=board_str, result=result, image=img)
        return
    move = best_move(board_str, me)
    display.show(list(board_str), info, status=f"We are {me.upper()} - aiming at square {move}", move=move)
    log.write("decided", game=state["game"], turn=turn_no, me=me, board=board_str, stable=stable,
              grid_found=info["grid_found"], move=move, seconds=round(time.time() - t0, 2), image=img)

    turret.aim_cell(move)
    time.sleep(AIM_SETTLE)
    elapsed = time.time() - t0
    if elapsed > FIRE_DEADLINE:
        log.write("not_fired_too_late", turn=turn_no, move=move, seconds=round(elapsed, 2))
        turret.home()
        return
    if args.dry_run:
        display.status = f"DRY RUN: would fire at square {move} ({elapsed:.1f} s)"
        log.write("dry_run_no_fire", turn=turn_no, move=move, time_to_fire=round(elapsed, 2))
    else:
        turret.fire()                               # exactly one dart
        display.status = f"Fired at square {move} ({time.time() - t0:.1f} s). Waiting for SPACE"
        log.write("fired", game=state["game"], turn=turn_no, me=me, board=board_str, move=move,
                  time_to_fire=round(time.time() - t0, 2))
    turret.home()


# ---------------------------------------------------------------- main loop

def reopen_camera(index, turret, log):
    """Camera lost: stay in SAFE and keep retrying until it's back."""
    turret.safe()
    log.write("camera_lost_safe_position")
    while True:
        time.sleep(2)
        try:
            cap = open_camera(index)
            grab(cap)
            log.write("camera_back")
            return cap
        except Exception:
            print("  ...waiting for the camera to come back (turret is in SAFE)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--me", choices=["auto", "x", "o"], default="auto", help="our symbol (default: work it out)")
    ap.add_argument("--dry-run", action="store_true", help="aim but never pull the trigger")
    args = ap.parse_args()

    board_cfg = load_board()
    log = TurnLog()
    turret = Turret()
    turret.safe()                                   # rules: safe position on start-up
    log.write("start", me=args.me, dry_run=args.dry_run, log=str(log.path))
    cap = open_camera(board_cfg["camera"])
    state = {"game": 0, "me": None}
    turn_no = 0
    display = Display()

    print(f"\nReady. Press SPACE once per turn. Ctrl+C = stop (turret goes to SAFE).\n", flush=True)
    try:
        with TurnButton() as button:
            while True:
                # While waiting: keep the live view up (this also catches a camera disconnect
                # right away) and watch for SPACE in the terminal or in the window.
                try:
                    labels, info = detect.read_board(grab(cap), board_cfg)
                    key = display.show(labels, info)
                except CameraLost:
                    cap.release()
                    cap = reopen_camera(board_cfg["camera"], turret, log)
                    continue
                if key != ord(TURN_KEY) and not button.pressed(timeout=0.02):
                    continue
                turn_no += 1
                log.write("button", turn=turn_no)
                try:
                    play_turn(turret, cap, board_cfg, log, state, args, turn_no, display)
                except CameraLost:
                    cap.release()
                    cap = reopen_camera(board_cfg["camera"], turret, log)
                except Exception as e:      # never crash mid-match: log it, go safe, wait for the next press
                    display.status = f"ERROR: {e!r} - turret in SAFE"
                    log.write("turn_error", turn=turn_no, error=repr(e))
                    turret.safe()
                button.discard_extra_presses()
                display.drain_keys()
    except KeyboardInterrupt:
        pass
    finally:
        log.write("stop")
        try:
            turret.safe()
        except Exception as e:  # a Nano that just rebooted is already in SAFE (firmware boots there)
            log.write("safe_on_stop_failed", error=repr(e))
        finally:
            turret.close()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
