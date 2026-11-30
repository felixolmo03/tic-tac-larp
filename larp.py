"""Autonomous tic-tac-toe turret - competition main program.

    python3 larp.py --auto --me x       # competition mode: auto-aim from wherever the turret is placed
    python3 larp.py --auto --calibrate  # same, but calibrate first without asking
    python3 larp.py --auto --dry-run    # everything except pulling the trigger
    python3 larp.py --me x              # older mode: fixed aim points from calibrate_aim.py / board.json

--auto (use this): fully automatic. Place the turret, start the program, step back:
  1. it finds the board by itself (sweeping nearest-first from where it was in practice),
     measures its servos and saves HOME - no keys,
  2. goes to SAFE (pointing at the floor) and waits,
  3. SPACE once per turn is the only input.
Each square is hit by steering the camera onto it, so nothing depends on exactly where the
turret stands. The sight (where darts land) comes from the practice shots in aim.json
(recorded beforehand with autoaim.py).

Match flow (follows the hackathon rules):
  * Start-up: turret goes to the SAFE pose (pointing down at the floor).
  * The ONLY input during a match is the turn button: SPACE, one press per turn (terminal or
    camera window). Presses during a turn, and extra presses queued up, are thrown away.
  * Each turn, inside the 60-second clock:
        1. move to HOME (camera sees the board)
        2. read the board until it's stable (5 identical reads; detect.py, no training)
        3. choose the move (minimax in game.py, written by us)
        4. aim at that square and fire exactly one dart
        5. log: board seen, move chosen, aim error, distance, time to fire  -> logs/
  * Camera unplugged or not delivering frames: go to SAFE, wait for it to come back.
  * Ctrl+C (or the physical e-stop on the blaster): turret goes to SAFE.

Our symbol: with --me auto (default), on our first turn of each game an empty board means
we go first, so we're X; otherwise we're the opposite of the symbol already on the board.
Misses mean X/O counts don't have to alternate, so after that we never infer turns from
counts - we just play our symbol on whatever board we see.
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
import numpy as np

import autoaim
import detect
from game import best_move, other, winner
from turret import AIM_FILE, Turret
from vision import BOARD_FILE, Camera, CameraLost, load_board

TURN_KEY = " "              # the turn button (single key on the laptop, allowed by the rules)
TURN_LIMIT = 60.0           # seconds per turn
FIRE_DEADLINE = 55.0        # never fire after this: a late shot could land in the other team's turn
READ_TIMEOUT = 10.0         # max seconds spent waiting for a stable board read
STABLE_FRAMES = 5           # identical reads in a row = stable
AIM_SETTLE = 0.4            # seconds to let the turret stop wobbling before firing
HOME_SETTLE = 0.3           # after moving HOME, ignore frames for this long
LOG_DIR = Path(__file__).with_name("logs")
ARROWS = {63234: (-1, 0), 65361: (-1, 0), 63235: (1, 0), 65363: (1, 0),      # macOS / Linux arrow codes
          63232: (0, 1), 65362: (0, 1), 63233: (0, -1), 65364: (0, -1),
          ord("j"): (-1, 0), ord("l"): (1, 0), ord("i"): (0, 1), ord("k"): (0, -1)}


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
            f.write(json.dumps(row, default=str) + "\n")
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

    def __exit__(self, *_):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)

    def key(self, timeout):
        """Any single key typed in the terminal within `timeout` seconds, else None."""
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if ready else None

    def discard_extra_presses(self):
        """Rules: ignore any extra presses in the same turn - drop everything typed so far."""
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


# ---------------------------------------------------------------- board reading (fixed or auto)

# auto: is auto-aim on; J: image Jacobian (refined during play); track: where our board's
# center sits in the HOME view, so the read always follows OUR board, never the next lane's.
MODE = {"auto": False, "J": None, "track": None}
CAM = {"cam": None}     # the open camera (auto_setup needs it)


def look(frame, board_cfg):
    """Read the board in one frame. Returns (labels, info), or (None, None) if not found."""
    if not MODE["auto"]:
        return detect.read_board(frame, board_cfg)
    view = autoaim.find_board(frame, near=MODE["track"])
    if view is None:
        return None, None
    labels, info = autoaim.read_board(frame, view)
    info["view"], info["frame_shape"] = view, frame.shape
    return labels, info


# ---------------------------------------------------------------- live overlay window

class Display:
    """Live window: detected cells with X/O, the square we chose, and a status line.
    SPACE pressed in this window also counts as the turn button."""

    WINDOW = "turret view (SPACE = turn button)"

    def __init__(self):
        self.status, self.move = "Waiting for SPACE", None

    def show(self, labels, info, status=None, move=None, frame=None):
        """Draw one frame. Returns the raw key code pressed in the window (-1 for none)."""
        if status is not None:
            self.status = status
        if move is not None:
            self.move = move
        if info is None:  # board not found: show the plain camera view
            img = cv2.resize(frame, (630, int(630 * frame.shape[0] / frame.shape[1]))) if frame is not None \
                else np.zeros((630, 630, 3), np.uint8)
            cv2.putText(img, "BOARD NOT FOUND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            img = detect.draw(labels, info, with_mask=False)
        if self.move and info is not None:  # thick magenta box on the square we're shooting
            x0, y0, x1, y1 = info["boxes"][self.move - 1]
            cv2.rectangle(img, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (255, 0, 255), 5)
        cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, self.status, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(self.WINDOW, img)
        return cv2.waitKeyEx(1)

    def drain_keys(self):
        """Throw away keys pressed in the window during the turn (rules: ignore extra presses)."""
        for _ in range(30):
            cv2.waitKey(1)


def stable_read(cam, board_cfg, deadline, display, newer_than=0.0):
    """Read the board until STABLE_FRAMES identical reads in a row (a hand or a swinging marker
    breaks the streak). If time runs out, use the most common read. Returns
    (board string, info, stable) or raises RuntimeError if the board was never found."""
    seen, streak, last, info, last_info = Counter(), 0, None, None, None
    t_new = newer_than
    while time.time() < deadline:
        frame = cam.get(newer_than=t_new)
        t_new = time.time() - 0.001
        labels, info = look(frame, board_cfg)
        display.show(labels, info, status=f"Reading board... ({streak}/{STABLE_FRAMES} stable)", frame=frame)
        if info is None or not info["grid_found"]:
            continue
        last_info = info
        key = "".join(labels)
        seen[key] += 1
        streak = streak + 1 if key == last else 1
        last = key
        if streak >= STABLE_FRAMES:
            return key, info, True
    if seen:
        return seen.most_common(1)[0][0], last_info, False
    raise RuntimeError("Board not found from HOME")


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


def read_from_home(turret, cam, board_cfg, display, log, t0):
    """Go HOME and read the board. In auto mode, if the board isn't where it should be
    (bumped turret, moved board), search nearby, re-center, and make that the new HOME."""
    turret.home()
    try:
        return stable_read(cam, board_cfg, t0 + READ_TIMEOUT, display, newer_than=time.time() + HOME_SETTLE)
    except RuntimeError:
        if not MODE["auto"]:
            raise
    log.write("board_lost_searching")
    if not autoaim.search_board(turret, cam):
        raise RuntimeError("Board not found near HOME")
    _, view = autoaim.look(cam, time.time())
    if view is not None:
        _, MODE["J"], _ = autoaim.center_board(turret, cam, MODE["J"], near=view.center())
        _, view = autoaim.look(cam, time.time())
    if view is None:
        raise RuntimeError("Board lost again after searching")
    turret.aim["home"] = list(turret.pose())          # new HOME for the rest of the match
    MODE["track"] = view.center().tolist()
    log.write("new_home", home=turret.aim["home"])
    return stable_read(cam, board_cfg, time.time() + READ_TIMEOUT, display, newer_than=time.time())


def play_turn(turret, cam, board_cfg, log, state, args, turn_no, display):
    """Everything between one button press and the dart leaving the blaster."""
    t0 = time.time()
    display.move = None
    if MODE["auto"] and MODE["J"] is None:      # start-up setup failed: try again now
        display.show(None, None, status="Setting up (finding the board)...", frame=cam.get())
        if not auto_setup(turret, log):
            raise RuntimeError("Board not found - turn skipped")
    board_str, info, stable = read_from_home(turret, cam, board_cfg, display, log, t0)
    img = log.image(f"turn{turn_no:03d}", detect.draw(list(board_str), info))
    log.image(f"turn{turn_no:03d}_raw", info["image"])  # clean frame, for re-tuning detection later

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
              move=move, seconds=round(time.time() - t0, 2), image=img)

    if MODE["auto"]:
        view = info.get("view")
        near = view.center() if view is not None else MODE["track"]
        err, MODE["J"], closed = autoaim.aim_cell(turret, cam, MODE["J"], turret.aim, move, near=near)
        dist = autoaim.distance(turret.aim, view, info["frame_shape"]) if view is not None else None
        log.write("aimed", turn=turn_no, move=move, error_px=round(err, 1), closed_loop=closed,
                  distance_m=None if dist is None else round(dist, 2), pose=list(turret.pose()))
    else:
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


# ---------------------------------------------------------------- calibration / start menu

def calibrate_fixed(turret, cam, cam_index, log):
    """Older fixed-aim mode: SAFE/HOME/aim points by hand, then the board corners."""
    import curses
    import calibrate_aim
    import calibrate_board

    print("\nCALIBRATION 1/2 - aim. Keys go to the terminal: z = SAFE, 0 = HOME, a then f = test shot,\n"
          "click the camera window where it hit,\n1 3 7 9 5 = save the shot-tested squares (the rest are estimated), "
          "q = next step.", flush=True)
    input("Press ENTER to start...")
    calibrate_aim.clear_cells(turret.aim)
    curses.wrapper(calibrate_aim.main, turret, cam)
    cv2.destroyAllWindows()
    print("\nCALIBRATION 2/2 - board. Click the 4 outer corners in the camera window, "
          "o = rotate numbering, s = save.", flush=True)
    turret.home()
    time.sleep(0.5)
    if not calibrate_board.calibrate(cam, cam_index):
        print("Board not saved - keeping the previous board.json.", flush=True)
    turret.safe()
    turret.aim = json.loads(AIM_FILE.read_text()) if AIM_FILE.exists() else {}
    turret._configure()
    board_cfg = load_board()
    log.write("calibrated", aim=turret.aim, board_corners=board_cfg["corners"])
    return board_cfg


def start_menu(turret, cam, board_cfg, display, log):
    """Camera window before the match.
    auto mode: arrows / i j k l frame the board, c calibrates here, ENTER starts.
    fixed mode: c runs the hand calibration, ENTER starts. Keys work in terminal or window."""
    with TurnButton() as button:
        while True:
            frame = cam.get()
            labels, info = look(frame, board_cfg)
            ready = (not MODE["auto"]) or MODE["J"] is not None
            hint = ("arrows frame the board | c = calibrate here | ENTER = start" if MODE["auto"]
                    else "c = calibrate | ENTER = start")
            k = display.show(labels, info, status=hint if ready else "arrows frame the board, then c = calibrate",
                             frame=frame)
            typed = button.key(0.02)
            if typed is not None:
                k = ord(typed)
            if MODE["auto"] and k in ARROWS:
                pan, tilt = turret.pose()
                d = ARROWS[k]
                turret.move(pan + 3 * d[0], tilt + 3 * d[1])
                MODE["track"] = None            # framing changed: follow the board nearest the center
            elif k == ord("c"):
                if not MODE["auto"]:
                    return "calibrate"
                try:
                    MODE["J"] = autoaim.auto_calibrate(turret, cam, turret.aim, log=print)
                    MODE["track"] = turret.aim["home_board_px"]
                    log.write("auto_calibrated", jacobian=MODE["J"].round(2).tolist(), home=turret.aim["home"],
                              focal_px=autoaim.focal(turret.aim))
                except (RuntimeError, CameraLost) as e:
                    print(f"Calibration failed: {e}", flush=True)
            elif k in (13, 10, ord(" ")) and ready:
                button.discard_extra_presses()
                display.drain_keys()
                return "start"


def auto_setup(turret, log):
    """Competition setup with NO keys: find the board (searching nearest-first from where it
    was during practice, straight ahead), measure the servos, save HOME. Returns True if ready."""
    aim = turret.aim
    start = (aim["home"][0] if "home" in aim else 90.0, aim["home"][1] if "home" in aim else 70.0)
    print(f"Auto-setup: looking for the board from pan {start[0]:g}, tilt {start[1]:g}...", flush=True)
    try:
        MODE["J"] = autoaim.auto_calibrate(turret, CAM["cam"], aim, log=print, search_from=start)
        MODE["track"] = aim["home_board_px"]
        log.write("auto_setup_done", jacobian=MODE["J"].round(2).tolist(), home=aim["home"],
                  sight_shots=len(aim.get("sight_shots", [])))
        return True
    except (RuntimeError, CameraLost) as e:
        log.write("auto_setup_failed", error=str(e))
        return False


def reopen_camera(index, turret, log):
    """Camera lost: stay in SAFE and keep retrying until it's back."""
    turret.safe()
    log.write("camera_lost_safe_position")
    while True:
        time.sleep(2)
        try:
            cam = Camera(index)
            log.write("camera_back")
            return cam
        except Exception:
            print("  ...waiting for the camera to come back (turret is in SAFE)", flush=True)


# ---------------------------------------------------------------- main loop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--me", choices=["auto", "x", "o"], default="auto", help="our symbol (default: work it out)")
    ap.add_argument("--dry-run", action="store_true", help="aim but never pull the trigger")
    ap.add_argument("--calibrate", action="store_true", help="calibrate first without asking")
    ap.add_argument("--auto", action="store_true",
                    help="auto-aim from any position: find the board and steer onto squares (autoaim.py)")
    ap.add_argument("--menu", action="store_true",
                    help="with --auto: practice menu (arrows frame, c calibrates, ENTER starts) instead of auto-setup")
    args = ap.parse_args()
    MODE["auto"] = args.auto

    log = TurnLog()
    turret = Turret()
    turret.safe()                                   # rules: safe position on start-up
    log.write("start", me=args.me, dry_run=args.dry_run, auto=args.auto, log=str(log.path),
              fine_aiming=getattr(turret, "fine", False))
    cam_index = load_board().get("camera", 0) if BOARD_FILE.exists() else 0
    cam = Camera(cam_index)
    CAM["cam"] = cam
    display = Display()

    # Calibration happens before the match starts (the button rules apply only once it has).
    if args.auto:
        # Competition: nobody may touch anything but the turn button, so set up by itself:
        # find the board, measure the servos, save HOME - then wait in SAFE for SPACE.
        # (--menu gives the old practice menu: arrows to frame, c to calibrate, ENTER to start.)
        board_cfg = load_board() if BOARD_FILE.exists() else {}
        aim = turret.aim
        if args.menu:
            MODE["J"] = np.array(aim["jacobian"]) if "jacobian" in aim else None
            MODE["track"] = aim.get("home_board_px") if MODE["J"] is not None else None
            if "home" in aim:
                turret.home()
            start_menu(turret, cam, board_cfg, display, log)
        elif not auto_setup(turret, log):
            print("Board not found at start-up - will search again on the first SPACE.", flush=True)
        log.write("match_settings", jacobian=None if MODE["J"] is None else MODE["J"].round(2).tolist(),
                  home=aim.get("home"), focal_px=autoaim.focal(aim), sight_shots=len(aim.get("sight_shots", [])),
                  sight_correction=aim.get("sight_correction"))
    elif args.calibrate or not BOARD_FILE.exists() or not AIM_FILE.exists():
        board_cfg = calibrate_fixed(turret, cam, cam_index, log)
    else:
        board_cfg = load_board()
        turret.home()
        print("\nCamera window open: press c to calibrate, or ENTER to start the match.", flush=True)
        if start_menu(turret, cam, board_cfg, display, log) == "calibrate":
            cv2.destroyAllWindows()
            board_cfg = calibrate_fixed(turret, cam, cam_index, log)
    turret.safe()                                    # rules: SAFE until the first turn
    display.status = "Waiting for SPACE"
    state = {"game": 0, "me": None}
    turn_no = 0

    print("\nReady. Press SPACE once per turn. Ctrl+C = stop (turret goes to SAFE).\n", flush=True)
    try:
        with TurnButton() as button:
            while True:
                # While waiting: keep the live view up (this also catches a camera disconnect
                # right away) and watch for SPACE in the terminal or in the window.
                try:
                    frame = cam.get()
                    labels, info = look(frame, board_cfg)
                    key = display.show(labels, info, frame=frame)
                except CameraLost:
                    cam.release()
                    cam = reopen_camera(cam_index, turret, log)
                    continue
                if key != ord(TURN_KEY) and button.key(0.02) != TURN_KEY:
                    continue
                turn_no += 1
                log.write("button", turn=turn_no)
                try:
                    play_turn(turret, cam, board_cfg, log, state, args, turn_no, display)
                except CameraLost:
                    cam.release()
                    cam = reopen_camera(cam_index, turret, log)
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
            cam.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
