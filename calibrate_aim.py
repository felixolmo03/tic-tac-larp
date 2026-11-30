"""Jog the turret with the keyboard and save aim points to aim.json.

    python3 calibrate_aim.py               # with live camera window (camera from board.json, else 0)
    python3 calibrate_aim.py --no-camera

Keys:
  arrows      pan / tilt by the current step
  > or .      trigger servo (ch 3) to the FIRE angle (clockwise, from aim.json) - only when armed
  < or ,      trigger servo (ch 3) back to REST
              (Shift+Right / Shift+Left do the same, if your terminal sends them)
  + / -       bigger / smaller step (1, 2, 5, 10 degrees)
  0           save current pose as HOME (camera sees whole board)
  z           save current pose as SAFE (pointing down at the floor in front of the board)
  1-9         save current pose as that cell (1 = top-left, 9 = bottom-right).
              Only 1, 3, 7, 9 and 5 need test shots; the rest are estimated (shown with ~)
  x           clear all 9 saved squares (do this after moving the turret)
  g           go to the saved pose of the next digit you press
  a           arm / disarm firing
  f           fire (only when armed)
  h           go home
  q           quit (aim.json is saved after every change)
"""

import argparse
import curses
import json

import cv2

from turret import AIM_FILE, Turret

STEPS = [1, 2, 5, 10]
MAX_TEST_SHOTS = 5  # competition calibration allows at most 5 test shots
CH_TRIGGER = 3


CAM_WINDOW = "turret camera (click = where the dart hit; keys go to the terminal)"


def on_click(event, x, y, _flags, aim):
    """Click where a test dart hit: that pixel becomes the gun sight ("impact_px").
    The camera moves with the barrel, so the dart always lands at that spot in the
    image - after this, aim by putting the green sight on a square's center."""
    if event == cv2.EVENT_LBUTTONDOWN:
        aim["impact_px"] = [x, y]
        AIM_FILE.write_text(json.dumps(aim, indent=2))


def show_camera(cap, aim):
    """Live webcam: red crosshair = image center, green sight = where darts land.
    Never lets a camera hiccup kill the tool."""
    from vision import read
    try:
        frame = read(cap)
    except RuntimeError:
        return
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 0, 255), 2)
    cv2.line(frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 0, 255), 2)
    if "impact_px" in aim:
        x, y = aim["impact_px"]
        cv2.circle(frame, (x, y), 18, (0, 255, 0), 2)
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        cv2.putText(frame, "dart lands here", (x + 22, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No sight yet: fire a test shot, then click where it hit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow(CAM_WINDOW, frame)
    cv2.waitKey(1)


def cell_text(aim, cell):
    """Saved point as [pan, tilt]; an estimated one as ~[pan, tilt]; '-' if it can't be estimated yet."""
    from turret import estimate_aim
    if str(cell) in aim:
        return str(aim[str(cell)])
    try:
        return "~" + str(estimate_aim(aim, cell))
    except KeyError:
        return "-"


def clear_cells(aim):
    """Forget all 9 square aim points (keeps HOME, SAFE, the sight and trigger settings)."""
    for c in range(1, 10):
        aim.pop(str(c), None)
    AIM_FILE.write_text(json.dumps(aim, indent=2))


def main(scr, turret, cap):
    curses.curs_set(0)
    scr.timeout(30)  # don't block on keys, so the camera window keeps updating
    aim = turret.aim
    pan, tilt = turret.pose()
    step_i, armed, msg = 1, False, "Ready."
    trigger = "?"
    shots = 0
    from turret import TRIGGER_DEFAULTS
    trig = {**TRIGGER_DEFAULTS, **aim.get("trigger", {})}
    redraw = True
    if cap is not None:
        cv2.namedWindow(CAM_WINDOW)
        cv2.setMouseCallback(CAM_WINDOW, on_click, aim)

    while True:
        if cap is not None:
            show_camera(cap, aim)
        if not redraw:
            k = scr.getch()
            if k == -1:
                continue
            redraw = True
        else:
            k = -1
        scr.erase()
        scr.addstr(0, 0, "TURRET AIM CALIBRATION", curses.A_BOLD)
        scr.addstr(2, 0, f"pan={pan:5.1f}  tilt={tilt:5.1f}  step={STEPS[step_i]}")
        scr.addstr(3, 0, "ARMED" if armed else "disarmed",
                   curses.A_REVERSE if armed else curses.A_NORMAL)
        scr.addstr(3, 12, f"trigger={trigger}")
        scr.addstr(3, 40, f"test shots {shots}/{MAX_TEST_SHOTS}",
                   curses.A_REVERSE if shots >= MAX_TEST_SHOTS else curses.A_NORMAL)
        scr.addstr(5, 0, f"Saved:  home={aim.get('home', '-')}  safe={aim.get('safe', '-')}")
        for row in range(3):
            cells = [f"{c}:{cell_text(aim, c):>11}" for c in range(row * 3 + 1, row * 3 + 4)]
            scr.addstr(6 + row, 2, "   ".join(cells))
        help_line = "arrows move | < > trigger | +/- step | 0 home | z safe | 1-9 save cell | x clear | g<n> goto | a arm | f fire | q quit"
        scr.addstr(10, 0, help_line[: curses.COLS - 1])
        scr.addstr(12, 0, msg[: curses.COLS - 1])
        scr.refresh()

        if k == -1:
            redraw = False
            continue
        step = STEPS[step_i]
        try:
            if k == ord("q"):
                return
            elif k in (curses.KEY_LEFT, curses.KEY_RIGHT, curses.KEY_UP, curses.KEY_DOWN):
                pan += {curses.KEY_LEFT: step, curses.KEY_RIGHT: -step}.get(k, 0)
                tilt += {curses.KEY_UP: step, curses.KEY_DOWN: -step}.get(k, 0)
                turret.move(pan, tilt)
                pan, tilt = turret.pose()  # firmware clamps to its limits
                msg = ""
            elif k in (ord(">"), ord("."), curses.KEY_SRIGHT):
                # The gun fires when the arm turns clockwise, so this needs arming.
                if armed:
                    turret.send(f"S{CH_TRIGGER},{trig['fire']}")
                    trigger, msg = f"{trig['fire']} (fire)", "Trigger pushed to the FIRE angle"
                else:
                    msg = "Not armed (press a first) - > pushes the trigger"
            elif k in (ord("<"), ord(","), curses.KEY_SLEFT):
                turret.send(f"S{CH_TRIGGER},{trig['rest']}")
                trigger, msg = f"{trig['rest']} (rest)", "Trigger back at REST"
            elif k in (ord("+"), ord("=")):
                step_i = min(step_i + 1, len(STEPS) - 1)
            elif k == ord("-"):
                step_i = max(step_i - 1, 0)
            elif k == ord("x"):
                clear_cells(aim)
                msg = "Cleared all 9 squares - save 1, 3, 7, 9 and 5 again"
            elif k == ord("z"):
                aim["safe"] = [pan, tilt]
                AIM_FILE.write_text(json.dumps(aim, indent=2))
                msg = f"Saved SAFE = ({pan}, {tilt})"
            elif k == ord("0") or ord("1") <= k <= ord("9"):
                key = "home" if k == ord("0") else chr(k)
                aim[key] = [pan, tilt]
                AIM_FILE.write_text(json.dumps(aim, indent=2))
                msg = f"Saved {key} = ({pan}, {tilt})"
            elif k == ord("g"):
                scr.timeout(-1)
                key = chr(scr.getch())
                scr.timeout(30)
                key = "home" if key == "0" else key
                if key in aim:
                    turret.move(*aim[key])
                    pan, tilt = turret.pose()
                    msg = f"Went to {key}"
                else:
                    msg = f"{key} not saved yet"
            elif k == ord("h"):
                turret.home()
                pan, tilt = turret.pose()
                msg = "Home"
            elif k == ord("a"):
                armed = not armed
                msg = "ARMED - keep clear of the line of fire" if armed else "Disarmed"
            elif k == ord("f"):
                if not armed:
                    msg = "Not armed (press a first)"
                elif shots >= MAX_TEST_SHOTS:
                    msg = f"Already used {MAX_TEST_SHOTS} test shots - press f again within 2 s to fire anyway"
                    scr.timeout(2000)
                    again = scr.getch()
                    scr.timeout(30)
                    if again == ord("f"):
                        shots += 1
                        msg = f"{turret.fire()} (test shot {shots} - over the competition limit)"
                else:
                    shots += 1
                    msg = f"{turret.fire()} (test shot {shots}/{MAX_TEST_SHOTS})"
        except RuntimeError as e:
            msg = f"Error: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="serial port (auto-detected if omitted)")
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: board.json, else 0)")
    ap.add_argument("--no-camera", action="store_true", help="don't open the camera window")
    a = ap.parse_args()

    cap = None
    if not a.no_camera:
        from vision import BOARD_FILE, load_board, open_camera
        index = a.camera if a.camera is not None else (load_board()["camera"] if BOARD_FILE.exists() else 0)
        cap = open_camera(index)
    t = Turret(a.port)
    try:
        curses.wrapper(main, t, cap)
    finally:
        t.close()
        if cap is not None:
            cap.release()
            cv2.destroyAllWindows()
    print(f"Aim points saved in {AIM_FILE}")
