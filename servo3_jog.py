"""Move the trigger servo (channel 3) with the arrow keys.

    python3 servo3_jog.py

Keys:
  LEFT / RIGHT   move counterclockwise (lower angle, toward firing) / clockwise (higher angle)
  UP / DOWN      bigger / smaller step per press (1 to 60 degrees)
  c              center (90)
  q              quit
"""

import curses

from turret import Turret

CH = 3
MIN_DEG, MAX_DEG = -30, 210   # furthest the firmware allows (500-2500 us pulse)
STEPS = [1, 2, 5, 10, 15, 20, 30, 45, 60]


def main(scr, t):
    curses.curs_set(0)
    angle, step_i, msg = 100, 3, "Ready."  # start at 100 (same as the trigger's rest)
    t.send(f"S{CH},{angle}")
    while True:
        scr.erase()
        scr.addstr(0, 0, "SERVO 3 (TRIGGER) JOG", curses.A_BOLD)
        scr.addstr(2, 0, f"angle = {angle:4d}    step = {STEPS[step_i]:2d} deg per press")
        scr.addstr(4, 0, "LEFT = counterclockwise (fire)   RIGHT = clockwise")
        scr.addstr(5, 0, "UP / DOWN = bigger / smaller step   c = center   q = quit")
        scr.addstr(7, 0, msg[: curses.COLS - 1])
        scr.refresh()

        k = scr.getch()
        if k == ord("q"):
            return
        if k == curses.KEY_UP:
            step_i = min(step_i + 1, len(STEPS) - 1)
            continue
        if k == curses.KEY_DOWN:
            step_i = max(step_i - 1, 0)
            continue
        if k == curses.KEY_LEFT:
            new = angle - STEPS[step_i]
        elif k == curses.KEY_RIGHT:
            new = angle + STEPS[step_i]
        elif k == ord("c"):
            new = 90
        else:
            continue
        new = max(MIN_DEG, min(MAX_DEG, new))
        msg = "At the firmware limit." if new in (MIN_DEG, MAX_DEG) else ""
        try:
            t.send(f"S{CH},{new}")
            angle = new
        except RuntimeError as e:
            msg = f"Error: {e}"


if __name__ == "__main__":
    turret = Turret()
    try:
        curses.wrapper(main, turret)
    finally:
        turret.close()
