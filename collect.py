"""Collect labeled training photos of the board for the X/O/empty classifier.

    python3 collect.py               # moves turret to HOME first (if the Nano is plugged in)
    python3 collect.py --no-turret

In the board window:
  b       BURST: type the layout once, then it photographs every 0.5 s while you
          move a light, cast shadows and nudge/rotate pieces (keep them in their cells)
  SPACE   single photo
  q       quit
Then type the board in the terminal as 9 characters, row by row from cell 1,
using x, o and . (empty):  x.o .x. o..   (spaces are ignored).
Press just ENTER to reuse the previous label.

Fast recipe (each cell ends up as x, o and empty; ~5 minutes total):
  burst 1:  xo. o.x .xo
  burst 2:  o.x .xo xo.
  burst 3:  .xo xo. o.x
  burst 4:  ... ... ...      (empty board)
  burst 5:  any layout with a dart lying in an empty cell

Each photo saves the whole warped board to data/boards/ and a line to
data/labels.csv (file, label, group). Photos from one burst share a group,
so training never tests on near-copies of the photos it trained on.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2

from vision import go_home, draw_grid, load_board, open_camera, read, warp

DATA = Path(__file__).with_name("data")
BOARDS = DATA / "boards"
LABELS = DATA / "labels.csv"
BURST_SHOTS = 20
BURST_EVERY = 0.5  # seconds


def parse_label(text):
    label = text.replace(" ", "").lower().replace("0", "o").replace("_", ".").replace("-", ".")
    if len(label) != 9 or set(label) - set("xo."):
        return None
    return label


def save(shot, label, group, count, quiet=False):
    name = f"{time.strftime('%Y%m%d_%H%M%S')}_{count:04d}.png"
    cv2.imwrite(str(BOARDS / name), shot)
    with open(LABELS, "a", newline="") as f:
        csv.writer(f).writerow([name, label, group])
    if not quiet:
        print(f"Saved {name}: {label[:3]} {label[3:6]} {label[6:]}   ({count + 1} photos)")
    return count + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-turret", action="store_true", help="don't move the turret to HOME first")
    a = ap.parse_args()

    board = load_board()
    go_home(a.no_turret)

    BOARDS.mkdir(parents=True, exist_ok=True)
    count = sum(1 for _ in open(LABELS)) if LABELS.exists() else 0
    cap = open_camera(board["camera"])
    last = None
    print(__doc__)

    while True:
        warped = warp(read(cap), board["corners"])
        cv2.putText(warped, f"{count} saved  b burst  SPACE single  q quit", (8, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("board", draw_grid(warped, list(last.upper().replace(".", " ")) if last else None))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k not in (ord(" "), ord("b")):
            continue
        burst = k == ord("b")

        shot = warp(read(cap), board["corners"])  # fresh frame without the overlay text
        prompt = f"Board (9 of x/o/.){f' [ENTER = {last}]' if last else ''}: "
        raw = input(prompt)
        label = last if (raw.strip() == "" and last) else parse_label(raw)
        if label is None:
            print("Need exactly 9 characters of x, o or . - not saved.")
            continue
        last = label
        group = f"g{time.strftime('%Y%m%d_%H%M%S')}"

        if not burst:
            count = save(shot, label, group, count)
            continue

        print(f"Burst of {BURST_SHOTS} in 3 s: move a light / shadows / nudge pieces. Keep hands off the cells.")
        countdown_end = time.time() + 3
        while time.time() < countdown_end:
            view = warp(read(cap), board["corners"])
            cv2.putText(view, f"starting in {countdown_end - time.time():.1f}", (120, 225),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.imshow("board", view)
            cv2.waitKey(30)
        for i in range(BURST_SHOTS):
            next_shot = time.time() + BURST_EVERY
            shot = warp(read(cap), board["corners"])
            count = save(shot, label, group, count, quiet=True)
            view = shot.copy()
            cv2.putText(view, f"BURST {i + 1}/{BURST_SHOTS}", (130, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.imshow("board", view)
            while time.time() < next_shot:
                read(cap)  # keep the camera buffer fresh so each shot is a new moment
                cv2.waitKey(10)
        print(f"Burst done: {label[:3]} {label[3:6]} {label[6:]}   ({count} photos total)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
