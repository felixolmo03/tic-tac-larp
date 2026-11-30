"""Click the board's 4 outer corners once; saves board.json.

    python3 calibrate_board.py --camera 0          # moves turret to HOME first, if the Nano is plugged in
    python3 calibrate_board.py --camera 0 --no-turret

The camera rides on the turret, so for the real game this must be done at the
HOME pose (saved with key 0 in calibrate_aim.py). Every board read happens at
that same pose. Without the Nano you can still practice, but redo it at HOME.

Anything outside the 4 corners is ignored. The "cells" window shows exactly
what the classifier sees: adjust the margin until no tape or board edge shows.

In the camera window:
  click       add a corner (any order; they're sorted automatically)
  r           clear corners
  o           rotate cell numbering 90 deg (make cell 1 match aim.json's cell 1)
  [ / ]       trim less / more off each cell edge
  s           save and quit
  q           quit without saving
"""

import argparse
import json

import cv2
import numpy as np

from vision import BOARD_FILE, cell_margin, cell_mosaic, cells, draw_grid, go_home, open_camera, order_corners, read, warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="camera index (see python3 vision.py)")
    ap.add_argument("--no-turret", action="store_true", help="don't move the turret to HOME first")
    a = ap.parse_args()

    old = json.loads(BOARD_FILE.read_text()) if BOARD_FILE.exists() else {}
    cam_index = a.camera if a.camera is not None else old.get("camera", 0)
    go_home(a.no_turret)

    cap = open_camera(cam_index)
    calibrate(cap, cam_index)
    cap.release()


def calibrate(cap, cam_index):
    """Click the 4 corners on the live view and save board.json. Returns True if saved.
    Used by this script and by larp.py's calibration step (which already owns the camera)."""
    old = json.loads(BOARD_FILE.read_text()) if BOARD_FILE.exists() else {}
    clicks, rotation, margin = [], 0, cell_margin()
    saved = False

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    cv2.namedWindow("camera")
    cv2.setMouseCallback("camera", on_click)
    print(__doc__)

    while True:
        frame = read(cap)
        view = frame.copy()
        for p in clicks:
            cv2.circle(view, p, 6, (0, 0, 255), -1)
        corners = None
        if len(clicks) == 4:
            corners = np.roll(order_corners(clicks), -rotation, axis=0)
            cv2.polylines(view, [corners.astype(int)], True, (0, 255, 0), 2)
            warped = warp(frame, corners)
            cv2.imshow("warped board (cell numbers)", draw_grid(warped))
            mosaic = cv2.cvtColor(cell_mosaic(cells(warped, margin)), cv2.COLOR_GRAY2BGR)
            cv2.putText(mosaic, f"margin {margin:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("cells the model sees", mosaic)
        cv2.putText(view, f"corners {len(clicks)}/4  r reset  o rotate  [ ] margin {margin:.2f}  s save  q quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("camera", view)

        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            clicks.clear()
        if k == ord("o"):
            rotation = (rotation + 1) % 4
        if k in (ord("["), ord("]")):
            margin = round(min(0.35, max(0.0, margin + (0.02 if k == ord("]") else -0.02))), 2)
        if k == ord("s"):
            if corners is None:
                print("Click all 4 corners first.")
                continue
            h, w = frame.shape[:2]
            # Keep any other settings (e.g. "detect" thresholds) already in board.json.
            BOARD_FILE.write_text(json.dumps({**old, "camera": cam_index, "frame_size": [w, h],
                                              "corners": corners.tolist(), "margin": margin}, indent=2))
            print(f"Saved {BOARD_FILE}")
            saved = True
            break

    cv2.destroyAllWindows()
    return saved


if __name__ == "__main__":
    main()
