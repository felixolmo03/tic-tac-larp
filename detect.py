"""Classical (no training) board reader: find the tape grid, then decide X / O / empty per cell.

Why not just the fixed corners from calibrate_board.py? The camera rides on the
turret, so every trip back to HOME lands slightly differently, and at 2.4 m a
1-degree error moves the board by several centimeters. So every frame we:

  1. Warp the calibrated board area with PAD pixels of slack on every side.
  2. Find the 2 horizontal + 2 vertical grid lines (long straight runs of tape
     color; X/O pieces are never that long and straight). Cells follow the
     board even when it has drifted.
  3. Per cell, mark "piece" pixels = anything that is not wood-colored and not
     dark (knots, nails, shadows), then look at the biggest blob:
       too small            -> empty
       solid center         -> X   (the two arms cross in the middle)
       enclosed hole        -> O
       otherwise            -> by center fill

All thresholds can be overridden in board.json under "detect" (config only,
so they can be tuned during the competition calibration period).

    python3 detect.py               # live view (moves turret HOME first if the Nano is plugged in)
    python3 detect.py --no-turret
"""

import argparse

import cv2
import numpy as np

from vision import WARP_SIZE, go_home, load_board, open_camera, read

PAD = 90  # extra pixels warped around the calibrated board, so drift doesn't push cells out of view

DEFAULTS = {
    "wood_hue": [5, 35],    # OpenCV hue (0-179) range of the wood
    "wood_min_sat": 45,     # below this saturation a pixel is "white/grey", not wood
    "dark_v": 70,           # pixels darker than this are ignored (knots, nail shadows)
    "tape_hue": [95, 130],  # grid tape hue range
    "tape_min_sat": 50,
    "margin": 0.12,         # fraction trimmed off each cell edge (removes the tape)
    "min_frac": 0.12,       # biggest blob must cover this fraction of the cell to count as a piece
    "x_center": 0.85,       # center fill at or above this = X
    "o_hole": 0.03,         # enclosed hole bigger than this fraction of the cell = O
}


def settings(board):
    return {**DEFAULTS, **board.get("detect", {})}


def warp_padded(frame, corners):
    """Warp so the calibrated board sits at [PAD, PAD + WARP_SIZE], with PAD of slack around it."""
    dst = np.array([[PAD, PAD], [PAD + WARP_SIZE, PAD], [PAD + WARP_SIZE, PAD + WARP_SIZE],
                    [PAD, PAD + WARP_SIZE]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), dst)
    size = WARP_SIZE + 2 * PAD
    return cv2.warpPerspective(frame, m, (size, size))


def masks(img, s):
    """(piece_mask, tape_mask) as uint8 0/255 images."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    wood = (h >= s["wood_hue"][0]) & (h <= s["wood_hue"][1]) & (sat >= s["wood_min_sat"])
    piece = (~wood & (v >= s["dark_v"])).astype(np.uint8) * 255
    piece = cv2.morphologyEx(piece, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # drop specks
    piece = cv2.morphologyEx(piece, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill pinholes
    tape = ((h >= s["tape_hue"][0]) & (h <= s["tape_hue"][1]) & (sat >= s["tape_min_sat"]) & (v >= 40))
    return piece, tape.astype(np.uint8) * 255


def _two_peaks(profile, lo, hi, min_gap):
    """Positions of the two strongest peaks of a 1-D profile in [lo, hi), at least min_gap apart."""
    p = np.convolve(profile, np.ones(9) / 9, mode="same")
    order = np.argsort(p[lo:hi])[::-1] + lo
    if p[order[0]] <= 0:
        return None
    first = order[0]
    second = next((i for i in order if abs(i - first) >= min_gap and p[i] > 0), None)
    return sorted([int(first), int(second)]) if second is not None else None


def find_grid(tape):
    """x of the 2 vertical lines and y of the 2 horizontal lines, or None if not found."""
    h, w = tape.shape
    # Opening with a long thin kernel keeps only long straight runs: the tape lines.
    horiz = cv2.morphologyEx(tape, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(WARP_SIZE * 0.3), 1)))
    vert = cv2.morphologyEx(tape, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(WARP_SIZE * 0.3))))
    gap = int(WARP_SIZE * 0.2)
    ys = _two_peaks(horiz.sum(axis=1).astype(float), int(h * 0.1), int(h * 0.9), gap)
    xs = _two_peaks(vert.sum(axis=0).astype(float), int(w * 0.1), int(w * 0.9), gap)
    if not xs or not ys:
        return None
    # Sanity: lines must be roughly one cell apart (board is 3 equal cells).
    cell = WARP_SIZE / 3
    if not (0.6 * cell < xs[1] - xs[0] < 1.4 * cell and 0.6 * cell < ys[1] - ys[0] < 1.4 * cell):
        return None
    return xs, ys


def cell_boxes(grid, size):
    """9 (x0, y0, x1, y1) boxes, cell 1 first. Outer edges sit one line-spacing beyond the lines."""
    if grid is None:  # fall back to the calibrated position
        third = WARP_SIZE // 3
        xs = ys = [PAD + third, PAD + 2 * third]
    else:
        xs, ys = grid
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    X = [max(0, xs[0] - dx), xs[0], xs[1], min(size, xs[1] + dx)]
    Y = [max(0, ys[0] - dy), ys[0], ys[1], min(size, ys[1] + dy)]
    return [(X[c], Y[r], X[c + 1], Y[r + 1]) for r in range(3) for c in range(3)]


def classify_cell(piece, s):
    """Return ('.', 'x' or 'o', features) for one cell's piece mask."""
    h, w = piece.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(piece)
    if n <= 1:
        return ".", {"frac": 0.0}
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    frac = stats[k, cv2.CC_STAT_AREA] / (h * w)
    if frac < s["min_frac"]:
        return ".", {"frac": round(float(frac), 2)}
    blob = (lab == k).astype(np.uint8) * 255

    # Hole test: an O's inside is an enclosed wood-colored region.
    cnts, hier = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer = max((i for i in range(len(cnts)) if hier[0][i][3] == -1), key=lambda i: cv2.contourArea(cnts[i]))
    holes = [cv2.contourArea(cnts[i]) for i in range(len(cnts)) if hier[0][i][3] == outer]
    hole = max(holes) / (h * w) if holes else 0.0

    # Center test: sample a small disk at the piece's middle (skipping the hanger tab on top).
    x, y, bw, bh = stats[k, :4]
    disk = np.zeros_like(blob)
    cv2.circle(disk, (int(x + bw / 2), int(y + bh * 0.575)), max(3, int(min(bw, bh) * 0.12)), 255, -1)
    center = float((blob[disk > 0] > 0).mean())

    f = {"frac": round(float(frac), 2), "hole": round(float(hole), 3), "center": round(center, 2)}
    if center >= s["x_center"]:
        return "x", f
    if hole > s["o_hole"]:
        return "o", f
    return ("x" if center > 0.5 else "o"), f


def read_board(frame, board):
    """Read a raw camera frame. Returns (labels, info): labels = 9 of '.', 'x', 'o' (cell 1 first)."""
    s = settings(board)
    img = warp_padded(frame, board["corners"])
    piece, tape = masks(img, s)
    grid = find_grid(tape)
    labels, feats, boxes = [], [], cell_boxes(grid, img.shape[0])
    for x0, y0, x1, y1 in boxes:
        mx, my = int((x1 - x0) * s["margin"]), int((y1 - y0) * s["margin"])
        lab, f = classify_cell(piece[y0 + my:y1 - my, x0 + mx:x1 - mx], s)
        labels.append(lab)
        feats.append(f)
    return labels, {"grid_found": grid is not None, "boxes": boxes, "features": feats,
                    "image": img, "piece_mask": piece, "settings": s}


def draw(labels, info, with_mask=True):
    """Debug picture: detected cells and labels, plus (optionally) the piece mask beside it."""
    img = info["image"].copy()
    s = info["settings"]
    color = (0, 255, 0) if info["grid_found"] else (0, 0, 255)
    for n, (x0, y0, x1, y1) in enumerate(info["boxes"]):
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        mx, my = int((x1 - x0) * s["margin"]), int((y1 - y0) * s["margin"])
        cv2.rectangle(img, (x0 + mx, y0 + my), (x1 - mx, y1 - my), (255, 255, 0), 1)
        cv2.putText(img, str(n + 1), (x0 + 5, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if labels[n] != ".":
            cv2.putText(img, labels[n].upper(), ((x0 + x1) // 2 - 15, (y0 + y1) // 2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    if not info["grid_found"]:
        cv2.putText(img, "GRID NOT FOUND - using calibration", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if not with_mask:
        return img
    return cv2.hconcat([img, cv2.cvtColor(info["piece_mask"], cv2.COLOR_GRAY2BGR)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-turret", action="store_true")
    a = ap.parse_args()
    go_home(a.no_turret)
    board = load_board()
    cap = open_camera(board["camera"])
    print("q = quit. Left: detected cells (green = grid found). Right: what counts as 'piece'.")
    while True:
        labels, info = read_board(read(cap), board)
        cv2.imshow("detect", draw(labels, info))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
