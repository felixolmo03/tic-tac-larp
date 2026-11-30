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

# Color rules, measured on the real competition board (OpenCV HSV: hue 0-179, sat/value 0-255).
# "Chroma" = how far a color is from grey = saturation * value / 255. It separates the
# pieces from the tape much better than saturation alone, because the pieces are both more
# saturated AND brighter:
#   wood    hue 15-30, any saturation (11 when pale under the lights, up to 86)
#   tape    blue hue 104-115, chroma median ~30 (90% below 43)
#   pieces  blue hue ~113 (or green), chroma median ~90; WHITE markers: sat ~9, value ~225
#   dark background: chroma ~10
# So: wood = tan hue; piece = chroma >= 55 and not tan; tape = blue with chroma 14-60.
# Every value can be overridden in board.json under "detect".
DEFAULTS = {
    "wood_hue": [5, 40],    # OpenCV hue range of the wood (any saturation counts as wood)
    "wood_min_v": 80,       # ...as long as it isn't dark
    "dark_v": 70,           # pieces must be at least this bright (ignores knots, nails, shadows)
    "piece_min_chroma": 55, # pieces are vivid; tape, wood and background are not
    "pastel_min_v": 155,    # PASTEL markers (lavender: chroma ~24 but bright, value ~183) - the tape
    "pastel_min_sat": 25,   # is never that bright (~106), wood is excluded by hue
    "white_max_sat": 25,    # WHITE markers: almost no color (sat ~9)...
    "white_min_v": 195,     # ...and very bright (~225). Even wood washed out by the lights
                            # is more saturated (~33) and darker (~183).
    "white_max_b": 135,     # ...and neutral, not yellowish: Lab b* ~129 (128 = neutral);
                            # pale wood / the post stay yellowish (b* ~145)
    "white_above_wood": 18, # inside a square, white = this much brighter than that square's own
                            # wood (median) - so a lamp washing the wood out to near-white
                            # doesn't make the whole square "white"
    "tape_hue": [95, 130],  # grid tape hue range
    "tape_min_chroma": 14,  # above the dark background...
    "tape_max_chroma": 60,  # ...and below the vivid pieces
    "tape_min_v": 55,
    "margin": 0.12,         # fraction trimmed off each cell edge (removes the tape)
    "margin_top": 0.28,     # more off the TOP: markers hang from a hook, their body is lower in
                            # the square, and the top row's upper part can be off the board
    "min_frac": 0.08,       # biggest blob must cover this fraction of the cell to count as a piece
                            # (measured: empty squares < 0.05, a thin X at 3 m ~0.13)
    "x_center": 0.85,       # center fill at or above this = X for sure
    "o_hole": 0.03,         # enclosed hole bigger than this fraction of the cell = O
    "x_center_min": 0.35,   # otherwise: center at least this full = X (arms cross), else O
                            # (measured: X 0.57-1.0 even at 3 m, O 0.0)
    "max_solidity": 0.8,    # a solid blob with no hole is not a marker (glare, a hand):
                            # measured X/O 0.49-0.58, glare 0.95-0.98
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


def color_masks(img, s):
    """wood, piece and tape masks (uint8 0/255) using the color rules above."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, v = hsv[..., 0], hsv[..., 2]
    chroma = hsv[..., 1].astype(np.uint16) * v // 255
    wood = (h >= s["wood_hue"][0]) & (h <= s["wood_hue"][1]) & (v >= s["wood_min_v"])
    lab_b = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 2]
    white = (hsv[..., 1] <= s["white_max_sat"]) & (v >= s["white_min_v"]) & (lab_b <= s["white_max_b"])
    pastel = ~wood & (v >= s["pastel_min_v"]) & (hsv[..., 1] >= s["pastel_min_sat"]) & (chroma >= 18)
    piece = (((~wood & (chroma >= s["piece_min_chroma"])) | pastel | white) & (v >= s["dark_v"])).astype(np.uint8) * 255
    piece = cv2.morphologyEx(piece, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop specks
    piece = cv2.morphologyEx(piece, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # fill pinholes
    tape = ((h >= s["tape_hue"][0]) & (h <= s["tape_hue"][1]) & (chroma >= s["tape_min_chroma"])
            & (chroma <= s["tape_max_chroma"]) & (v >= s["tape_min_v"]))
    # A piece's blurred edge is dull blue too - exactly tape-colored - so it would look like
    # a short extra "grid line" hugging the piece. Drop tape within a few px of any piece.
    halo = cv2.dilate(piece, np.ones((7, 7), np.uint8)) > 0
    tape &= ~halo
    return wood.astype(np.uint8) * 255, piece, tape.astype(np.uint8) * 255


def masks(img, s):
    """(piece_mask, tape_mask) as uint8 0/255 images."""
    _, piece, tape = color_masks(img, s)
    return piece, tape


def _two_peaks(profile, lo, hi, min_gap):
    """Positions of the two strongest peaks of a 1-D profile in [lo, hi), at least min_gap apart."""
    p = np.convolve(profile, np.ones(9) / 9, mode="same")
    order = np.argsort(p[lo:hi])[::-1] + lo
    if p[order[0]] <= 0:
        return None
    first = order[0]
    second = next((i for i in order if abs(i - first) >= min_gap and p[i] > 0), None)
    return sorted([int(first), int(second)]) if second is not None else None


def line_mask(tape):
    """Only the long straight runs of tape color: the grid lines themselves."""
    horiz = cv2.morphologyEx(tape, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(WARP_SIZE * 0.3), 1)))
    vert = cv2.morphologyEx(tape, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(WARP_SIZE * 0.3))))
    return horiz, vert


def find_grid(tape):
    """x of the 2 vertical lines and y of the 2 horizontal lines, or None if not found."""
    h, w = tape.shape
    # Opening with a long thin kernel keeps only long straight runs: the tape lines.
    horiz, vert = line_mask(tape)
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

    # Shape test: markers are thin (X arms, O ring) so they fill about half their outline;
    # a solid blob without a hole is glare, a hand or a shadow - not a marker.
    solidity = stats[k, cv2.CC_STAT_AREA] / max(cv2.contourArea(cv2.convexHull(cnts[outer])), 1.0)
    if solidity > s["max_solidity"] and hole <= s["o_hole"]:
        return ".", {"frac": round(float(frac), 2), "solidity": round(float(solidity), 2), "rejected": "solid blob"}

    # Center test: sample a small disk at the piece's middle (skipping the hanger tab on top).
    x, y, bw, bh = stats[k, :4]
    disk = np.zeros_like(blob)
    cv2.circle(disk, (int(x + bw / 2), int(y + bh * 0.575)), max(3, int(min(bw, bh) * 0.12)), 255, -1)
    center = float((blob[disk > 0] > 0).mean())

    f = {"frac": round(float(frac), 2), "hole": round(float(hole), 3), "center": round(center, 2),
         "solidity": round(float(solidity), 2)}
    if center >= s["x_center"]:
        return "x", f
    if hole > s["o_hole"]:
        return "o", f
    return ("x" if center >= s["x_center_min"] else "o"), f


def _checked_grid(grid):
    """Keep a re-detected line pair only if it's within a quarter square of where the
    corners say it should be (a piece edge can look like a line); else use the nominal one."""
    nominal = [PAD + WARP_SIZE // 3, PAD + 2 * WARP_SIZE // 3]
    if grid is None:
        return None
    tol = 0.25 * WARP_SIZE / 3
    near = lambda v: all(abs(a - b) <= tol for a, b in zip(v, nominal))
    xs, ys = grid
    if not near(xs) and not near(ys):
        return None
    return (xs if near(xs) else nominal), (ys if near(ys) else nominal)


def _white_in_cell(hsv, lab_b, colored, s):
    """White marker pixels in one square: colorless, neutral (not yellowish), and clearly
    brighter than this square's own wood - robust to a lamp washing the wood out."""
    sat, v = hsv[..., 1], hsv[..., 2]
    background = v[colored == 0]
    wood_v = float(np.median(background)) if background.size else 0.0
    white = ((sat <= s["white_max_sat"] + 5) & (lab_b <= s["white_max_b"]) & (v >= 150)
             & (v >= wood_v + s["white_above_wood"]))
    white = cv2.morphologyEx(white.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _margins(x0, y0, x1, y1, s):
    """Pixels trimmed off each cell: (sides, bottom, top)."""
    return (int((x1 - x0) * s["margin"]), int((y1 - y0) * s["margin"]),
            int((y1 - y0) * s.get("margin_top", s["margin"])))


def read_board(frame, board):
    """Read a raw camera frame. Returns (labels, info): labels = 9 of '.', 'x', 'o' (cell 1 first).
    board["corners"] are the board's 4 outer corners in the frame. With board["trusted"]
    (auto-aim: corners come from the tape crossings themselves) the grid counts as found
    even when the re-check in the straightened image isn't needed."""
    s = settings(board)
    img = warp_padded(frame, board["corners"])
    _, colored, tape = color_masks(img, {**s, "white_min_v": 256})   # vivid pieces only
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lab_b = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)[..., 2]
    grid = _checked_grid(find_grid(tape))
    labels, feats, boxes = [], [], cell_boxes(grid, img.shape[0])
    piece = colored.copy()
    for x0, y0, x1, y1 in boxes:
        mx, my, mt = _margins(x0, y0, x1, y1, s)
        ys, xs = slice(y0 + mt, y1 - my), slice(x0 + mx, x1 - mx)
        cell = colored[ys, xs] | _white_in_cell(hsv[ys, xs], lab_b[ys, xs], colored[ys, xs], s)
        piece[ys, xs] = cell
        lab, f = classify_cell(cell, s)
        labels.append(lab)
        feats.append(f)
    return labels, {"grid_found": grid is not None or bool(board.get("trusted")), "boxes": boxes,
                    "features": feats, "image": img, "piece_mask": piece, "settings": s}


def draw(labels, info, with_mask=True):
    """Debug picture: detected cells and labels, plus (optionally) the piece mask beside it."""
    img = info["image"].copy()
    s = info["settings"]
    color = (0, 255, 0) if info["grid_found"] else (0, 0, 255)
    for n, (x0, y0, x1, y1) in enumerate(info["boxes"]):
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        mx, my, mt = _margins(x0, y0, x1, y1, s)
        cv2.rectangle(img, (x0 + mx, y0 + mt), (x1 - mx, y1 - my), (255, 255, 0), 1)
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
