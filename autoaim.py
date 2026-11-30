"""Auto-aim: find the board anywhere in the camera image and steer the turret onto a square.
Works from any distance and angle; the only per-position step is pressing c.

How it works (the math):

1. BOARD FINDING - homography.
   Color masks split the image into wood (tan, any saturation), pieces (strong color) and
   grid tape (dull blue). Only tape near wood counts (real grid lines are surrounded by the
   board). Straight segments (cv2.HoughLinesP) give candidate lines; every 2 horizontal x
   2 vertical candidate is scored (tape along the 4 lines, wood/pieces inside the 9
   squares, no tape on the board's outer edge). The 4 crossings of the winner are the
   corners of the middle square, at (1,1) (2,1) (2,2) (1,2) in "board units"
   (1 unit = 1 square), so cv2.getPerspectiveTransform gives the homography H from board
   units to pixels - every square center at any viewing angle.
   TRACKING: when we know roughly where the board should be (after a turret move),
   the candidate nearest that prediction wins, so the turret never jumps to the board
   in the next lane.

2. DISTANCE - camera pose (cv2.solvePnP, IPPE method for planar targets).
   The middle square is a known 5.5 x 5 in rectangle, so its 4 corners plus the
   camera's focal length give the full 3D position of the board. The focal length is
   stored once in aim.json ("focal_px", default 1000 px) and never changes, so every
   distance is on the same scale. That consistency is all the aim model needs - it is
   fitted and used on that scale - so no tape measure is required (key d optionally
   makes the displayed meters exact; recorded shots are rescaled to match).

3. SERVO SELF-CALIBRATION - image Jacobian.
   J says how many pixels the image moves per degree of pan and tilt. Measured by
   nudging each servo +/- a few degrees (central differences cancel gear backlash),
   always on a frame taken AFTER the move settled (vision.Camera keeps only the newest
   frame - webcams otherwise hand out stale frames), with sanity checks so a bad
   measurement is refused instead of saved.

4. VISUAL SERVOING - uncalibrated IBVS with Broyden updates (Jagersand 1997).
   The camera moves with the barrel, so the dart always lands at the same image point
   (the "sight"). To hit a square: error = sight - square center; turn by J^-1 * error;
   look again; repeat. After every move J is corrected with what the move really did
   (Broyden rank-one update), so even a rough J converges in a few steps.

5. SIGHT VS DISTANCE - ballistics + parallax, fitted to test shots.
   Per image axis: sight(d) = A + B/d + C*d
     A   = fixed angle between camera and barrel
     B/d = parallax: the camera sits a few cm beside the barrel
     C*d = dart drop (gravity: about f*g/(2 v^2) px per meter for dart speed v)
   Fitted by least squares to practice shots, with physics priors so a few shots at
   one distance still extrapolate sensibly. At the competition, one test shot adds a
   fixed correction so the curve passes exactly through that hit.

    python3 autoaim.py            # live tool (keys are printed at start and listed in the README)
"""

import json
import time

import cv2
import numpy as np

import detect
from turret import AIM_FILE
from vision import BOARD_FILE, CameraLost

SQUARE_W_M = 5.5 * 0.0254   # real square width  (5.5 in)
SQUARE_H_M = 5.0 * 0.0254   # real square height (5 in)
DEFAULT_FOCAL = 1000.0      # px; typical 1280-wide webcam until set with a tape measure (key d)
SETTLE_S = 0.25             # after a move: time for the turret to stop shaking
G = 9.81
WIN = "auto-aim"
TOP_WIN = "board (top-down)"


def save(aim):
    AIM_FILE.write_text(json.dumps(aim, indent=2))


# ---------------------------------------------------------------- 1. board finding

def _segments(tape, frame_w, fine=False):
    """Long straight tape-colored segments as (x1, y1, x2, y2) rows.
    coarse (close board): clean up specks first, keep only long segments.
    fine (far board): no cleanup - the tape is only 2-3 px wide - and shorter segments."""
    if fine:
        segs = cv2.HoughLinesP(tape, 1, np.pi / 180, threshold=30,
                               minLineLength=max(20, int(frame_w * 0.025)), maxLineGap=8)
    else:
        clean = cv2.morphologyEx(tape, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        segs = cv2.HoughLinesP(clean, 1, np.pi / 180, threshold=50,
                               minLineLength=max(35, int(frame_w * 0.05)), maxLineGap=12)
    return np.zeros((0, 4)) if segs is None else np.asarray(segs).reshape(-1, 4).astype(float)


def _candidate_lines(segs, horizontal, w, h, keep=8):
    """Group segments into straight lines; return the `keep` strongest as (point, direction).
    Segments whose lines pass within a few px of each other (e.g. the two edges of one
    thick tape strip) are merged into one line."""
    if len(segs) == 0:
        return []
    mid = w / 2 if horizontal else h / 2
    rows = []
    for x1, y1, x2, y2 in segs:
        length = np.hypot(x2 - x1, y2 - y1)
        if horizontal:
            pos = y1 + (y2 - y1) * (mid - x1) / (x2 - x1) if x2 != x1 else None
        else:
            pos = x1 + (x2 - x1) * (mid - y1) / (y2 - y1) if y2 != y1 else None
        if pos is not None:
            rows.append((pos, length, x1, y1, x2, y2))
    if not rows:
        return []
    rows.sort()
    gap = max(6, (h if horizontal else w) * 0.012)
    clusters, cur = [], rows[:1]
    for r in rows[1:]:
        if r[0] - cur[-1][0] <= gap:
            cur.append(r)
        else:
            clusters.append(cur)
            cur = [r]
    clusters.append(cur)
    clusters.sort(key=lambda c: -sum(r[1] for r in c))
    lines = []
    for c in clusters[:keep]:
        pts = np.array([[r[2], r[3]] for r in c] + [[r[4], r[5]] for r in c], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(((x0, y0), (vx, vy)))
    return lines


def _intersect(l1, l2):
    (x1, y1), (dx1, dy1) = l1
    (x2, y2), (dx2, dy2) = l2
    a = np.array([[dx1, -dx2], [dy1, -dy2]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    t, _ = np.linalg.solve(a, [x2 - x1, y2 - y1])
    return np.array([x1 + t * dx1, y1 + t * dy1])


class BoardView:
    """Where the board is in one camera frame."""

    def __init__(self, H, inner):
        self.H = H            # board units (1 unit = 1 square) -> image pixels
        self.inner = inner    # the 4 tape crossings in pixels (TL, TR, BR, BL of the middle square)

    def project(self, pts):
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def unproject(self, px):
        """Image pixel -> board units (on the board's plane)."""
        pts = np.asarray(px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.linalg.inv(self.H)).reshape(-1, 2)

    def cell_center(self, cell):
        r, c = divmod(cell - 1, 3)
        return self.project([[c + 0.5, r + 0.5]])[0]

    def outer_corners(self):
        return self.project([[0, 0], [3, 0], [3, 3], [0, 3]])

    def center(self):
        return self.project([[1.5, 1.5]])[0]

    def square_height_px(self):
        """Height of the middle square in pixels (average of its left and right sides)."""
        tl, tr, br, bl = self.inner
        return float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2)

    def distance_m(self, f_px, frame_shape):
        """Camera-to-board-center distance (m) from the full 3D pose (cv2.solvePnP), which
        stays right when the board is seen at an angle. Falls back to d = f * size / pixels."""
        h, w = frame_shape[:2]
        K = np.array([[f_px, 0, w / 2], [0, f_px, h / 2], [0, 0, 1]], dtype=np.float64)
        obj = np.array([[SQUARE_W_M, SQUARE_H_M, 0], [2 * SQUARE_W_M, SQUARE_H_M, 0],
                        [2 * SQUARE_W_M, 2 * SQUARE_H_M, 0], [SQUARE_W_M, 2 * SQUARE_H_M, 0]])
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, self.inner.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            ok = False
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            center = R @ np.array([1.5 * SQUARE_W_M, 1.5 * SQUARE_H_M, 0]) + tvec.ravel()
            return float(np.linalg.norm(center))
        return f_px * SQUARE_H_M / self.square_height_px()


# Sample points in board units used to score a candidate grid.
_T = np.linspace(0.15, 2.85, 19)
_LINE_SAMPLES = np.array([[t, k] for k in (1, 2) for t in _T] + [[k, t] for k in (1, 2) for t in _T], np.float32)
_EDGE_SAMPLES = np.array([[t, k] for k in (0.04, 2.96) for t in _T] + [[k, t] for k in (0.04, 2.96) for t in _T],
                         np.float32)
_CELL_SAMPLES = np.array([[c + dx, r + dy] for r in range(3) for c in range(3)
                          for dx in (0.25, 0.5, 0.75) for dy in (0.25, 0.5, 0.75)], np.float32)
_SRC = np.array([[1, 1], [2, 1], [2, 2], [1, 2]], dtype=np.float32)


class _Masks:
    """The frame's color masks, plus dilated copies of the tape mask (made once per frame)
    so 'is there tape within r px of this point?' is a single array lookup."""

    def __init__(self, wood, piece, tape):
        self.board_like = (wood > 0) | (piece > 0)
        self.tape = tape
        self._dil = {}

    def tape_near(self, r):
        if r not in self._dil:
            self._dil[r] = cv2.dilate(self.tape, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        return self._dil[r]


def _lookup(mask, px, w, h):
    """mask value at each point (False outside the image), plus the inside flags."""
    inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    out = np.zeros(len(px), bool)
    out[inside] = mask[px[inside, 1], px[inside, 0]]
    return out, inside


_SHARP_T = np.linspace(0.1, 2.9, 57)
_SHARP_SAMPLES = np.array([[t, k] for k in (1, 2) for t in _SHARP_T] + [[k, t] for k in (1, 2) for t in _SHARP_T],
                          np.float32)


def _sharpness(view, m, w, h):
    """Fraction of points EXACTLY on the 4 grid lines (within 1 px) that are tape."""
    hit, inside = _lookup(m.tape_near(1), view.project(_SHARP_SAMPLES).round().astype(int), w, h)
    return float(hit[inside].mean()) if inside.any() else 0.0


def _score(view, m, w, h):
    """How much a candidate looks like the real board, 0-1:
         grid lines   - points along the 4 inner lines are tape
         squares      - points inside the 9 squares are wood or piece (not background/tape)
         outer edge   - the board's outer edge is NOT tape (rules out grids shifted by a square)"""
    rad = int(max(2, min(6, 0.05 * view.square_height_px())))
    lp = view.project(_LINE_SAMPLES).round().astype(int)
    line, inside = _lookup(m.tape_near(rad), lp, w, h)
    if inside.mean() < 0.7:         # most of the board must be in the picture
        return 0.0
    cp = view.project(_CELL_SAMPLES).round().astype(int)
    cell, cin = _lookup(m.board_like, cp, w, h)
    cells = cell[cin].mean() * cin.mean() if cin.any() else 0.0
    ep = view.project(_EDGE_SAMPLES).round().astype(int)
    edge, ein = _lookup(m.tape_near(1), ep, w, h)
    edge_tape = edge[ein].mean() if ein.any() else 0.0
    # Pieces hanging over a line hide some tape: 80% coverage already counts as perfect.
    return min(1.0, line[inside].mean() / 0.8) * min(1.0, cells / 0.85) * (1.0 - edge_tape)


_REF_T = np.linspace(0.2, 2.8, 27)          # sample positions along each grid line (board units)
# ...but not where the line crosses the other direction's tape: there the sideways search
# would find tape everywhere and just echo the current guess back.
_REF_T = _REF_T[(np.abs(_REF_T - 1) > 0.2) & (np.abs(_REF_T - 2) > 0.2)]
_REF_OFF = np.linspace(-0.3, 0.3, 31)       # sideways search range (board units)


def _nearest_run_center(row):
    """Center (board units) of the run of tape pixels closest to the expected line position
    (offset 0) - so other blue things nearby (a hand, a piece edge) don't pull the line.
    Runs wider than a quarter square aren't a tape line; returns None if there's no good run."""
    idx = np.flatnonzero(row)
    runs = [r for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            if _REF_OFF[r[-1]] - _REF_OFF[r[0]] <= 0.25]
    if not runs:
        return None
    return min((_REF_OFF[r].mean() for r in runs), key=abs)


def _refine(view, tape, w, h, iters=2):
    """Snap the 4 grid lines onto the tape. At 27 points along each line, look sideways
    (+/-0.3 square) for tape and take the middle of the tape run; fit a straight line
    through those points (robust Huber fit); intersect the 4 lines again. Fixes a line
    that was picked slightly wrong (e.g. a piece hanging over it broke up the segments)
    and makes the corners more precise."""
    for _ in range(iters):
        lines = []
        for horizontal, k in ((True, 1), (True, 2), (False, 1), (False, 2)):
            if horizontal:
                grid = np.array([[t, k + o] for t in _REF_T for o in _REF_OFF], np.float32)
            else:
                grid = np.array([[k + o, t] for t in _REF_T for o in _REF_OFF], np.float32)
            px = view.project(grid).round().astype(int)
            hit, _ = _lookup(tape > 0, px, w, h)
            hit = hit.reshape(len(_REF_T), len(_REF_OFF))
            pts = []
            for i, row in enumerate(hit):
                o = _nearest_run_center(row) if row.any() else None
                if o is not None:
                    pts.append([_REF_T[i], k + o] if horizontal else [k + o, _REF_T[i]])
            if len(pts) < 8:
                return view            # not enough tape to trust a refit; keep as is
            img = view.project(np.array(pts, np.float32))
            vx, vy, x0, y0 = cv2.fitLine(img.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append(((x0, y0), (vx, vy)))
        top, bot, left, right = lines
        pts = [_intersect(top, left), _intersect(top, right), _intersect(bot, right), _intersect(bot, left)]
        if any(p is None for p in pts):
            return view
        inner = np.array(pts, dtype=np.float32)
        view = BoardView(cv2.getPerspectiveTransform(_SRC, inner), inner)
    return view


def find_board(frame, s=None, return_score=False, near=None, max_jump=None):
    """Find the board in an upright camera frame. Returns a BoardView, or None.

    near: where the board's center is expected (pixels). Then the candidate nearest that
          point wins (tracking) and nothing farther than max_jump px counts - so after a
          turret move we keep the SAME board even if another one is in view.
    Without near: the best-scoring board nearest the image center (the one you aimed at)."""
    s = s or detect.settings(_board_cfg())
    h, w = frame.shape[:2]
    wood, piece, tape = detect.color_masks(frame, s)
    k = max(9, int(w * 0.02)) | 1
    tape = tape & cv2.dilate(wood, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))  # tape near wood only
    m = _Masks(wood, piece, tape)

    cands = []
    for fine in (False, True):
        segs = _segments(tape, w, fine)
        if len(segs) < 4:
            continue
        ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
        hls = _candidate_lines(segs[(ang < 35) | (ang > 145)], True, w, h)
        vls = _candidate_lines(segs[(ang > 55) & (ang < 125)], False, w, h)
        for a in range(len(hls)):
            for b in range(a + 1, len(hls)):
                for c in range(len(vls)):
                    for d in range(c + 1, len(vls)):
                        pts = [_intersect(hls[a], vls[c]), _intersect(hls[a], vls[d]),
                               _intersect(hls[b], vls[d]), _intersect(hls[b], vls[c])]
                        if any(p is None for p in pts):
                            continue
                        quad = np.array(pts, dtype=np.float32)
                        quad = quad[np.argsort(quad[:, 1])]  # order: TL, TR, BR, BL
                        top, bot = quad[:2][np.argsort(quad[:2, 0])], quad[2:][np.argsort(quad[2:, 0])[::-1]]
                        inner = np.vstack([top, bot]).astype(np.float32)
                        sides = [np.linalg.norm(inner[i] - inner[(i + 1) % 4]) for i in range(4)]
                        if min(sides) < max(12, w * 0.012) or max(sides) > 2.5 * min(sides):
                            continue
                        if cv2.contourArea(inner) < 0.5 * min(sides) ** 2:
                            continue
                        view = BoardView(cv2.getPerspectiveTransform(_SRC, inner), inner)
                        sc = _score(view, m, w, h)
                        if sc > 0.3:
                            cands.append((sc, view))
    if not cands:
        return (None, 0.0) if return_score else None
    # Snap the best few candidates onto the tape. A refined grid is kept when its lines sit
    # more exactly on tape (_sharpness) and it's still about as board-like overall - the
    # coarse score alone can't see a few px of tilt, which the outer squares magnify.
    cands.sort(key=lambda c: -c[0])
    for i in range(min(6, len(cands))):
        refined = _refine(cands[i][1], tape, w, h)
        sides = [np.linalg.norm(refined.inner[j] - refined.inner[(j + 1) % 4]) for j in range(4)]
        if min(sides) > 8 and max(sides) < 2.5 * min(sides):
            sc = _score(refined, m, w, h)
            if sc >= 0.92 * cands[i][0] and _sharpness(refined, m, w, h) >= _sharpness(cands[i][1], m, w, h):
                cands[i] = (max(sc, cands[i][0]), refined)
    # One entry per physical board: candidates within ~2 squares of a better one are
    # versions of the same board.
    cands.sort(key=lambda c: -c[0])
    boards = []
    for sc, view in cands:
        if all(np.linalg.norm(view.center() - b.center()) > 2 * b.square_height_px() for _, b in boards):
            boards.append((sc, view))
    best = boards[0][0]
    if near is not None:
        near = np.asarray(near, dtype=float)
        sc, view = min([b for b in boards if b[0] >= 0.6 * best], key=lambda b: np.linalg.norm(b[1].center() - near))
        limit = max_jump if max_jump is not None else max(60.0, 2.25 * view.square_height_px())
        ok = sc >= 0.45 and np.linalg.norm(view.center() - near) <= limit
    else:
        centre = np.array([w / 2, h / 2])
        sc, view = min([b for b in boards if b[0] >= 0.85 * best], key=lambda b: np.linalg.norm(b[1].center() - centre))
        ok = sc >= 0.45
    if return_score:
        return (view if ok else None), sc
    return view if ok else None


def _board_cfg():
    """Detection settings live in board.json (if it exists); auto mode needs nothing else from it."""
    try:
        return json.loads(BOARD_FILE.read_text())
    except Exception:
        return {}


def read_board(frame, view):
    """X/O/empty for all 9 squares, reusing detect.py with the auto-found corners."""
    cfg = {**_board_cfg(), "corners": view.outer_corners().tolist(), "trusted": True}
    return detect.read_board(frame, cfg)


# ---------------------------------------------------------------- 2. distance

def focal(aim):
    """Focal length in px - stored once in aim.json so every distance is on the same scale."""
    return float(aim.get("focal_px", DEFAULT_FOCAL))


def distance(aim, view, frame_shape):
    """Camera-to-board distance in meters."""
    return view.distance_m(focal(aim), frame_shape)


def set_true_distance(aim, view, frame_shape, true_m):
    """Set the focal length so the computed distance matches a tape-measured one.
    Distance from the pose scales with f, so a few rescaling steps converge. Practice
    shots already recorded are rescaled the same way, so they stay consistent."""
    f_old = focal(aim)
    f = f_old
    for _ in range(6):
        f *= true_m / view.distance_m(f, frame_shape)
    for shot in aim.get("sight_shots", []):
        shot[0] = round(shot[0] * f / f_old, 3)
    aim["focal_px"] = round(float(f), 1)
    save(aim)
    return aim["focal_px"]


# ---------------------------------------------------------------- 3. servo self-calibration

def _move(turret, q):
    """Move to (pan, tilt); returns the time the firmware reported the move finished."""
    turret.move(float(q[0]), float(q[1]))
    return time.time()


def _step(turret):
    """Smallest real servo step: 0.5 deg with firmware v2, 1 deg with older firmware."""
    return float(getattr(turret, "step", 1.0))


def look(cam, t_moved, near=None, max_jump=None, settle=SETTLE_S, tries=3):
    """(frame, view) from a frame taken after a move (finished at t_moved) settled.
    A few fresh frames are tried in case a hand or motion blur hides the board."""
    frame = cam.after(t_moved, settle)
    for _ in range(tries):
        view = find_board(frame, near=near, max_jump=max_jump)
        if view is not None:
            return frame, view
        frame = cam.get(newer_than=time.time())
    return frame, None


def _plausible(J):
    """A sane image Jacobian: each servo moves the image 3-80 px per degree, the two
    directions aren't parallel."""
    norms = np.linalg.norm(J, axis=0)
    if not np.all((norms >= 3) & (norms <= 80)):
        return False
    cos = abs(J[:, 0] @ J[:, 1]) / (norms[0] * norms[1])
    return cos < 0.6


def measure_jacobian(turret, cam, delta=5, log=print):
    """Nudge pan and tilt by +/-delta degrees and watch the board move.
    Returns J (2x2): image shift in px = J @ [d_pan, d_tilt] (degrees)."""
    q0 = np.array(turret.pose(), dtype=float)
    _, v0 = look(cam, time.time(), settle=0.05)
    if v0 is None:
        raise RuntimeError("Board not in view - steer with the arrow keys until it is, then press c.")
    c0 = v0.center()
    jump = max(2.25 * v0.square_height_px(), delta * 40)
    cols = []
    for axis, name in ((0, "pan"), (1, "tilt")):
        shift = {}
        for sign in (1, -1):
            q = q0.copy()
            q[axis] += sign * delta
            _, v = look(cam, _move(turret, q), near=c0, max_jump=jump)
            shift[sign] = None if v is None else v.center() - c0
        _move(turret, q0)
        sp, sm = shift[1], shift[-1]
        if sp is not None and sm is not None:
            col = (sp - sm) / (2 * delta)   # central difference: backlash cancels out
            ratio = np.linalg.norm(sp) / max(np.linalg.norm(sm), 1e-6)
            if sp @ sm > 0 or not 0.4 < ratio < 2.5:
                raise RuntimeError(f"{name} nudges were inconsistent (+{delta}: {sp.round()}, -{delta}: {sm.round()} px). "
                                   "Is the turret mount loose, or did something move in front of the camera?")
        elif sp is not None:
            col = sp / delta
        elif sm is not None:
            col = -sm / delta
        else:
            raise RuntimeError(f"Lost the board when nudging {name}. Center it in the camera view and press c again.")
        log(f"  {name}: 1 degree moves the image {np.linalg.norm(col):.1f} px  {col.round(1)}")
        cols.append(col)
    J = np.array(cols).T  # columns: effect of 1 degree of pan, 1 degree of tilt
    if not _plausible(J):
        raise RuntimeError(f"Servo measurement doesn't make sense (J={J.round(1).tolist()}). "
                           "Check the servos actually move, then press c again.")
    return J


# ---------------------------------------------------------------- 4. visual servoing

def _measure(cam, t_moved, near, point_fn, goal_fn, frames=3):
    """Median over a few fresh frames of (goal - point), the board view, and the frame.
    Averaging matters: a few px of detection wobble on the middle square becomes 2-3x
    larger on the corner squares, whose centers are projected out from it."""
    errs, last = [], (None, None)
    newer = t_moved
    for i in range(frames):
        frame, view = look(cam, newer, near=near, settle=SETTLE_S if i == 0 else 0.0)
        if view is None:
            continue
        errs.append(goal_fn(view, frame) - point_fn(view))
        last = (frame, view)
        near = view.center()
        newer = time.time()
    if not errs:
        return None, None, None
    return np.median(np.array(errs), axis=0), last[1], last[0]


def steer(turret, cam, J, point_fn, goal_fn, near=None, tol_px=None, max_iter=8, log=None):
    """Turn until point_fn(view) sits on goal_fn(view, frame).
    Returns (final error px, updated J, closed_loop) - closed_loop False means the board
    left the picture on the last step and the final move was made from the estimate.

    Each step: turn by J^-1 * error, then look again (median of 3 fresh frames). The
    Broyden rank-one update corrects J with what the move really did (uncalibrated visual
    servoing, Jagersand 1997), so a rough J still converges."""
    J = np.array(J, dtype=float)
    q = np.array(turret.pose(), dtype=float)
    step = _step(turret)
    err, v, frame = _measure(cam, time.time() - SETTLE_S, near, point_fn, goal_fn)
    if v is None:
        raise RuntimeError("Board not visible - can't aim.")
    best = None
    for _ in range(max_iter):
        en = float(np.linalg.norm(err))
        tol = tol_px if tol_px is not None else max(0.08 * v.square_height_px(),
                                                    0.5 * step * float(np.min(np.linalg.norm(J, axis=0))))
        if best is None or en < best[0]:
            best = (en, q.copy(), v.center())
        if en <= tol:
            return en, J, True
        dq = np.clip(np.linalg.solve(J, err), -15, 15)
        q_new = np.round((q + dq) / step) * step
        if np.all(q_new == q):
            # Less than one servo step to go: take a single step on the axis that needs it
            # most if that's at least a third of a step; otherwise this is as close as it gets.
            axis = int(np.argmax(np.abs(dq)))
            if abs(dq[axis]) < 0.35 * step:
                return en, J, True
            q_new = q.copy()
            q_new[axis] += np.sign(dq[axis]) * step
        predicted = v.center() + J @ (q_new - q)
        err2, v2, frame2 = _measure(cam, _move(turret, q_new), predicted, point_fn, goal_fn)
        if v2 is None:
            # The board left the picture (e.g. a corner square needed a big turn): this
            # move was computed from a good view, so report the predicted remaining error.
            return float(np.linalg.norm(err - J @ (q_new - q))), J, False
        dqa = q_new - q
        if np.linalg.norm(dqa) >= 2.0:
            # Broyden update - only from moves of 2+ degrees: on smaller moves a couple of
            # pixels of detection noise would look like a big Jacobian error.
            ds = v2.center() - v.center()
            J_new = J + 0.7 * np.outer(ds - J @ dqa, dqa) / (dqa @ dqa)
            if _plausible(J_new):
                J = J_new
        if log:
            log(f"    step: error {en:.0f}px -> moved {dqa.astype(int).tolist()}")
        q, v, frame, err = q_new, v2, frame2, err2
    # Out of iterations: end on the best pose seen.
    en = float(np.linalg.norm(err))
    if best[0] + 2 < en:
        err3, v3, _ = _measure(cam, _move(turret, best[1]), best[2], point_fn, goal_fn)
        if v3 is not None:
            en = float(np.linalg.norm(err3))
    return en, J, True


def center_board(turret, cam, J, near=None):
    """Point the camera so the board sits in the middle of the image."""
    return steer(turret, cam, J, lambda v: v.center(),
                 lambda v, f: np.array([f.shape[1] / 2, f.shape[0] / 2]), near=near, tol_px=40)


def aim_cell(turret, cam, J, aim, cell, near=None, log=None):
    """Turn until square `cell` sits under the gun sight (corrected for distance).
    Returns (error px, updated J, closed_loop)."""
    return steer(turret, cam, J, lambda v: v.cell_center(cell),
                 lambda v, fr: sight_px(aim, distance(aim, v, fr.shape), fr.shape), near=near, log=log)


def search_board(turret, cam, start=None, pan_span=75, step=10, tilt_offsets=(0, -8, 8, -16, 16)):
    """Sweep for the board, nearest-first: from `start` (pan, tilt) - default the current
    pose - pan left and right in growing steps, then the same a little lower and higher.
    The first board seen is taken as ours (the one most nearly straight ahead).
    Returns True if found (the turret is left pointing at it)."""
    pan0, tilt0 = start if start is not None else turret.pose()
    pans = [pan0] + [pan0 + sign * k for k in range(step, pan_span + 1, step) for sign in (1, -1)]
    for dt in tilt_offsets:
        for p in pans:
            if 0 <= p <= 180 and 20 <= tilt0 + dt <= 160:
                if look(cam, _move(turret, (p, tilt0 + dt)), tries=2)[1] is not None:
                    return True
    _move(turret, (pan0, tilt0))
    return False


def auto_calibrate(turret, cam, aim, log=print, search_from=None):
    """Find the board (searching from `search_from` (pan, tilt) or the current pose if it isn't
    in view), measure the servos, and save HOME. Only re-centers if the board is near the
    image edge. Needs no keys - used automatically at the start of a match."""
    if search_from is not None:
        _move(turret, search_from)
    _, v = look(cam, time.time(), settle=0.05)
    if v is None:
        log("Board not in view - searching...")
        if not search_board(turret, cam):
            raise RuntimeError("Couldn't find the board.")
    J = None
    for delta in (5, 4):
        try:
            J = measure_jacobian(turret, cam, delta=delta, log=log)
            break
        except RuntimeError as e:
            log(f"Servo measurement refused ({e}).")
    if J is None:
        if "jacobian" not in aim:
            raise RuntimeError("Couldn't measure the servos and no earlier measurement is saved.")
        J = np.array(aim["jacobian"])
        log("Using the servo measurement saved from practice (aiming corrects it as it goes).")
    frame, v = look(cam, time.time(), settle=0.05)
    h, w = frame.shape[:2]
    if v is None or not (0.2 * w < v.center()[0] < 0.8 * w and 0.2 * h < v.center()[1] < 0.8 * h):
        _, J, _ = center_board(turret, cam, J, near=None if v is None else v.center())
        frame, v = look(cam, time.time(), settle=0.05)
    if v is None:
        raise RuntimeError("Lost the board after calibrating - press c again.")
    aim["jacobian"] = J.round(3).tolist()
    aim["home"] = list(turret.pose())
    aim["home_board_px"] = v.center().round(1).tolist()
    aim.setdefault("focal_px", DEFAULT_FOCAL)
    save(aim)
    log(f"Calibrated. HOME={aim['home']}  distance {distance(aim, v, frame.shape):.2f} m")
    return J


# ---------------------------------------------------------------- 5. sight vs distance

def _sight_coefs(aim, frame_shape):
    """Per axis (x, y): coefficients (A, B, C) of sight(d) = A + B/d + C*d, fitted to the
    practice shots by least squares with physics priors:
        B ~ 0 +/- 0.12 f   (camera within ~12 cm of the barrel)
        C ~ f g / (2 v^2)  vertically (dart drop at speed v), 0 sideways
    so one or two shots at a single distance still extrapolate sensibly, and more shots
    at different distances let the data take over."""
    f = focal(aim)
    v = float(aim.get("dart_speed_mps", 18.0))
    h, w = frame_shape[:2]
    shots = np.array(aim.get("sight_shots", []), dtype=float).reshape(-1, 3)
    shot_sigma = 25.0                      # px: dart scatter + clicking
    priors = {0: (0.0, 0.02 * f), 1: (f * G / (2 * v * v), 0.02 * f)}   # (C0, sigma_C) per axis
    # Parallax prior: where the barrel sits relative to the camera lens, measured with a ruler
    # in cm as [right, below] in the upright camera picture (aim.json "barrel_offset_cm").
    # The dart travels parallel to the camera's view but offset, so it appears f*offset/d
    # pixels away from the camera's line of sight - known offset = known B.
    if "barrel_offset_cm" in aim:
        b0 = f * np.array(aim["barrel_offset_cm"], dtype=float) / 100.0
        b_sigma = 0.02 * f                 # ruler measurement good to ~2 cm
    else:
        b0, b_sigma = np.zeros(2), 0.12 * f  # unknown: within ~12 cm
    default_a = aim.get("impact_px", [w / 2, h / 2])
    coefs = []
    for axis in (0, 1):
        c0, sc = priors[axis]
        rows = [[1 / shot_sigma, 1 / (d * shot_sigma), d / shot_sigma] for d in shots[:, 0]]
        rhs = [y / shot_sigma for y in shots[:, 1 + axis]]
        rows += [[0, 1 / b_sigma, 0], [0, 0, 1 / sc], [1 / 1e4, 0, 0]]   # priors on B, C, (weak) A
        rhs += [b0[axis] / b_sigma, c0 / sc, default_a[axis] / 1e4]
        if len(shots) == 0:   # no shots: A from the old click / image center, priors for the rest
            coefs.append(np.array([default_a[axis] - b0[axis] - c0, b0[axis], c0]))
            continue
        coef, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        coefs.append(coef)
    return coefs


def _practice_sight(aim, d, frame_shape):
    cx, cy = _sight_coefs(aim, frame_shape)
    basis = np.array([1.0, 1.0 / d, d])
    return np.array([cx @ basis, cy @ basis])


def sight_px(aim, d, frame_shape):
    """Where the dart lands in the image at distance d (m): practice fit + competition correction."""
    return _practice_sight(aim, d, frame_shape) + np.array(aim.get("sight_correction", [0, 0]), dtype=float)


def sight_fit_rms(aim, frame_shape):
    """How well the fit matches the practice shots (px, RMS) - big = inconsistent clicks or a loose mount."""
    shots = aim.get("sight_shots", [])
    if not shots:
        return None
    res = [np.linalg.norm(_practice_sight(aim, d, frame_shape) - [x, y]) for d, x, y in shots]
    return float(np.sqrt(np.mean(np.square(res))))


def record_shot(aim, d, x, y):
    """PRACTICE: a test shot at distance d landed at image pixel (x, y): add it to the sight fit."""
    aim.setdefault("sight_shots", []).append([round(float(d), 3), int(round(x)), int(round(y))])
    save(aim)


def set_correction(aim, d, x, y, frame_shape):
    """COMPETITION: a test shot here landed at (x, y). Shift the whole sight so the
    practice curve passes exactly through it (replaces any earlier correction)."""
    pred = _practice_sight(aim, d, frame_shape)
    aim["sight_correction"] = [round(float(x - pred[0]), 1), round(float(y - pred[1]), 1)]
    save(aim)


# ---------------------------------------------------------------- live tool

def debug_view(frame):
    """What the board finder sees: wood (brown), tape (grey), pieces (red), and the straight
    tape segments (green = near-horizontal, orange = near-vertical)."""
    wood, piece, tape = detect.color_masks(frame, detect.settings(_board_cfg()))
    img = np.zeros_like(frame)
    img[wood > 0] = (40, 80, 110)
    img[tape > 0] = (160, 160, 160)
    img[piece > 0] = (0, 0, 200)
    segs = _segments(tape, frame.shape[1])
    for x1, y1, x2, y2 in segs.astype(int):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        color = (0, 255, 0) if (ang < 40 or ang > 140) else (255, 128, 0) if 50 < ang < 130 else (0, 0, 255)
        cv2.line(img, (x1, y1), (x2, y2), color, 3)
    cv2.putText(img, f"BOARD NOT FOUND - {len(segs)} line segments (press s to save this frame)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return img


def draw_view(frame, view, aim, labels=None, status=""):
    img = frame.copy()
    if view is not None:
        cv2.polylines(img, [view.outer_corners().astype(int)], True, (0, 255, 0), 2)
        cv2.polylines(img, [view.inner.astype(int)], True, (0, 200, 255), 1)
        for c in range(1, 10):
            x, y = view.cell_center(c)
            filled = labels and labels[c - 1] != "."
            cv2.putText(img, labels[c - 1].upper() if filled else str(c), (int(x) - 10, int(y) + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if filled else (0, 255, 0), 2)
        d = distance(aim, view, frame.shape)
        sx, sy = sight_px(aim, d, frame.shape).astype(int)
        cv2.circle(img, (sx, sy), 16, (255, 0, 255), 2)
        cv2.circle(img, (sx, sy), 3, (255, 0, 255), -1)
        status = f"{d:.2f} m   " + status
    cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, status, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def replay(frames, t_fire, steady_view, clicks):
    """Step through the frames recorded during a test shot; the user clicks where the dart
    HIT. Returns that point in the STEADY camera view (or None if skipped).
    The click is mapped through the board: click -> board units (this frame's H) -> pixel
    in the steady view. So it stays right even if firing shook the camera."""
    if not frames:
        return None
    times = [t for t, _ in frames]
    i = int(np.searchsorted(times, t_fire + 0.2))
    i = min(max(i, 0), len(frames) - 1)
    views = {}
    clicks.clear()
    while True:
        t, fr = frames[i]
        if i not in views:
            views[i] = find_board(fr, near=steady_view.center() if steady_view is not None else None,
                                  max_jump=200)
        img = fr.copy()
        if views[i] is not None:
            cv2.polylines(img, [views[i].outer_corners().astype(int)], True, (0, 255, 0), 1)
        cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, f"REPLAY {i + 1}/{len(frames)}  +{t - t_fire:.2f}s   , . or arrows = step   "
                         f"CLICK where the dart HIT   ESC = skip", (8, img.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WIN, img)
        k = cv2.waitKeyEx(30)
        if clicks:
            x, y = clicks.pop()
            if views[i] is not None and steady_view is not None:
                board_pt = views[i].unproject([[x, y]])
                return steady_view.project(board_pt)[0]
            return np.array([x, y], dtype=float)
        if k in (27, ord("q")):
            return None
        if k in (ord(","), 63234, 65361, 2):
            i = max(0, i - 1)
        elif k in (ord("."), 63235, 65363, 3):
            i = min(len(frames) - 1, i + 1)


def main():
    from turret import Turret
    from vision import Camera

    cam = Camera(_board_cfg().get("camera", 0))
    t = Turret()
    aim = t.aim
    J = np.array(aim["jacobian"]) if "jacobian" in aim else None
    armed, status = False, "arrows: get the board in view, then c"
    mode = {"competition": False}
    jog_step = 5
    clicks = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_click)
    print("""
STEP 1  arrow keys (or i j k l; +/- = step size) until the board is in view - X/O shows right away
STEP 2  c   = calibrate (measures the servos; HOME = this framing)
SHOOT   5 a f  = aim at square 5, arm, fire. A replay opens: step with , and . (or arrows),
               CLICK where the dart HIT (ESC = skip). Each click improves the aim model.
               Shoot at several distances. No measuring needed: distances only have to be
               consistent (same stored focal length), not exact meters.
OTHER   1-9 aim | h HOME | m practice/competition click mode | u undo last shot
        o = barrel offset from the lens in cm (optional ruler measurement)
        d = optional: type a tape-measured distance so the display shows true meters
        x clear practice shots | r reset competition correction | s save frame | q quit
Keys go to the camera window.""")
    view = None
    try:
        while True:
            frame = cam.get()
            view = find_board(frame, near=view.center() if view is not None else None, max_jump=300) \
                or find_board(frame)
            labels, info = read_board(frame, view) if view is not None else (None, None)
            if info is not None:
                cv2.imshow(TOP_WIN, detect.draw(labels, info))
            else:
                dbg = debug_view(frame)
                cv2.imshow(TOP_WIN, cv2.resize(dbg, (960, int(960 * dbg.shape[0] / dbg.shape[1]))))
            rms = sight_fit_rms(aim, frame.shape)
            hud = (f"{'ARMED' if armed else 'disarmed'}  click={'COMPETITION' if mode['competition'] else 'PRACTICE'}"
                   f"  shots {len(aim.get('sight_shots', []))}{f' (fit {rms:.0f}px)' if rms is not None else ''}"
                   f"  {status}")
            cv2.imshow(WIN, draw_view(frame, view, aim, labels, hud))
            raw = cv2.waitKeyEx(30)
            k = raw & 0xFF if raw != -1 else 255

            # A click on the live view = where a dart hit, in the current (steady) view.
            if clicks and view is not None:
                x, y = clicks.pop()
                d = distance(aim, view, frame.shape)
                if mode["competition"]:
                    set_correction(aim, d, x, y, frame.shape)
                    status = f"competition correction {aim['sight_correction']} px"
                else:
                    record_shot(aim, d, x, y)
                    status = f"practice shot at {d:.2f} m recorded"
            clicks.clear()

            # Manual steering (arrow key codes for macOS / Linux, or i j k l).
            jog = {63234: (-1, 0), 65361: (-1, 0), 63235: (1, 0), 65363: (1, 0),
                   63232: (0, 1), 65362: (0, 1), 63233: (0, -1), 65364: (0, -1),
                   ord("j"): (-1, 0), ord("l"): (1, 0), ord("i"): (0, 1), ord("k"): (0, -1)}.get(raw)
            try:
                if jog:
                    pan, tilt = t.pose()
                    t.move(pan + jog[0] * jog_step, tilt + jog[1] * jog_step)
                    p_now = t.pose()
                    status = f"pan {p_now[0]:g} tilt {p_now[1]:g} (step {jog_step})"
                elif k in (ord("+"), ord("=")):
                    jog_step = min(15, jog_step + 2)
                    status = f"steering step {jog_step} deg"
                elif k == ord("-"):
                    jog_step = max(1, jog_step - 2)
                    status = f"steering step {jog_step} deg"
                elif k == ord("q"):
                    break
                elif k == ord("c"):
                    status = "calibrating..."
                    J = auto_calibrate(t, cam, aim)
                    status = "calibrated - now 5, a, f"
                elif ord("1") <= k <= ord("9"):
                    if J is None:
                        status = "press c first"
                    else:
                        err, J, closed = aim_cell(t, cam, J, aim, k - ord("0"),
                                                  near=view.center() if view is not None else None)
                        status = f"aimed at {chr(k)}: off by {err:.0f}px{'' if closed else ' (estimated)'}"
                elif k == ord("h") and "home" in aim:
                    t.home()
                    status = "HOME"
                elif k == ord("a"):
                    armed = not armed
                elif k == ord("f"):
                    if not armed:
                        status = "not armed (press a)"
                    else:
                        steady, steady_view = frame, view
                        cam.record(1.4)
                        t_fire = time.time()
                        t.fire()
                        frames = cam.recording()
                        status = "replay: click where the dart HIT"
                        hit = replay(frames, t_fire, steady_view, clicks)
                        if hit is None or steady_view is None:
                            status = "shot not recorded (skipped, or the board wasn't in view)"
                        else:
                            d = distance(aim, steady_view, steady.shape)
                            if mode["competition"]:
                                set_correction(aim, d, hit[0], hit[1], steady.shape)
                                status = f"competition correction {aim['sight_correction']} px"
                            else:
                                record_shot(aim, d, hit[0], hit[1])
                                status = f"practice shot at {d:.2f} m recorded ({len(aim['sight_shots'])} total)"
                elif k == ord("u"):
                    if aim.get("sight_shots"):
                        aim["sight_shots"].pop()
                        save(aim)
                        status = "last practice shot removed"
                elif k == ord("d"):
                    if view is None:
                        status = "board not in view - can't set distance"
                    else:
                        print(f"Computed distance now: {distance(aim, view, frame.shape):.3f} m")
                        txt = input("Tape-measured distance from the camera lens to the board's CENTER square, "
                                    "in meters (ENTER = cancel): ").strip()
                        if txt:
                            fpx = set_true_distance(aim, view, frame.shape, float(txt))
                            aim["focal_set"] = True
                            save(aim)
                            status = f"focal length {fpx:.0f}px - distance now {float(txt):.2f} m"
                elif k == ord("o"):
                    txt = input("Barrel position relative to the camera lens, in cm, as 'right,below' "
                                "(e.g. 5,4 = barrel 5 cm right of and 4 cm below the lens; ENTER = cancel): ").strip()
                    if txt:
                        aim["barrel_offset_cm"] = [float(x) for x in txt.split(",")]
                        save(aim)
                        status = f"barrel offset {aim['barrel_offset_cm']} cm"
                elif k == ord("s"):
                    out = AIM_FILE.with_name("logs") / f"autoaim_{time.strftime('%H%M%S')}.png"
                    out.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(out), frame)
                    status = f"saved {out.name}"
                elif k == ord("m"):
                    mode["competition"] = not mode["competition"]
                    status = "clicks now set the COMPETITION correction" if mode["competition"] \
                        else "clicks now add PRACTICE shots"
                elif k == ord("x"):
                    aim["sight_shots"] = []
                    save(aim)
                    status = "practice shots cleared"
                elif k == ord("r"):
                    aim["sight_correction"] = [0, 0]
                    save(aim)
                    status = "competition correction reset"
            except (RuntimeError, CameraLost, ValueError) as e:
                status = f"error: {e}"
                print(status)
    finally:
        cv2.destroyAllWindows()
        cam.release()
        t.close()


if __name__ == "__main__":
    main()
