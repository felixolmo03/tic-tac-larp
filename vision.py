"""Camera + board geometry: grab frames, warp the board top-down, cut 9 cells.

Cell numbering (matches aim.json): as seen in the warped image
    1 2 3
    4 5 6
    7 8 9

    python3 vision.py            # live preview of every camera, to find the USB webcam's index
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BOARD_FILE = Path(__file__).with_name("board.json")
WARP_SIZE = 450          # warped board is WARP_SIZE x WARP_SIZE px, so each cell is 150 px
CELL_MARGIN = 0.12       # default fraction trimmed off each cell edge so tape lines aren't in the crop
                         # (calibrate_board.py can save a different value in board.json)
CELL_PX = 64             # classifier input size
ROTATE_180 = True        # webcam is mounted upside down on the turret


def load_board():
    if not BOARD_FILE.exists():
        raise FileNotFoundError("board.json missing. Run calibrate_board.py first.")
    return json.loads(BOARD_FILE.read_text())


def open_camera(index=None):
    if index is None:
        index = load_board()["camera"] if BOARD_FILE.exists() else 0
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Camera {index} didn't open. Run: python3 vision.py to see which index is the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(5):  # cheap webcams return dark frames while auto-exposure settles
        cap.read()
    return cap


def read(cap):
    """Next upright frame from a cv2.VideoCapture or a Camera (which is already upright)."""
    if isinstance(cap, Camera):
        return cap.get()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera stopped returning frames (unplugged?)")
    return cv2.rotate(frame, cv2.ROTATE_180) if ROTATE_180 else frame


class CameraLost(Exception):
    """The webcam stopped delivering frames (unplugged, or the USB connection dropped)."""


class Camera:
    """Webcam reader that always hands out the NEWEST frame, with the time it arrived.

    Why: webcams queue several frames inside the driver, so a plain cap.read() right after
    the turret moves can return a picture taken BEFORE the move. OpenCV's
    CAP_PROP_BUFFERSIZE is ignored by the macOS backend, so the standard fix is used: a
    background thread reads continuously and keeps only the latest frame. get(newer_than=t)
    then waits for a frame that arrived after time t (e.g. after a move has settled).

    record(seconds) also keeps every frame for a short window (used to replay a test shot
    frame by frame and click exactly where the dart hit).
    """

    def __init__(self, index=None, width=1280, height=720):
        if index is None:
            index = load_board().get("camera", 0) if BOARD_FILE.exists() else 0
        self.index = index
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise CameraLost(f"Camera {index} didn't open. Run: python3 vision.py to see which index is the webcam.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        import threading
        self._lock = threading.Lock()
        self._frame, self._t, self._last_ok = None, 0.0, time.time()
        self._rec, self._rec_until = None, 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.get(timeout=6.0)       # first frame (auto-exposure also settles meanwhile)
        time.sleep(0.3)

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            now = time.time()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if ROTATE_180:  # webcam is mounted upside down
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            with self._lock:
                self._frame, self._t, self._last_ok = frame, now, now
                if self._rec is not None and now <= self._rec_until:
                    self._rec.append((now, frame))

    def get(self, newer_than=0.0, timeout=2.0):
        """Newest frame that arrived after time `newer_than`. Raises CameraLost if none comes."""
        deadline = time.time() + timeout
        while True:
            with self._lock:
                frame, t = self._frame, self._t
            if frame is not None and t > newer_than:
                return frame
            if time.time() > deadline:
                raise CameraLost(f"no new frame from camera {self.index} for {timeout:.0f} s")
            time.sleep(0.004)

    def after(self, t_moved, settle=0.25, timeout=2.0):
        """A frame taken after a move that finished at time t_moved has settled."""
        wait = t_moved + settle - time.time()
        if wait > 0:
            time.sleep(wait)
        return self.get(newer_than=t_moved + settle, timeout=timeout)

    def record(self, seconds):
        """Start keeping every frame for `seconds`; collect them with recording()."""
        with self._lock:
            self._rec, self._rec_until = [], time.time() + seconds

    def recording(self):
        """Wait until the recording window ends; return [(time, frame), ...] and stop recording."""
        wait = self._rec_until - time.time()
        if wait > 0:
            time.sleep(wait + 0.05)
        with self._lock:
            frames, self._rec = self._rec or [], None
        return frames

    # Drop-in compatibility with cv2.VideoCapture-style callers.
    def read(self):
        try:
            return True, self.get()
        except CameraLost:
            return False, None

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def order_corners(pts):
    """Sort 4 points into top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def warp(frame, corners):
    """Return the board as a straight-on WARP_SIZE square."""
    dst = np.array([[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), dst)
    return cv2.warpPerspective(frame, m, (WARP_SIZE, WARP_SIZE))


def go_home(skip=False):
    """Move the turret to HOME so the camera sees the board. Carries on if the Nano isn't plugged in."""
    if skip:
        return
    try:
        from turret import Turret
        t = Turret()
        t.home()
        t.close()
        print("Turret at HOME.")
    except Exception as e:
        print(f"Turret not moved ({e}). Continuing with the camera wherever it's pointing.")


def cell_margin():
    return load_board().get("margin", CELL_MARGIN) if BOARD_FILE.exists() else CELL_MARGIN


def cells(warped, margin=None):
    """Return 9 cell crops (cell 1 first), tape margins trimmed, as CELL_PX grayscale."""
    if margin is None:
        margin = cell_margin()
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    size = WARP_SIZE // 3
    m = int(size * margin)
    out = []
    for r in range(3):
        for c in range(3):
            crop = gray[r * size + m:(r + 1) * size - m, c * size + m:(c + 1) * size - m]
            out.append(cv2.resize(crop, (CELL_PX, CELL_PX), interpolation=cv2.INTER_AREA))
    return out


def cell_mosaic(crops):
    """Tile the 9 crops 3x3 (upscaled) to show exactly what the classifier sees."""
    big = [cv2.resize(c, (128, 128), interpolation=cv2.INTER_NEAREST) for c in crops]
    rows = [cv2.hconcat([cv2.copyMakeBorder(c, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255) for c in big[r * 3:r * 3 + 3]])
            for r in range(3)]
    return cv2.vconcat(rows)


def draw_grid(warped, labels=None):
    """Overlay the 3x3 grid, cell numbers and optional labels on a copy of the warped board."""
    img = warped.copy()
    size = WARP_SIZE // 3
    for i in (1, 2):
        cv2.line(img, (i * size, 0), (i * size, WARP_SIZE), (0, 255, 0), 2)
        cv2.line(img, (0, i * size), (WARP_SIZE, i * size), (0, 255, 0), 2)
    for n in range(9):
        x, y = (n % 3) * size, (n // 3) * size
        cv2.putText(img, str(n + 1), (x + 6, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if labels:
            cv2.putText(img, labels[n], (x + size // 2 - 18, y + size // 2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
    return img


def preview_cameras():
    """Cycle through camera indexes so you can tell which one is the USB webcam."""
    print("n = next camera, q = quit. Note the index of the USB webcam.")
    for index in range(4):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            continue
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if ROTATE_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            cv2.putText(frame, f"camera {index}  (n = next, q = quit)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow("cameras", frame)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return
            if k == ord("n"):
                break
        cap.release()
    cv2.destroyAllWindows()
    print("No more cameras.")


if __name__ == "__main__":
    preview_cameras()
