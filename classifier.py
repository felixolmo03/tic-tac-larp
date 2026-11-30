"""Load model.pt and read the board. Run directly for a live test view.

    python3 classifier.py               # moves turret to HOME first
    python3 classifier.py --no-turret
"""

import argparse

import cv2
import torch

from train import MODEL_FILE, CellNet, to_tensor
from vision import go_home, cells, draw_grid, load_board, open_camera, read, warp


class BoardReader:
    def __init__(self):
        saved = torch.load(MODEL_FILE)
        self.classes = saved["classes"]
        self.model = CellNet()
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    def read(self, warped):
        """Return (labels, confidences): 9 of '.', 'x', 'o', cell 1 first."""
        with torch.no_grad():
            probs = torch.softmax(self.model(to_tensor(cells(warped))), dim=1)
        conf, idx = probs.max(1)
        return [self.classes[i] for i in idx.tolist()], conf.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-turret", action="store_true")
    a = ap.parse_args()
    go_home(a.no_turret)

    board = load_board()
    reader = BoardReader()
    cap = open_camera(board["camera"])
    print("q = quit. Low-confidence cells (< 90%) show a '?'.")
    while True:
        warped = warp(read(cap), board["corners"])
        labels, conf = reader.read(warped)
        shown = [(l.upper() if l != "." else "") + ("?" if c < 0.9 else "") for l, c in zip(labels, conf)]
        cv2.imshow("live read", draw_grid(warped, shown))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
