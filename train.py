"""Train the small CNN that labels each cell as empty / X / O.

    python3 train.py             # reads data/, writes model.pt

Boards are split into train/validation (not cells), so the validation score
reflects photos the model has never seen.
"""

import csv
import random

import cv2
import numpy as np
import torch
from torch import nn

from collect import BOARDS, LABELS
from vision import CELL_PX, cells

CLASSES = [".", "x", "o"]
MODEL_FILE = "model.pt"
EPOCHS = 40
SEED = 0


class CellNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),   # 32
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # 16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # 8
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x):
        return self.net(x)


def to_tensor(crops):
    """List of CELL_PX grayscale uint8 crops -> normalized float tensor (N, 1, H, W)."""
    x = torch.from_numpy(np.stack(crops)).float().unsqueeze(1) / 255.0
    # Per-image normalization makes the model care about shape, not room brightness.
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True) + 1e-5
    return (x - mean) / std


def augment(img):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-25, 25), random.uniform(0.85, 1.15))
    m[:, 2] += np.random.uniform(-6, 6, size=2)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)  # X, O and empty all look the same mirrored
    img = img.astype(np.float32) * random.uniform(0.6, 1.4) + random.uniform(-30, 30)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def load_dataset():
    rows = [r for r in csv.reader(open(LABELS)) if r]
    missing = [r[0] for r in rows if not (BOARDS / r[0]).exists()]
    if missing:
        print(f"Skipping {len(missing)} label(s) whose image is gone: {missing}")
        rows = [r for r in rows if r[0] not in missing]
    group_of = lambda r: r[2] if len(r) > 2 else r[0]
    groups = sorted({group_of(r) for r in rows})
    if len(groups) >= 10:
        # Enough groups: hold out whole groups, so validation photos are never near-copies of training ones.
        random.Random(SEED).shuffle(groups)
        val_groups = set(groups[:len(groups) // 5])
        split = {"val": [r for r in rows if group_of(r) in val_groups],
                 "train": [r for r in rows if group_of(r) not in val_groups]}
    else:
        # Few bursts: hold out the last quarter of each burst (taken later, under different light).
        split = {"val": [], "train": []}
        for g in groups:
            members = [r for r in rows if group_of(r) == g]
            n_val = len(members) // 4
            split["train"] += members[:len(members) - n_val]
            split["val"] += members[len(members) - n_val:]
    if not split["val"]:
        split["val"] = split["train"][-1:]
    print(f"{len(groups)} groups: {len(split['train'])} train photos, {len(split['val'])} val photos")
    data = {}
    for name, rs in split.items():
        xs, ys = [], []
        for fname, label, *_ in rs:
            img = cv2.imread(str(BOARDS / fname))
            for crop, ch in zip(cells(img), label):
                xs.append(crop)
                ys.append(CLASSES.index(ch))
        data[name] = (xs, np.array(ys))
    return data


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    data = load_dataset()
    xs, ys = data["train"]
    vx, vy = to_tensor(data["val"][0]), torch.from_numpy(data["val"][1])
    counts = {c: int((ys == i).sum()) for i, c in enumerate(CLASSES)}
    print(f"train cells: {len(xs)} {counts}   val cells: {len(vy)}")

    model = CellNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Empty cells usually outnumber X and O; weight classes so the model doesn't just guess "empty".
    weights = torch.tensor([len(ys) / (3 * max(1, counts[c])) for c in CLASSES], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best = -1.0

    for epoch in range(EPOCHS):
        model.train()
        order = np.random.permutation(len(xs))
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            bx = to_tensor([augment(xs[j]) for j in idx])
            by = torch.from_numpy(ys[idx])
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred = model(vx).argmax(1)
        acc = (pred == vy).float().mean().item()
        if acc >= best:
            best = acc
            torch.save({"state": model.state_dict(), "classes": CLASSES}, MODEL_FILE)
        print(f"epoch {epoch + 1:2d}  loss {loss.item():.3f}  val acc {acc:.1%}")

    model.load_state_dict(torch.load(MODEL_FILE)["state"])
    model.eval()
    with torch.no_grad():
        pred = model(vx).argmax(1)
    print(f"\nBest val accuracy {best:.1%}, saved {MODEL_FILE}")
    print("Confusion (rows = true, cols = predicted):   " + "   ".join(CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"  {c}   " + "  ".join(f"{int(((vy == i) & (pred == j)).sum()):3d}" for j in range(len(CLASSES))))


if __name__ == "__main__":
    main()
