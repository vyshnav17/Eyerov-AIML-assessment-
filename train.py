"""Train from the 200 bundled JPEGs. No online model downloads."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from model import ActivityNet, metrics
from pose import LABELS, NAMES, ROOT, crop_pose, features, make_detector


def check_manifest(folder):
    with (folder / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter((r["split"], r["label"]) for r in rows)
    expected = {(s, l): n for s, n in [("train", 80), ("val", 20)] for l in LABELS}
    if counts != expected:
        raise ValueError(f"Check split and labels: {counts}")
    for column in ["source_id", "sha256", "path"]:
        if len({r[column] for r in rows}) != len(rows):
            raise ValueError("Repeated " + column)
    for r in rows:
        path = folder / r["path"]
        if path.parent != folder / r["split"] / r["label"]:
            raise ValueError(f"Incorrect split or label for {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Image changed: {path}")
    return rows


def extract(folder, rows):
    vectors = []
    with make_detector() as detector:
        for r in rows:
            raw = (folder / r["path"]).read_bytes()
            pose = crop_pose(detector, cv2.imdecode(np.frombuffer(raw, np.uint8), 1))
            if pose is None:
                raise RuntimeError(
                    f"Pose failed for {r['path']}. Check pinned versions."
                )
            vectors.append(features(pose))
    return torch.from_numpy(np.stack(vectors))


def write_csv(file, header, data):
    with file.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


def train(folder, out, cached=False):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    rows = check_manifest(folder)
    out.mkdir(parents=True, exist_ok=True)
    if cached:
        with (ROOT / "results/features.csv").open(newline="") as f:
            lookup = {
                r["sha256"]: [float(r[k]) for k in NAMES] for r in csv.DictReader(f)
            }
        x = torch.tensor([lookup[r["sha256"]] for r in rows])
    else:
        x = extract(folder, rows)
    write_csv(
        out / "features.csv",
        ["sha256"] + NAMES,
        ([r["sha256"]] + v.tolist() for r, v in zip(rows, x)),
    )
    y = torch.tensor([LABELS.index(r["label"]) for r in rows], dtype=torch.float32)
    tr = torch.tensor([r["split"] == "train" for r in rows])
    xt, yt, xv, yv = x[tr], y[tr], x[~tr], y[~tr]
    net = ActivityNet()
    net.mean.copy_(xt.mean(0))
    net.scale.copy_(xt.std(0, correction=0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    best_loss = float("inf")
    for epoch in range(1, 61):
        net.train()
        for batch in torch.randperm(len(yt)).split(16):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            lt, lv = net(xt), net(xv)
            history.append(
                [
                    epoch,
                    loss_fn(lt, yt).item(),
                    loss_fn(lv, yv).item(),
                    metrics(yt, lt.sigmoid())["accuracy"],
                    metrics(yv, lv.sigmoid())["accuracy"],
                ]
            )
            if history[-1][2] < best_loss:
                best_loss, best_epoch = history[-1][2], epoch
                best_state = deepcopy(net.state_dict())
    # Restore the lowest validation BCE, even if later training accuracy is better.
    net.load_state_dict(best_state)
    with torch.no_grad():
        lt, lv = net(xt), net(xv)
    torch.save(
        {"state": net.state_dict(), "classes": list(LABELS), "features": NAMES},
        out / "activity.pt",
    )
    write_csv(
        out / "history.csv",
        ["epoch", "train_bce", "val_bce", "train_acc", "val_acc"],
        history,
    )
    valrows = [r for r in rows if r["split"] == "val"]
    write_csv(
        out / "validation.csv",
        ["path", "true", "pred", "walking_score"],
        (
            [r["path"], r["label"], LABELS[int(p >= 0.5)], p]
            for r, p in zip(valrows, lv.sigmoid().tolist())
        ),
    )
    # Fit a single-variable baseline using only the training split.
    k = NAMES.index("world_ankle_gap")
    thresholds = torch.unique(xt[:, k]).sort().values
    candidates = (thresholds[1:] + thresholds[:-1]) / 2
    acc = ((xt[:, k, None] >= candidates) == yt[:, None]).float().mean(0)
    threshold = candidates[acc.argmax()].item()
    report = {
        "best_epoch": best_epoch,
        "best_val_bce": best_loss,
        "train": metrics(yt, lt.sigmoid()),
        "val": metrics(yv, lv.sigmoid()),
        "baseline_threshold": threshold,
        "baseline_val": metrics(yv, (xv[:, k] >= threshold).float()),
        "trainable": sum(p.numel() for p in net.parameters()),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/retrained")
    parser.add_argument(
        "--cached", action="store_true", help="Use saved pose features by image hash"
    )
    args = parser.parse_args()
    train(args.data, args.out, args.cached)
