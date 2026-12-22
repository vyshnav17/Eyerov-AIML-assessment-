"""Optional extra audit on the POLAR test partition. No fitting or threshold search."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from model import load_model, metrics
from pose import LABELS, ROOT, crop_pose, features, make_detector
from sample import ARCHIVE_SHA, full_body, source_id
from train import check_manifest, write_csv


@torch.inference_mode()
def audit(archive, out):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the cropped.zip revision in SOURCES.md")
    data = check_manifest(ROOT / "data")
    ids = {r["source_id"] for r in data}
    hashes = {r["sha256"] for r in data}
    net = load_model()
    rows, y, scores, baseline = [], [], [], []
    threshold = json.loads((ROOT / "results/metrics.json").read_text())[
        "baseline_threshold"
    ]
    counts = {k: Counter() for k in LABELS}
    with zipfile.ZipFile(archive) as z, make_detector() as detector:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if not (
                parts[0] == "test" and parts[1] in LABELS and name.endswith(".jpg")
            ):
                continue
            label = parts[1]
            raw = z.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            sid = source_id(name)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            score = ""
            if sid in ids or digest in hashes:
                status = "duplicate"
            elif (
                im is None
                or im.shape[0] < 144
                or not 0.15 < im.shape[1] / im.shape[0] < 0.95
            ):
                status = "size"
            else:
                pose = crop_pose(detector, im)
                if not full_body(pose, *im.shape[:2]):
                    status = "pose"
                else:
                    status = "scored"
                    ids.add(sid)
                    hashes.add(digest)
                    x = torch.from_numpy(features(pose))
                    score = net(x).sigmoid().item()
                    scores.append(score)
                    baseline.append(float(x[12] >= threshold))
                    y.append(LABELS.index(label))
            counts[label][status] += 1
            rows.append([name, digest, label, status, score])
    out.mkdir(exist_ok=True, parents=True)
    write_csv(
        out / "test.csv", ["path", "sha256", "label", "status", "walking_score"], rows
    )
    report = {
        "counts": counts,
        "total": len(rows),
        "coverage": len(scores) / len(rows),
        "test": metrics(torch.tensor(y), torch.tensor(scores)),
        "baseline": metrics(torch.tensor(y), torch.tensor(baseline)),
    }
    (out / "test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/audit")
    args = parser.parse_args()
    audit(args.archive, args.out)
