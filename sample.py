"""Optional re-sampling from POLAR cropped.zip. Never overwrite the supplied set."""

import argparse
import csv
import hashlib
import random
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pose import LABELS, crop_pose, make_detector

ARCHIVE_SHA = "e234f867d6ea6c709effcb31896dcd5a98442f728a3647c3456b254eb73fce83"


# Pre-training contact-sheet review: illustrations, partial/obstructed bodies,
# infant photos and a swimwear photo removed from the assessment sample.
EXCLUDE = {
    "crop_p1_09844_person0.jpg",
    "crop_p1_00074_person0.jpg",
    "crop_p1_02043_person0.jpg",
    "crop_p1_17997_person0.jpg",
    "crop_p1_09970_person0.jpg",
    "crop_p1_01787_person0.jpg",
    "crop_p1_00541_person0.jpg",
    "crop_p1_02739_person0.jpg",
}


def source_id(name):
    return Path(name).stem.split("_person")[0].removeprefix("crop_")


def full_body(pose, h, w):
    """Apply the same full-body filter to both classes before training."""
    if pose is None:
        return False
    xy, _, vis = pose
    core = [0, 11, 12, 23, 24, 25, 26, 27, 28]
    pts = xy[core] - round(0.15 * h)
    return (
        vis[core].mean() >= 0.80
        and min(vis[27:29]) >= 0.55
        and (pts >= 0).all()
        and (pts < [w, h]).all()
        and pts[0, 1] < 0.33 * h
        and min(pts[-2:, 1]) > 0.65 * h
    )


def sample(archive, out):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the cropped.zip revision in SOURCES.md")
    out.mkdir(parents=True, exist_ok=False)
    used, hashes, rows = set(), set(), []
    rng = random.Random(42)
    with zipfile.ZipFile(archive) as z, make_detector() as model:
        for split, count in [("train", 80), ("val", 20)]:
            for label in LABELS:
                names = sorted(
                    n
                    for n in z.namelist()
                    if n.startswith(f"{split}/{label}/") and n.endswith(".jpg")
                )
                rng.shuffle(names)
                stats = Counter()
                for name in names:
                    sid = source_id(name)
                    raw = z.read(name)
                    sha = hashlib.sha256(raw).hexdigest()
                    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if Path(name).name in EXCLUDE:
                        stats["review"] += 1
                    elif sid in used or sha in hashes:
                        stats["duplicate"] += 1
                    elif (
                        im is None
                        or im.shape[0] < 144
                        or not 0.15 < im.shape[1] / im.shape[0] < 0.95
                    ):
                        stats["size"] += 1
                    elif not full_body(crop_pose(model, im), *im.shape[:2]):
                        stats["pose"] += 1
                    else:
                        target = out / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(raw)
                        rows.append([name, split, label, sid, sha])
                        used.add(sid)
                        hashes.add(sha)
                        stats["kept"] += 1
                        if stats["kept"] == count:
                            break
                print(split, label, stats)
                if stats["kept"] != count:
                    raise RuntimeError("Not enough eligible images")
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "label", "source_id", "sha256"])
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("new_sample"))
    args = parser.parse_args()
    sample(args.archive, args.out)
