"""Inspect an individual person crop using the exact training preprocessing."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from model import load_model
from pose import LABELS, NAMES, crop_pose, features, make_detector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path, help="A full-body person crop")
    p.add_argument("--features", action="store_true")
    args = p.parse_args()
    im = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), 1)
    if im is None:
        p.error("Image could not be decoded")
    with make_detector() as detector:
        pose = crop_pose(detector, im)
    if pose is None:
        print("No reliable pose. Include both shoulders, hips and feet.")
        return
    x = torch.from_numpy(features(pose))
    with torch.inference_mode():
        score = load_model()(x).sigmoid().item()
    if args.features:
        for name, v in zip(NAMES, x.tolist()):
            print(f"{name:30} {v:8.4f}")
    print(f"{LABELS[int(score >= 0.5)]} | walking score {score:.4f}")


if __name__ == "__main__":
    main()
