"""Run the same model on an MP4, a webcam index or an OpenCV stream URL."""

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import torch

from model import load_model
from overlay import Panel
from pose import LABELS, ROOT, detect, features, make_detector

DEMO = ROOT / "demo/input.mp4"


class TemporalFilter:
    """Causal smoothing in seconds, with a dead band to reduce label chatter."""

    def __init__(self):
        self.last = self.start = self.score = self.label = None

    def update(self, t, value):
        if value is None:
            self.__init__()
            return None, "no pose"
        if self.last is None or t - self.last > 0.5 or t < self.last:
            self.start, self.score, self.label = t, value, None
        else:
            alpha = 1 - math.exp(-(t - self.last) / 0.18)
            self.score += alpha * (value - self.score)
        self.last = t
        if t - self.start < 0.30:
            return self.score, "warming up"
        if self.label is None:
            self.label = int(self.score >= 0.5)
        elif self.score >= 0.55:
            self.label = 1
        elif self.score <= 0.45:
            self.label = 0
        return self.score, LABELS[self.label]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    net = load_model(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    live = isinstance(source, int) or "://" in str(source)
    credit = ""
    if not live and Path(source).resolve() == DEMO.resolve():
        credit = "Video: Intel IoT DevKit  /  worker-zone-detection  /  CC BY 4.0  •  Excerpt, resized and annotated"
    if not live and args.output and Path(source).resolve() == args.output.resolve():
        raise ValueError("Use a separate output filename")
    if not args.show and not args.output:
        raise ValueError("Choose --show or --output results.mp4")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open source. Check filename, camera access or camera index."
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and 1 <= fps <= 240 else 25.0
    video = log = None
    temporal, panel = TemporalFilter(), Panel()
    i = valid = 0
    try:
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            video = cv2.VideoWriter(
                str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
            )
            if not video.isOpened():
                raise RuntimeError(
                    "Cannot create MP4. Check the output directory and codec."
                )
            log = args.output.with_suffix(".csv").open("w", newline="")
            writer = csv.writer(log)
            writer.writerow(
                ["frame", "seconds", "raw_walking", "smooth_walking", "label"]
            )
        with make_detector() as detector:
            start = time.monotonic()
            while not args.limit or i < args.limit:
                ok, frame = cap.read()
                if not ok:
                    break
                t = time.monotonic() - start if live else i / fps
                pose = detect(detector, frame)
                raw = None
                if pose is not None:
                    raw = net(torch.from_numpy(features(pose))).sigmoid().item()
                    valid += 1
                smooth, label = temporal.update(t, raw)
                rendered = panel.render(frame, pose, t, raw, smooth, label, credit)
                if video is not None:
                    video.write(rendered)
                    writer.writerow([i, round(t, 5), raw, smooth, label])
                i += 1
                if args.show:
                    cv2.imshow("Stride | Q to exit", rendered)
                    delay = (
                        1
                        if live
                        else max(
                            1, round(1000 * (i / fps - (time.monotonic() - start)))
                        )
                    )
                    if cv2.waitKey(delay) & 255 in (27, ord("q")):
                        break
            if not i:
                raise RuntimeError("No frames decoded")
            print(
                f"{valid}/{i} frames with pose. Processing rate {i / (time.monotonic() - start):.1f} fps"
            )
    finally:
        cap.release()
        if video is not None:
            video.release()
        if log is not None:
            log.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEMO))
    parser.add_argument("--weights", type=Path, default=ROOT / "results/activity.pt")
    parser.add_argument(
        "--show", action="store_true", help="Open window, Q or Esc to exit"
    )
    parser.add_argument(
        "--output", type=Path, help="Write annotated MP4 plus matching CSV"
    )
    parser.add_argument("--limit", type=int, default=0, help="Maximum frames (0 = all)")
    run(parser.parse_args())
