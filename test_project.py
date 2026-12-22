"""Run with python -m unittest -v."""

import csv
import json
import unittest

import cv2
import numpy as np
import torch

from infer import DEMO, TemporalFilter
from model import load_model, metrics
from pose import LABELS, ROOT, detect, features, make_detector
from train import check_manifest


class ProjectTests(unittest.TestCase):
    def test_images(self):
        self.assertEqual(len(check_manifest(ROOT / "data")), 200)

    def test_coordinate_invariance(self):
        arr = np.random.default_rng(17).normal(size=(33, 3))
        a = features((arr[:, :2], arr))
        b = features((arr[:, :2] * [-5, 5] + 4, arr * 3 + 8))
        self.assertEqual(len(a), 24)
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_metrics_orientation(self):
        report = metrics(torch.tensor([0, 0, 1, 1]), torch.tensor([0.1, 0.9, 0.8, 0.7]))
        self.assertEqual(report["matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(report["walking"]["precision"], 2 / 3)
        self.assertEqual(report["walking"]["recall"], 1)

    def test_checkpoint(self):
        model = load_model()
        self.assertFalse(model.training)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 545)
        with (ROOT / "results/features.csv").open() as f:
            cache = {
                row[0]: list(map(float, row[1:])) for row in list(csv.reader(f))[1:]
            }
        val = [r for r in check_manifest(ROOT / "data") if r["split"] == "val"]
        x = torch.tensor([cache[r["sha256"]] for r in val])
        y = torch.tensor([LABELS.index(r["label"]) for r in val])
        with torch.inference_mode():
            scores = model(x).sigmoid()
        report = json.loads((ROOT / "results/metrics.json").read_text())
        self.assertEqual(report["val"]["matrix"], metrics(y, scores)["matrix"])

    def test_filter(self):
        f = TemporalFilter()
        self.assertEqual(f.update(0, 0.9)[1], "warming up")
        self.assertEqual(f.update(0.35, 0.9)[1], "walking")
        self.assertEqual(f.update(0.40, 0.01)[1], "walking")
        self.assertEqual(f.update(0.8, 0.01)[1], "standing")
        self.assertEqual(f.update(0.85, None), (None, "no pose"))
        self.assertEqual(f.update(0.9, 0.9)[1], "warming up")
        self.assertEqual(f.update(2.0, 0.9)[1], "warming up")

    def test_real_frame_and_blank(self):
        cap = cv2.VideoCapture(str(DEMO))
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        with make_detector() as detector:
            self.assertIsNone(detect(detector, np.zeros_like(frame)))
            pose = detect(detector, frame)
        self.assertIsNotNone(pose)
        score = load_model()(torch.from_numpy(features(pose))).sigmoid().item()
        self.assertTrue(0 <= score <= 1)

    def test_video_alignment(self):
        with (ROOT / "demo/predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        for path in (DEMO, ROOT / "demo/annotated.mp4"):
            cap = cv2.VideoCapture(str(path))
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(rows))
            cap.release()
        filt = TemporalFilter()
        for row in rows:
            _, label = filt.update(float(row["seconds"]), float(row["raw_walking"]))
            self.assertEqual(label, row["label"])


if __name__ == "__main__":
    unittest.main()
