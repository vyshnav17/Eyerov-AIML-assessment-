"""Frozen detector and shared, reflection-invariant pose features."""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "assets/pose_landmarker_lite.task"
LABELS = ("standing", "walking")
CORE = [11, 12, 23, 24, 25, 26, 27, 28]


def make_detector():
    # Load from bytes so Windows paths with non-ASCII characters also work.
    base = mp.tasks.BaseOptions(model_asset_buffer=TASK.read_bytes())
    opts = mp.tasks.vision.PoseLandmarkerOptions(base_options=base, num_poses=1)
    return mp.tasks.vision.PoseLandmarker.create_from_options(opts)


def detect(model, bgr):
    """Return pixel xy, estimated world xyz and visibility, or None."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    r = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.pose_landmarks:
        return None
    h, w = bgr.shape[:2]
    xy = np.array([(p.x * w, p.y * h) for p in r.pose_landmarks[0]])
    xyz = np.array([(p.x, p.y, p.z) for p in r.pose_world_landmarks[0]])
    vis = np.array([p.visibility for p in r.pose_landmarks[0]])
    if not np.isfinite(np.c_[xy, xyz, vis]).all():
        return None
    if vis[CORE].mean() < 0.55 or min(vis[27:29]) < 0.25 or torso(xy) < 8:
        return None
    if (xy[CORE] < 0).any() or (xy[CORE] >= [w, h]).any():
        return None
    return xy, xyz, vis


def torso(p):
    return np.linalg.norm(p[11:13].mean(0) - p[23:25].mean(0))


def crop_pose(model, bgr):
    # POLAR person boxes can touch the boundary. Give the detector some room.
    margin = round(0.15 * bgr.shape[0])
    return detect(
        model,
        cv2.copyMakeBorder(
            bgr, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(128,) * 3
        ),
    )


def angle(a, b):
    denom = max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8)
    return np.arccos(np.clip(a @ b / denom, -1.0, 1.0))


CUES = (
    "ankle_gap",
    "knee_gap",
    "heel_gap",
    "wrist_gap",
    "ankle_level",
    "knee_level",
    "thigh_angle",
    "shin_angle",
    "leg_angle",
    "max_bend",
    "bend_difference",
    "leg_length_difference",
)
NAMES = [space + "_" + cue for space in ("image", "world") for cue in CUES]


def cues(p):
    """All lengths in torso units. All angles in radians. No left/right preference."""
    p = (p - p[23:25].mean(0)) / max(torso(p), 1e-6)
    thighs, shins = p[25:27] - p[23:25], p[27:29] - p[25:27]
    legs = thighs + shins
    bend = [angle(a, b) for a, b in zip(thighs, shins)]
    return [
        *[np.linalg.norm(p[i] - p[i + 1]) for i in (27, 25, 29, 15)],
        abs(p[27, 1] - p[28, 1]),
        abs(p[25, 1] - p[26, 1]),
        angle(*thighs),
        angle(*shins),
        angle(*legs),
        max(bend),
        abs(bend[0] - bend[1]),
        abs(np.linalg.norm(legs[0]) - np.linalg.norm(legs[1])),
    ]


def features(pose):
    return np.array(cues(pose[0]) + cues(pose[1]), dtype=np.float32)
