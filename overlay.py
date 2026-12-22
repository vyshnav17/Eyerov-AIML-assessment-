"""Presentation only. No labels, decisions or file-specific time rules here."""

from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pose import ROOT

WHITE, MUTED, GRID = "#f2f6ff", "#a2b3c6", "#2a3b4e"
MINT, BLUE = "#50edc5", "#79baff"
EDGES = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 31),
    (28, 32),
]


@lru_cache(None)
def font(size, bold):
    file = "Inter_700Bold.ttf" if bold else "Inter_400Regular.ttf"
    return ImageFont.truetype(str(ROOT / "assets" / file), size)


class Panel:
    def __init__(self):
        self.trace = deque()

    def render(self, frame, pose, t, raw, smooth, label, credit=""):
        canvas = Image.new("RGB", (1280, 720), "#0b1522")
        d = ImageDraw.Draw(canvas)

        def text(x, y, string, size=17, color=WHITE, bold=False, align="lm"):
            d.text((x, y), string, fill=color, font=font(size, bold), anchor=align)

        color = {"walking": MINT, "standing": BLUE}.get(label, MUTED)
        for i, h in enumerate([12, 25, 36, 21]):
            d.rounded_rectangle(
                (30 + i * 9, 38 - h / 2, 35 + i * 9, 38 + h / 2), 2, fill=MINT
            )
        text(82, 37, "STRIDE", 28, WHITE, True)
        text(225, 38, "Human activity recognition", 20, MUTED)
        text(
            1248,
            37,
            f"VIDEO   /   {int(t // 60):02}:{t % 60:05.2f}",
            19,
            WHITE,
            True,
            "rm",
        )
        w, h = frame.shape[1], frame.shape[0]
        scale = min(960 / w, 540 / h)
        dx, dy = (960 - round(w * scale)) // 2, 76 + (540 - round(h * scale)) // 2
        resized = cv2.resize(frame, (round(w * scale), round(h * scale)))
        canvas.paste(
            Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (dx, dy)
        )
        if pose is not None:
            xy, _, vis = pose
            pts = [
                tuple(p) for p in np.rint(xy * scale + [dx, dy]).astype(int).tolist()
            ]
            for a, b in EDGES:
                if min(vis[a], vis[b]) > 0.35:
                    d.line((pts[a], pts[b]), "#102136", 5)
                    d.line((pts[a], pts[b]), color, 3)
            for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                if vis[i] > 0.35:
                    d.circle(pts[i], 4, fill=WHITE, outline="#102136", width=1)
        d.rectangle((960, 76, 1280, 615), "#112236")
        text(988, 115, "CURRENT ACTIVITY", 15, MUTED, True)
        text(988, 162, label.title(), 39, color, True)
        text(
            988,
            206,
            {
                "standing": "Static posture",
                "walking": "Walking posture",
                "no pose": "Show the full body",
                "warming up": "Collecting frames",
            }[label],
            17,
        )
        d.line((988, 241, 1250, 241), GRID)
        text(988, 279, "WALKING SCORE", 15, MUTED, True)
        for j, (name, p, c) in enumerate(
            [("Frame", raw, MUTED), ("Smoothed", smooth, MINT)]
        ):
            y = 322 + j * 80
            text(988, y, name, 19)
            text(1250, y, "–" if p is None else f"{p:.2f}", 21, c, True, "rm")
            d.rounded_rectangle((988, y + 24, 1250, y + 32), 4, fill=GRID)
            if p is not None and p > 0.01:
                d.rounded_rectangle((988, y + 24, 988 + 262 * p, y + 32), 4, fill=c)
        text(988, 487, "RECENT SCORES   /   5 SEC", 15, MUTED, True)
        if raw is None:
            self.trace.clear()
        else:
            self.trace.append((t, raw, smooth))
        while self.trace and self.trace[0][0] < t - 5:
            self.trace.popleft()
        for y in [519, 554, 589]:
            d.line((988, y, 1250, y), GRID)
        if len(self.trace) > 1:
            for i, c in [(1, MUTED), (2, MINT)]:
                d.line(
                    [(1250 - (t - r[0]) * 52.4, 589 - r[i] * 70) for r in self.trace],
                    c,
                    2,
                )
        text(
            30,
            651,
            "MediaPipe Pose Lite   /   24 features   /   PyTorch MLP",
            19,
            WHITE,
            True,
        )
        text(
            30,
            690,
            credit
            or "Single-person inference   •   Keep shoulders, hips and feet in view.",
            16,
            MUTED,
        )
        text(1248, 662, "Standing", 17, BLUE, True, "rm")
        text(1248, 689, "Walking", 17, MINT, True, "rm")
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
