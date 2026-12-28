#!/usr/bin/env python3
"""
stick.py — a procedural stick-figure rig with a real joint hierarchy.

Why this exists
---------------
The composer (dag.py) produces structure. The renderer (wave21.py) produces
typography. Neither draws the character — and the character is the genre.

A stick figure is the most automatable art form there is: a pelvis, a spine,
two arms of two segments, two legs of two segments, and a head. Thirteen
primitives and a transform tree. That means the thing the genre's top channels
spend artists' time on can be generated from a seed.

This is forward kinematics, not mocap. Poses are authored as joint angles;
cycles are procedural. Everything is deterministic.

usage:
    python3 stick.py pose            # contact sheet of every pose
    python3 stick.py cycle           # walk-cycle contact sheet
    python3 stick.py rig --frames 40 # a real animation strip
    python3 stick.py json            # emit the rig for wave21
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ── palette grammar, measured from the reference videos ─────────────────────
PALETTE = {
    "field":   (110, 112, 109),
    "shadow":  (44, 40, 42),
    "accent":  (57, 62, 149),
    "hi":      (226, 234, 234),
    "ink":     (232, 234, 237),
}

# ── the rig ──────────────────────────────────────────────────────────────────
# Segment lengths are in "figure units" where 1.0 == full standing height.
BONE = {
    "pelvis_to_chest": 0.26,
    "chest_to_neck":   0.09,
    "neck_to_head":    0.07,
    "head_radius":     0.062,
    "upper_arm":       0.155,
    "fore_arm":        0.145,
    "upper_leg":       0.235,
    "shin":            0.225,
    "shoulder_w":      0.085,
    "hip_w":           0.055,
}

# poses: absolute angles in degrees, 0 = pointing DOWN (+y on screen)
# arms measured from shoulder, legs from hip
POSES: dict[str, dict] = {
    "stand": {
        "torso_tilt": 0, "head_tilt": 0,
        "arm_l": (-8, 6), "arm_r": (8, -6),
        "leg_l": (7, -3), "leg_r": (-5, 3),
    },
    "alert": {                      # head up, hands slightly out
        "torso_tilt": -3, "head_tilt": -8,
        "arm_l": (-38, 24), "arm_r": (38, -24),
        "leg_l": (10, -5), "leg_r": (-7, 4),
    },
    "reach": {                      # arm overhead — the classic "survivor" pose
        "torso_tilt": -6, "head_tilt": -14,
        "arm_l": (-150, -18), "arm_r": (-158, -10),
        "leg_l": (12, -8), "leg_r": (-8, 6),
    },
    "crouch": {
        "torso_tilt": 22, "head_tilt": -14,
        "arm_l": (-46, 62), "arm_r": (46, -62),
        "leg_l": (58, -88), "leg_r": (52, -82),
    },
    "brace": {                      # pushing a door
        "torso_tilt": 14, "head_tilt": -6,
        "arm_l": (-74, -66), "arm_r": (-70, -62),
        "leg_l": (22, -14), "leg_r": (-14, 10),
    },
    "collapse": {
        "torso_tilt": 62, "head_tilt": -22,
        "arm_l": (-96, -70), "arm_r": (88, 74),
        "leg_l": (72, -54), "leg_r": (64, -48),
    },
    "listen": {                     # ear to a door
        "torso_tilt": 4, "head_tilt": -22,
        "arm_l": (-52, 96), "arm_r": (10, -4),
        "leg_l": (8, -3), "leg_r": (-6, 3),
    },
    "point": {
        "torso_tilt": -2, "head_tilt": -6,
        "arm_l": (-92, -84), "arm_r": (12, -8),
        "leg_l": (12, -5), "leg_r": (-8, 4),
    },
}


def _rad(d: float) -> float:
    return math.radians(d)


def _chain(origin, lengths, angles_deg):
    """Forward kinematics along a chain of segments. Returns joint positions."""
    pts = [np.array(origin, dtype=float)]
    x, y = origin
    a = 0.0
    for L, ang in zip(lengths, angles_deg):
        a += _rad(ang)
        x += L * math.sin(a)
        y += L * math.cos(a)
        pts.append(np.array([x, y]))
    return pts


def solve(pose: dict, scale: float, flip: bool = False) -> dict:
    """Pose dict -> joint positions in pixel space."""
    b = BONE
    sx = -1 if flip else 1

    pelvis = np.array([0.0, 0.5 * scale])          # mid-figure
    tilt = pose["torso_tilt"]
    chest = pelvis + np.array([math.sin(_rad(tilt)) * b["pelvis_to_chest"] * scale,
                               -math.cos(_rad(tilt)) * b["pelvis_to_chest"] * scale])
    neck = chest + np.array([math.sin(_rad(tilt)) * b["chest_to_neck"] * scale,
                             -math.cos(_rad(tilt)) * b["chest_to_neck"] * scale])
    head_t = tilt + pose["head_tilt"]
    head_c = neck + np.array([math.sin(_rad(head_t)) * b["neck_to_head"] * scale,
                              -math.cos(_rad(head_t)) * b["neck_to_head"] * scale])

    shoulder_l = chest + np.array([-sx * b["shoulder_w"] * scale, 0])
    shoulder_r = chest + np.array([sx * b["shoulder_w"] * scale, 0])
    hip_l = pelvis + np.array([-sx * b["hip_w"] * scale, 0])
    hip_r = pelvis + np.array([sx * b["hip_w"] * scale, 0])

    arm_l = _chain(shoulder_l,
                   [b["upper_arm"] * scale, b["fore_arm"] * scale], pose["arm_l"])
    arm_r = _chain(shoulder_r,
                   [b["upper_arm"] * scale, b["fore_arm"] * scale], pose["arm_r"])
    leg_l = _chain(hip_l,
                   [b["upper_leg"] * scale, b["shin"] * scale], pose["leg_l"])
    leg_r = _chain(hip_r,
                   [b["upper_leg"] * scale, b["shin"] * scale], pose["leg_r"])

    return {"pelvis": pelvis, "chest": chest, "neck": neck, "head": head_c,
            "arm_l": arm_l, "arm_r": arm_r, "leg_l": leg_l, "leg_r": leg_r,
            "shoulder_l": shoulder_l, "shoulder_r": shoulder_r,
            "hip_l": hip_l, "hip_r": hip_r}


# ── procedural cycles ────────────────────────────────────────────────────────

def walk_cycle(phase: float, scale: float, flip: bool = False) -> dict:
    """Hildebrand-ish lateral-sequence walk, purely from phase in [0,1)."""
    p = (phase % 1.0)
    amp = 26.0
    bend = 16.0
    s = math.sin(2 * math.pi * p)

    def leg(ph):
        a = math.sin(2 * math.pi * ph)
        return (-bend - amp * a, bend + amp * a * 0.55)

    def arm(ph):
        a = math.sin(2 * math.pi * ph)
        return (-amp * 0.55 * a - 6, amp * 0.55 * a + 6)

    pose = {
        "torso_tilt": 2.5 * s,
        "head_tilt": -1.5 * math.sin(2 * math.pi * p + 0.6),
        "arm_l": arm(p),
        "arm_r": arm(p + 0.5),
        "leg_l": leg(p),
        "leg_r": leg(p + 0.5),
    }
    # vertical bob — twice per stride
    pose["_bob"] = -0.018 * math.cos(4 * math.pi * p)
    return solve(pose, scale, flip)


def idle_cycle(phase: float, scale: float, flip: bool = False) -> dict:
    """Breathing + weight shift. Subtle. The genre's default 'motion'."""
    p = phase % 1.0
    br = math.sin(2 * math.pi * p)
    pose = {
        "torso_tilt": 1.2 * br,
        "head_tilt": -2.0 * br + 1.0,
        "arm_l": (-8 + 3 * br, 6 - 2 * br),
        "arm_r": (8 - 3 * br, -6 + 2 * br),
        "leg_l": (4 + 1.5 * br, -4),
        "leg_r": (-4 - 1.5 * br, 4),
    }
    pose["_bob"] = 0.004 * br
    return solve(pose, scale, flip)


CYCLES = {"walk": walk_cycle, "idle": idle_cycle}


# ── drawing ──────────────────────────────────────────────────────────────────

def draw_figure(d: ImageDraw.ImageDraw, r: dict, ox: float, oy: float,
                lw: float, color, accent, ground: float | None = None,
                shadow: bool = True, scale: float = 1.0) -> None:
    b = BONE
    if shadow and ground is not None:
        h = max(0.0, min(1.0, (ground - oy - r["pelvis"][1]) / max(scale, 1e-6)))
        sw = max(8.0, scale * 0.075 * (1 - 0.4 * h))
        d.ellipse([ox - sw, ground - 6, ox + sw, ground + 6],
                  fill=(18, 16, 18, 80))

    def P(p):
        return (ox + p[0], oy + p[1])

    def limb(pts, c, width):
        d.line([P(p) for p in pts], fill=c, width=int(width), joint="curve")

    limb([r["pelvis"], r["chest"], r["neck"]], color, lw * 1.1)
    d.line([P(r["shoulder_l"]), P(r["shoulder_r"])], fill=color, width=int(lw))
    d.line([P(r["hip_l"]), P(r["hip_r"])], fill=color, width=int(lw))
    limb(r["arm_l"], color, lw)
    limb(r["arm_r"], color, lw)
    limb(r["leg_l"], color, lw * 1.05)
    limb(r["leg_r"], color, lw * 1.05)

    # head radius is a BONE length in figure units — it scales with the rig,
    # not with line width. (It was `head_radius * lw / 5`, which rendered a
    # sub-pixel dot.)
    hr = b["head_radius"] * scale
    hx, hy = P(r["head"])
    # ── the head is a HEAD; the accent is a BEANIE worn on it ──────────────
    # The whole head was filled with the accent, which made the figure read as
    # a cartoon rather than a stick figure, and broke the measured rule that
    # the one saturated hue is a GARMENT. Every reference wears a ribbed beanie
    # or a flat cap over a pale head: the hue is worn, not painted.
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=color,
              outline=color, width=max(1, int(lw * .7)))
    # the beanie: a dome over the top of the head plus a folded brim band
    dome = hr * 1.06
    d.chord([hx - dome, hy - dome * 1.16, hx + dome, hy + hr * 0.66],
            180, 360, fill=accent)
    d.rectangle([hx - dome * 1.04, hy - hr * 0.34, hx + dome * 1.04,
                  hy - hr * 0.02], fill=accent)


def place(r: dict, cx: float, ground: float, scale: float) -> tuple[float, float]:
    """Return (ox, oy) so the figure is centred on cx and its lowest foot rests
    on `ground`. Poses change foot height, so anchoring the pelvis instead
    makes the figure bob — which reads as skating."""
    lowest = max(r["leg_l"][-1][1], r["leg_r"][-1][1])
    oy = ground - lowest
    ox = cx - r["pelvis"][0]
    return ox, oy


def figure_bounds(r: dict) -> tuple[float, float, float, float]:
    pts = ([r["pelvis"], r["chest"], r["neck"], r["head"]]
           + list(r["arm_l"]) + list(r["arm_r"])
           + list(r["leg_l"]) + list(r["leg_r"]))
    a = np.array(pts)
    return (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max())


# ── outputs ──────────────────────────────────────────────────────────────────

def sheet_poses(out: Path, cols: int = 4) -> Path:
    names = list(POSES)
    rows = math.ceil(len(names) / cols)
    tw, th = 460, 700
    img = Image.new("RGB", (cols * tw, rows * th), PALETTE["field"])
    d = ImageDraw.Draw(img, "RGBA")
    scale = 470.0
    for i, n in enumerate(names):
        row, col = divmod(i, cols)
        rig = solve(POSES[n], scale)
        ground = row * th + th - 90
        ox, oy = place(rig, col * tw + tw / 2, ground, scale)
        draw_figure(d, rig, ox, oy, 8, PALETTE["ink"], PALETTE["accent"],
                    ground=ground, scale=scale)
        d.line([(col * tw + 40, ground), (col * tw + tw - 40, ground)],
               fill=(255, 255, 255, 40), width=2)
        d.text((col * tw + 16, row * th + 16), n.upper(), fill=PALETTE["hi"])
    img.save(out, quality=92)
    return out


def sheet_cycle(out: Path, cycle: str = "walk", n: int = 8) -> Path:
    fn = CYCLES[cycle]
    tw, th = 340, 700
    img = Image.new("RGB", (n * tw, th), PALETTE["field"])
    d = ImageDraw.Draw(img, "RGBA")
    scale = 480.0
    for i in range(n):
        rig = fn(i / n, scale)
        ground = th - 80
        ox, oy = place(rig, i * tw + tw / 2, ground, scale)
        draw_figure(d, rig, ox, oy, 8, PALETTE["ink"], PALETTE["accent"],
                    ground=ground, scale=scale)
        d.line([(i * tw + 30, ground), (i * tw + tw - 30, ground)],
               fill=(255, 255, 255, 40), width=2)
        d.text((i * tw + 14, 16), f"{(i/n)*100:3.0f}%", fill=PALETTE["hi"])
    img.save(out, quality=92)
    return out


def rig_strip(out: Path, cycle: str = "walk", n: int = 48,
              w: int = 1280, h: int = 720) -> Path:
    """A real animation: n frames across one cycle, on the measured palette."""
    fn = CYCLES[cycle]
    img = Image.new("RGB", (w, h), PALETTE["field"])
    d = ImageDraw.Draw(img, "RGBA")
    cellw = w // n
    scale = h * 0.62
    for i in range(n):
        strip = Image.new("RGB", (cellw, h), PALETTE["field"])
        sd = ImageDraw.Draw(strip, "RGBA")
        rig = fn(i / n, scale)
        ground = h * 0.86
        ox, oy = place(rig, cellw / 2, ground, scale)
        draw_figure(sd, rig, ox, oy, 5, PALETTE["ink"], PALETTE["accent"],
                    ground=ground, scale=scale)
        img.paste(strip, (i * cellw, 0))
    d.line([(0, h * 0.86), (w, h * 0.86)], fill=PALETTE["accent"], width=2)
    d.text((14, h - 40), f"{cycle} cycle · {n} frames · procedural FK · deterministic",
           fill=PALETTE["hi"])
    img.save(out, quality=94)
    return out


def emit_json(out: Path) -> Path:
    """Hand the rig to wave21 as a scene type."""
    payload = {"schema": "wave21.rig/1", "bones": BONE, "poses": POSES,
               "cycles": list(CYCLES), "palette": {k: list(v) for k, v in PALETTE.items()}}
    out.write_text(json.dumps(payload, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pose", "cycle", "rig", "json"])
    ap.add_argument("--out", default="output")
    ap.add_argument("--kind", default="walk", choices=sorted(CYCLES))
    ap.add_argument("--frames", type=int, default=48)
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    if a.cmd == "pose":
        print(sheet_poses(o / "rig_poses.jpg"))
    elif a.cmd == "cycle":
        print(sheet_cycle(o / f"rig_{a.kind}_cycle.jpg", a.kind))
    elif a.cmd == "rig":
        print(rig_strip(o / f"rig_{a.kind}_strip.jpg", a.kind, a.frames))
    else:
        print(emit_json(Path(__file__).resolve().parent.parent / "styles" / "rig.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())