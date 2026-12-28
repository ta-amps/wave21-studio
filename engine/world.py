#!/usr/bin/env python3
"""
world.py — procedural environments for the survival genre.

The composer produces structure. The rig produces the figure. There was no
place. The references spend half their frame on the place, so this is the
layer that decides whether the output reads as a survival story or as a
diagram.

Everything here is procedural and deterministic — a seed produces the same
room every time, so an episode is reproducible and a "location" is a data
value, not an asset.

Design constraints, taken from the measured reference frames:
  · desaturated warm grey field, near-black shadow, ONE cold blue accent
  · 98% of shots are static — so the world is composed, not animated
  · one light source, falloff into the corners
  · flat silhouettes read better than detail at 98% static

usage:
    python3 world.py sheet --kind stairwell
    python3 world.py all            # contact sheet of every environment
    python3 world.py json            # the environment catalogue
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# ── the measured palette ─────────────────────────────────────────────────────
FIELD = (110, 112, 109)
SHADOW = (44, 40, 42)
ACCENT = (57, 62, 149)
HI = (226, 234, 234)
RULE = (74, 71, 68)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ── primitives ───────────────────────────────────────────────────────────────

def vertical_field(w: int, h: int, top, bot, seed: int) -> Image.Image:
    """The base wash. Never pure black, never pure white."""
    ramp = np.linspace(0, 1, h)[:, None]
    col = (np.array(top, float)[None, None, :] * (1 - ramp[:, :, None])
           + np.array(bot, float)[None, None, :] * ramp[:, :, None])
    img = Image.fromarray(np.repeat(col.astype(np.uint8), w, axis=1), "RGB")
    # faint vertical banding = a wall, not a void
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed)
    x = 0
    while x < w:
        wd = int(r.integers(60, 160))
        d.rectangle([x, 0, x + wd, h], fill=(255, 255, 255, int(r.integers(2, 7))))
        x += wd
    return img


def pool_light(img: Image.Image, cx: float, cy: float, radius: float,
               strength: float = 0.26, color=HI) -> Image.Image:
    """One light source. Everything else falls off.

    strength was 0.45, which composited near-white HI across the middle of
    every frame. The measured palette is a warm-grey FIELD against a near-black
    SHADOW, and at 0.45 the field had no shadow in it — the whole render came
    out flat mid-grey with nothing for the type to sit against. The references
    have contrast; this did not.
    """
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    steps = 26
    for i in range(steps, 0, -1):
        rr = radius * i / steps
        d.ellipse([cx - rr, cy - rr * 0.78, cx + rr, cy + rr * 0.78],
                  fill=int(255 * (1 - i / steps) ** 0.6 * strength))
    mask = mask.filter(ImageFilter.GaussianBlur(w * 0.05))
    return Image.composite(Image.new("RGB", (w, h), color), img, mask)


def vignette(img: Image.Image, amount: float = 0.55) -> Image.Image:
    w, h = img.size
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).ellipse([-w * .18, -h * .22, w * 1.18, h * 1.22], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(w * .10))
    m = m.point(lambda v: int(255 - (255 - v) * amount))
    dark = Image.new("RGB", (w, h), SHADOW)
    return Image.composite(img, dark, m)


def horizon(img: Image.Image, y: float, weight: int = 3) -> Image.Image:
    d = ImageDraw.Draw(img, "RGBA")
    d.line([(0, y), (img.width, y)], fill=SHADOW + (200,), width=weight)
    return img


def silhouette(img: Image.Image, pts, fill=SHADOW, alpha: int = 235) -> None:
    ImageDraw.Draw(img, "RGBA").polygon(pts, fill=fill + (alpha,))


def crate(img, x, y, s, seed, accent=False):
    d = ImageDraw.Draw(img, "RGBA")
    col = SHADOW + (230,)
    d.rectangle([x, y - s, x + s * 1.25, y], fill=col)
    d.line([(x, y - s), (x + s * 1.25, y)], fill=HI + (70,), width=max(1, int(s * .04)))
    d.line([(x + s * .62, y - s), (x + s * .62, y)], fill=HI + (40,), width=max(1, int(s * .03)))
    if accent:
        d.rectangle([x + s * .2, y - s * .78, x + s * 1.05, y - s * .62],
                    fill=ACCENT + (220,))


def shelf(img, x, y, w, rows, seed):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x, y - rows * 34, x + w, y], fill=SHADOW + (225,))
    r = _rng(seed)
    for i in range(rows):
        yy = y - (i + 1) * 34
        d.line([(x, yy), (x + w, yy)], fill=HI + (55,), width=2)
        n = int(r.integers(2, 6))
        for j in range(n):
            xx = x + 12 + (w - 30) * (j + .4) / n
            bh = int(r.integers(14, 27))
            bw = int(r.integers(9, 20))
            c = ACCENT + (200,) if r.random() < .12 else HI + (int(r.integers(35, 90)),)
            d.rectangle([xx, yy - bh, xx + bw, yy - 2], fill=c)


def window_frame(img, x, y, w, h, lit=True, seed=0):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x, y, x + w, y + h], fill=(HI if lit else SHADOW) + (26 if lit else 200,))
    t = max(3, int(w * .035))
    d.rectangle([x, y, x + w, y + h], outline=SHADOW + (240,), width=t)
    d.line([(x + w / 2, y), (x + w / 2, y + h)], fill=SHADOW + (200,), width=t)
    d.line([(x, y + h / 2), (x + w, y + h / 2)], fill=SHADOW + (200,), width=t)


def door(img, x, y, w, h, open_gap=0.0):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x, y - h, x + w, y], fill=(14, 12, 14, 255))
    d.rectangle([x + w * (1 - open_gap), y - h, x + w, y], fill=SHADOW + (245,))
    d.rectangle([x - 6, y - h - 10, x + w + 6, y - h], fill=SHADOW + (245,))


def rain(img: Image.Image, n: int = 220, seed: int = 0, slant: float = 0.28):
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed)
    w, h = img.size
    for _ in range(n):
        x = r.integers(-w // 4, w)
        y = r.integers(0, h)
        L = int(r.integers(26, 80))
        d.line([(x, y), (x - L * slant, y + L)], fill=HI + (int(r.integers(28, 74)),), width=2)
    return img


def dust(img: Image.Image, n: int = 260, seed: int = 0):
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed)
    w, h = img.size
    for _ in range(n):
        x, y = r.integers(0, w), r.integers(0, h)
        s = int(r.integers(1, 4))
        d.ellipse([x, y, x + s, y + s], fill=HI + (int(r.integers(12, 44)),))
    return img


def snow(img, n=260, seed=0):
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed)
    w, h = img.size
    for _ in range(n):
        x, y = r.integers(0, w), r.integers(0, h)
        s = int(r.integers(2, 6))
        d.ellipse([x, y, x + s, y + s], fill=HI + (int(r.integers(40, 110)),))
    return img


def grate(img, x, y, w, h, seed):
    """A dark opening with light lines — reads as depth cheaply."""
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x, y, x + w, y + h], fill=(10, 9, 11, 255))
    n = max(2, int(w / max(10, h * .16)))
    for i in range(1, n):
        xx = x + w * i / n
        d.line([(xx, y), (xx, y + h)], fill=SHADOW + (150,),
               width=max(1, int(w // 90)))


# ── environments ─────────────────────────────────────────────────────────────

def env_interior_room(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    horizon(img, h * .74, weight=3)
    window_frame(img, w * .06, h * .20, w * .21, h * .34, lit=True, seed=seed)
    door(img, w * .74, h * .74, w * .16, h * .46)
    shelf(img, w * .40, h * .74, w * .22, 4, seed)
    crate(img, w * .30, h * .74, h * .10, seed, accent=(seed % 3 == 0))
    return img


def env_stairwell(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = w * .5, h * .52
    # receding flights toward a dark landing
    d.rectangle([w * .30, h * .42, w * .70, h * .74], fill=(12, 11, 13, 255))
    steps = 11
    for i in range(steps):
        t = i / steps
        t2 = (i + 1) / steps
        yy = h * .74 - t * h * .34
        half = (w * .34) * (1 - t * .72)
        d.rectangle([cx - half, yy, cx + half, yy + h * .012],
                    fill=HI + (int(70 * (1 - t)),))
        d.line([(cx - half, yy), (cx + half, yy)], fill=SHADOW + (220,),
               width=max(2, int(h * .006)))
    for s in (-1, 1):
        x0 = cx + s * w * .34
        d.line([(x0, h * .74), (x0 - s * w * .22, h * .40)], fill=SHADOW + (235,),
               width=max(3, int(h * .009)))
    d.line([(cx, h * .40), (cx - w * .22, h * .18)], fill=SHADOW + (235,),
           width=max(3, int(h * .009)))
    d.line([(cx, h * .40), (cx + w * .22, h * .18)], fill=SHADOW + (235,),
           width=max(3, int(h * .009)))
    grate(img, w * .36, h * .20, w * .28, h * .20, seed)
    return img


def env_shelf_unit(img, seed):
    w, h = img.size
    shelf(img, w * .16, h * .88, w * .68, 6, seed)
    d = ImageDraw.Draw(img, "RGBA")
    # one cold-blue object per shelf — the measured grammar
    r = _rng(seed)
    for i in range(6):
        yy = h * .88 - (i + 1) * (h * .088)
        d.rectangle([w * .18, yy - h * .022, w * .22, yy - h * .004], fill=ACCENT + (215,))
    return img


def env_corridor(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    vx, vy = w * .5, h * .46
    d.rectangle([vx - w * .035, vy - h * .05, vx + w * .035, vy + h * .05],
                fill=(228, 226, 214, 235))
    for i in range(7, 0, -1):
        t = i / 7
        hw, hh = w * .5 * t, h * .5 * t
        g = int(24 + 120 * (1 - t) ** 1.5)
        d.rectangle([vx - hw, vy - hh * .62, vx - hw + w * .035, vy + hh],
                    fill=SHADOW + (g + 60,))
        d.rectangle([vx + hw - w * .035, vy - hh * .62, vx + hw, vy + hh],
                    fill=SHADOW + (g + 60,))
        d.rectangle([vx - hw, vy - hh * .62, vx + hw, vy - hh * .62 + h * .035],
                    fill=SHADOW + (g + 40,))
        d.rectangle([vx - hw, vy + hh - h * .035, vx + hw, vy + hh],
                    fill=SHADOW + (g + 90,))
    return img


def env_exterior_street(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    horizon(img, h * .80, weight=4)
    r = _rng(seed)
    x = 0
    while x < w:
        bw = int(r.integers(w * .06, w * .17))
        bh = int(r.integers(h * .12, h * .46))
        g = int(r.integers(20, 66))
        d.rectangle([x, h * .80 - bh, x + bw, h * .80], fill=SHADOW + (g + 120,))
        for wy in range(int(bh / (h * .055))):
            for wx in range(int(bw / (w * .03))):
                if r.random() < .17:
                    c = ACCENT + (200,) if r.random() < .1 else HI + (int(r.integers(20, 70)),)
                    d.rectangle([x + 8 + wx * w * .03, h * .80 - bh + 10 + wy * h * .055,
                                 x + 8 + wx * w * .03 + w * .014,
                                 h * .80 - bh + 10 + wy * h * .055 + h * .022], fill=c)
        x += bw + int(r.integers(4, 22))
    d.rectangle([0, h * .80, w, h], fill=(26, 24, 26, 255))
    return img


def env_roof(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed)
    horizon(img, h * .68, weight=4)
    x = 0
    while x < w:
        bw = int(r.integers(w * .05, w * .13))
        bh = int(r.integers(h * .04, h * .22))
        d.rectangle([x, h * .68 - bh, x + bw, h * .68],
                    fill=SHADOW + (int(r.integers(30, 80)) + 110,))
        x += bw + int(r.integers(6, 30))
    d.rectangle([0, h * .68, w, h], fill=(34, 32, 34, 255))
    for i in range(6):
        d.line([(0, h * (.74 + i * .045)), (w, h * (.74 + i * .045))],
               fill=SHADOW + (180,), width=3)
    # one cold-blue light on the far roofline
    d.rectangle([w * .72, h * .60, w * .735, h * .63], fill=ACCENT + (225,))
    return img


def env_basement(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, w, h * .16], fill=(20, 18, 20, 255))
    d.line([(0, h * .16), (w, h * .16)], fill=SHADOW + (240,), width=5)
    horizon(img, h * .82, weight=3)
    r = _rng(seed)
    for i in range(3):
        yy = h * .26 + i * h * .055
        d.line([(w * .06, yy), (w * .94, yy)], fill=SHADOW + (200,), width=int(h * .012))
        for k in range(4):
            xx = w * (.14 + k * .24)
            d.line([(xx, yy), (xx + w * .012, yy + h * .055)], fill=SHADOW + (150,), width=4)
    shelf(img, w * .60, h * .82, w * .30, 3, seed)
    grate(img, w * .08, h * .30, w * .22, h * .18, seed)
    return img


def env_tunnel(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = w * .5, h * .48
    for i in range(8, 0, -1):
        t = i / 8
        hw, hh = w * .62 * t, h * .70 * t
        g = int(18 + 150 * (1 - t) ** 1.4)
        d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh],
                    outline=SHADOW + (g + 70,), width=max(3, int(h * .012 * t) + 2))
    d.ellipse([cx - w * .045, cy - h * .05, cx + w * .045, cy + h * .05],
              fill=(214, 212, 198, 220))
    return img


def env_warehouse(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    horizon(img, h * .78, weight=3)
    for i in range(5):
        x = w * (.04 + i * .2)
        d.line([(x, h * .78), (x, 0)], fill=SHADOW + (185,), width=4)
        d.line([(x, h * .78), (x + w * .085, 0)], fill=SHADOW + (110,), width=3)
    r = _rng(seed)
    for i in range(9):
        x = w * r.uniform(.05, .88)
        y = h * (.60 + r.uniform(0, .16))
        s = h * r.uniform(.07, .15)
        d.rectangle([x, y - s, x + s * 1.5, y], fill=SHADOW + (int(r.integers(70, 150)),))
        if r.random() < .16:
            d.rectangle([x + s * .3, y - s * .7, x + s * 1.2, y - s * .55], fill=ACCENT + (215,))
    return img


def env_open_ground(img, seed):
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    horizon(img, h * .62, weight=3)
    r = _rng(seed)
    for i in range(14):
        x = r.integers(0, w)
        bh = int(r.integers(h * .03, h * .13))
        d.line([(x, h * .62), (x + int(r.integers(-8, 8)), h * .62 - bh)],
               fill=SHADOW + (int(r.integers(60, 150)),), width=3)
    d.rectangle([0, h * .62, w, h], fill=(38, 36, 36, 255))
    for i in range(9):
        yy = h * (.66 + i * .04)
        d.line([(0, yy), (w, yy)], fill=SHADOW + (150,), width=2)
    return img


def env_frozen_crowd(img, seed):
    """A street of people frozen mid-stride.

    Family A content layer, not an engine change. The engine never knew what a
    zombie was; it draws whatever environment name a beat carries. This exists
    to prove that: a brand-new premise needs a world renderer, not code.

    The horror is the asymmetry of limb angle — every figure is caught at a
    different point in a walk cycle, so nothing lines up and nothing is still.
    """
    import math as _m
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    r = _rng(seed + 91)
    # a skyline behind them, or they read as a diagram rather than a street
    sx = -30
    while sx < w:
        bw = int(r.integers(w * .05, w * .14))
        bh = int(r.integers(h * .10, h * .40))
        d.rectangle([sx, h * .78 - bh, sx + bw, h * .78],
                    fill=(58, 56, 54, 235))
        for wy in range(2, max(2, bh // int(h * .06))):
            for wx in range(1, max(1, bw // int(w * .035))):
                if r.random() < .22:
                    d.rectangle([sx + 7 + wx * int(w * .035),
                                 h * .78 - bh + 10 + wy * int(h * .06),
                                 sx + 7 + wx * int(w * .035) + int(w * .014),
                                 h * .78 - bh + 10 + wy * int(h * .06) + int(h * .022)],
                                fill=HI + (int(r.integers(30, 80)),))
        sx += bw + int(r.integers(4, 18))
    horizon(img, h * .78, weight=3)
    # receding ranks: further = smaller, higher, dimmer
    for rank in range(5):
        t = rank / 4
        gy = h * (.78 - t * .16)
        n = int(7 + t * 9)
        sc = 0.42 + (1 - t) * 0.58
        lw = max(2, int(h * .008 * sc))
        for i in range(n):
            cx = w * ((i + .5) / n + (r.random() - .5) * .05)
            base = gy + (r.random() - .5) * h * .02
            ph = r.random() * 2 * _m.pi          # each person frozen at their own point
            sh = int(30 + 96 * sc)
            col = (30, 27, 28, 205 + int(45 * (1 - t)))
            # legs splayed at different phases — this is the whole image
            a1, a2 = ph, ph + _m.pi * (.5 + r.random() * .5)
            for ang in (a1, a2):
                lx = cx + _m.cos(ang) * sh * .55
                ly = base + abs(_m.sin(ang)) * sh * .30
                d.line([(cx, base - sh), (lx, ly)], fill=col, width=lw)
            # torso + head, always vertical: nothing is falling over
            tx, ty = cx, base - sh
            d.line([(tx, ty), (tx, ty - sh * .62)], fill=col, width=int(lw * 1.25))
            hr = sh * .17
            d.ellipse([tx - hr, ty - sh * .62 - hr * 2, tx + hr, ty - sh * .62], fill=col)
            # arms out at inconsistent angles
            for s in (-1, 1):
                ang = ph * s + r.random()
                d.line([(tx, ty - sh * .48),
                        (tx + s * abs(_m.cos(ang)) * sh * .42,
                         ty - sh * .48 + abs(_m.sin(ang)) * sh * .30)],
                       fill=col, width=lw)
            # one cold-blue head per rank, so the accent rule survives
            if r.random() < .07:
                d.ellipse([tx - hr, ty - sh * .62 - hr * 2, tx + hr, ty - sh * .62],
                          fill=ACCENT + (215,))
    d.rectangle([0, h * .78, w, h], fill=(26, 24, 24, 255))
    for i in range(8):
        yy = h * .80 + i * (h * .024)
        d.line([(0, yy), (w, yy)], fill=SHADOW + (170,), width=2)
    return img


ENVS = {
    "interior_room": env_interior_room,
    "stairwell":     env_stairwell,
    "shelf_unit":    env_shelf_unit,
    "corridor":      env_corridor,
    "exterior_street": env_exterior_street,
    "roof":          env_roof,
    "basement":      env_basement,
    "tunnel":        env_tunnel,
    "warehouse":     env_warehouse,
    "open_ground":   env_open_ground,
    "frozen_crowd":  env_frozen_crowd,
}

# what each environment is FOR — a beat's mood picks one
MOODS = {
    "safe":      (["interior_room", "shelf_unit", "corridor"], None, None),
    "climbing":  (["stairwell"], "dust", None),
    "trapped":   (["basement", "tunnel", "corridor"], "dust", None),
    "exposed":   (["roof", "exterior_street", "open_ground"], "rain", None),
    "weather":   (["roof", "exterior_street", "open_ground"], "snow", None),
    "searching": (["warehouse", "shelf_unit"], "dust", None),
    "fleeing":   (["corridor", "stairwell"], "dust", None),
    "aftermath": (["exterior_street", "open_ground"], "dust", None),
    "frozen":      (["frozen_crowd"], "snow", None),
}

LIGHT = {
    "interior_room": (0.5, 0.32, 0.75), "stairwell": (0.5, 0.40, 0.55),
    "shelf_unit": (0.5, 0.34, 0.70), "corridor": (0.5, 0.46, 0.45),
    "exterior_street": (0.30, 0.16, 1.10), "roof": (0.72, 0.22, 1.00),
    "basement": (0.34, 0.30, 0.48), "tunnel": (0.5, 0.48, 0.40),
    "warehouse": (0.42, 0.24, 0.85), "open_ground": (0.62, 0.20, 1.20),
    "frozen_crowd": (0.5, 0.30, 1.05),
}


def build(kind: str, seed: int, w: int = 1280, h: int = 720,
          weather: str | None = None) -> Image.Image:
    # the field is warm grey but it is a FIELD, not a highlight: darker than
    # before at the top so the one light source has somewhere to read against
    img = vertical_field(w, h, tuple(int(c * 0.86) for c in FIELD),
                         tuple(int(c * 0.40) for c in FIELD), seed)
    img = ENVS[kind](img, seed)
    if weather == "rain":
        img = rain(img, int(w * h / 5200), seed)
    elif weather == "snow":
        img = snow(img, int(w * h / 5200), seed)
    elif weather == "dust":
        img = dust(img, int(w * h / 7000), seed)
    lx, ly, lr = LIGHT.get(kind, (0.5, 0.35, 0.7))
    img = pool_light(img, w * lx, h * ly, w * lr)
    return vignette(img, 0.68)


def render(kind: str, seed: int = 0, weather: str | None = None,
           w: int = 1280, h: int = 720) -> Image.Image:
    return build(kind, seed, w, h, weather)


# ── outputs ──────────────────────────────────────────────────────────────────

def sheet(out: Path, cols: int = 5) -> Path:
    names = list(ENVS)
    rows = math.ceil(len(names) / cols)
    tw, th = 420, 236
    img = Image.new("RGB", (cols * tw, rows * th), (20, 20, 22))
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15)
    except Exception:
        f = None
    for i, n in enumerate(names):
        r, c = divmod(i, cols)
        img.paste(build(n, seed=i + 1, w=tw, h=th).resize((tw, th)), (c * tw, r * th))
        d.text((c * tw + 8, r * th + th - 20), n.upper(), fill=(240, 240, 240), font=f)
    img.save(out, quality=92)
    return out


def catalogue(out: Path) -> Path:
    payload = {
        "schema": "wave21.world/1",
        "palette": {"field": FIELD, "shadow": SHADOW, "accent": ACCENT,
                    "hi": HI, "rule": RULE},
        "environments": sorted(ENVS),
        "moods": {k: {"envs": v[0], "weather": v[1]} for k, v in MOODS.items()},
        "note": "Every environment is procedural. seed -> identical frame.",
    }
    out.write_text(json.dumps(payload, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "all", "json", "one"])
    ap.add_argument("--out", default="output")
    ap.add_argument("--kind", default="stairwell")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--weather", default=None)
    a = ap.parse_args()
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    if a.cmd == "all":
        print(sheet(o / "world_sheet.jpg"))
    elif a.cmd == "json":
        print(catalogue(Path(__file__).resolve().parent.parent / "styles" / "world.json"))
    else:
        print(render(a.kind, a.seed, a.weather).save(o / f"world_{a.kind}.jpg", quality=93))