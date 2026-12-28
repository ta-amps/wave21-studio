"""Wave 21 scene library and frame scheduling."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
OUTPUT = ROOT / "output"
STYLES = ROOT / "styles"
EPISODES = ROOT / "episodes"

SCHEMA_EPISODE = "wave21.episode/1"
SCHEMA_STYLE = "wave21.style/1"


# ─────────────────────────────────────────────────────────────────────────────
# 1. PREFLIGHT — the gate that would have saved Episode 36
# ─────────────────────────────────────────────────────────────────────────────

FONT_REGISTRY: dict[str, str] = {
    "display":   "/System/Library/Fonts/HelveticaNeue.ttc",
    "body":      "/System/Library/Fonts/HelveticaNeue.ttc",
    "mono":      "/System/Library/Fonts/Menlo.ttc",
    "serif":     "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "didot":     "/System/Library/Fonts/Supplemental/Didot.ttc",
    "baskerville": "/System/Library/Fonts/Supplemental/Baskerville.ttc",
    "snell":     "/System/Library/Fonts/Supplemental/SnellRoundhand.ttc",
    "optima":    "/System/Library/Fonts/Optima.ttc",
    "avenir":    "/System/Library/Fonts/Avenir Next.ttc",
    "charter":   "/System/Library/Fonts/Supplemental/Charter.ttc",
    "academy":   "/System/Library/Fonts/Supplemental/Academy Engraved LET Fonts.ttf",
    "futura":    "/System/Library/Fonts/Supplemental/Futura.ttc",
    "copperplate": "/System/Library/Fonts/Supplemental/Copperplate.ttc",
}

DEFAULT_STYLE: dict = {
    "schema": SCHEMA_STYLE,
    "id": "specsheet",
    "palette": {
        "bg": "#0e1116", "surface": "#1a1f27", "ink": "#e6edf3",
        "ink_dim": "#8b949e", "accent": "#7ee787", "rule": "#30363d",
        "reject": "#f85149", "accept": "#3fb950",
    },
    "motion": {"transition": "fade", "easing": "cubic_out", "entry_ms": 120,
               "exit_ms": 80, "camera": "static", "grain": 0.0,
               "vignette": 0.0, "scanlines": False},
    "typography": {"display": "Helvetica Neue", "body": "Helvetica Neue",
                   "mono": "Menlo", "serif": "Didot"},
    "layout": {"safe_area": 0.07, "grid": 12, "baseline": 8},
    "audio": {"score_seed": 1, "mood": "focus", "bed_gain_db": -26},
    "seed": 1,
}


def load_style(style_id: str | None) -> dict:
    st = json.loads(json.dumps(DEFAULT_STYLE))          # deep copy
    if not style_id:
        return st
    p = STYLES / f"{style_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"style not found: {p}")
    user = json.loads(p.read_text())
    for key, val in user.items():
        if isinstance(val, dict) and isinstance(st.get(key), dict):
            st[key].update(val)
        else:
            st[key] = val
    st["id"] = style_id
    return st


# ─────────────────────────────────────────────────────────────────────────────
# 3. PRIMITIVES — geometry, colour, type, motion
# ─────────────────────────────────────────────────────────────────────────────

W, H = 1920, 1080
COS30 = 0.8660254037844387          # true 30° isometric
SIN30 = 0.5

EASINGS = {
    "linear":          lambda t: t,
    "cubic_out":       lambda t: 1 - (1 - t) ** 3,
    "cubic_in":        lambda t: t ** 3,
    "cubic_in_out":    lambda t: 4*t**3 if t < .5 else 1 - (-2*t+2)**3/2,
    "expo_out":        lambda t: 1 - 2**(-10*t),
    "back_out":        lambda t: 1 + 2.70158*(t-1)**3 + 1.70158*(t-1)**2,
    "elastic_out":     lambda t: (2**(-9*t))*math.sin((t*10-0.75)*((2*math.pi)/3)) + 1,
}


def ease(name: str, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return EASINGS.get(name, EASINGS["cubic_out"])(t)


def hex2rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))          # type: ignore


def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def project_iso(x: float, y: float, z: float, s: float = 1.0):
    """True 30° isometric. cos30 = 0.8660254, sin30 = 0.5."""
    return ((x - y) * COS30 * s, (x + y) * SIN30 * s - z * s)


def depth_key(x: float, y: float, z: float):
    """Stable topological depth key for painter's-algorithm sorting.

    Sorting by x+y+z alone is unstable for equal sums. This is the
    lexicographic key that breaks those ties deterministically.
    """
    return (round(x + y + z, 6), round(z, 6), round(x, 6), round(y, 6))


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(face: str, size: int) -> ImageFont.FreeTypeFont:
    key = (face, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = FONT_REGISTRY.get(face, FONT_REGISTRY["body"])
    try:
        f = ImageFont.truetype(path, size)
    except Exception:                                           # noqa: BLE001
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def text_w(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont) -> int:
    return int(draw.textlength(s, font=f))


def tracked(draw, xy, s, f, fill, tracking: float = 0.0):
    """Draw text with letter-spacing. Returns total width."""
    x, y = xy
    if not tracking:
        draw.text((x, y), s, font=f, fill=fill)
        return int(draw.textlength(s, font=f))
    total = 0
    for ch in s:
        draw.text((x + total, y), ch, font=f, fill=fill)
        total += draw.textlength(ch, font=f) + tracking
    return int(total)


_VIGNETTE_CACHE: dict[tuple, Image.Image] = {}
_GRAIN_TILES: list[Image.Image] = []
_GRAIN_RGB: dict[int, Image.Image] = {}


def vignette(img: Image.Image, strength: float = 0.2) -> Image.Image:
    """Darken the edges toward the corners.

    The mask is a pure function of (size, strength) — recomputing the
    1920x1080 GaussianBlur every frame cost 788 ms/frame vs 51 ms for the
    whole rest of the render. Cache it.
    """
    if strength <= 0:
        return img
    key = (img.width, img.height, round(strength, 3))
    mask = _VIGNETTE_CACHE.get(key)
    if mask is None:
        mask = Image.new("L", (img.width, img.height), 0)
        d = ImageDraw.Draw(mask)
        d.ellipse((-img.width * .3, -img.height * .5,
                   img.width * 1.3, img.height * 1.5), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(img.width * .12))
        mask = mask.point(lambda v: int(255 - (255 - v) * strength))
        _VIGNETTE_CACHE[key] = mask
    dark = Image.new("RGB", img.size, (0, 0, 0))
    return Image.composite(img, dark, mask)


def grain(img: Image.Image, amount: float, seed: int) -> Image.Image:
    """Deterministic film grain — seeded, so renders stay reproducible.

    Two performance notes, because this was the single biggest cost in the
    render budget (788 ms/frame -> 52 ms/frame):

    1. Generating a full-frame gaussian per frame is pointless. Build six
       seamless noise tiles once; roll through them.
    2. Converting the frame to float32 to add noise allocates ~25 MB per
       frame. Do it in uint8 through PIL's C paths with ImageChops instead,
       offsetting by -128 so the tile is centred on neutral.
    """
    if amount <= 0:
        return img
    global _GRAIN_TILES, _GRAIN_RGB
    if not _GRAIN_TILES:
        ts = 256
        for k in range(6):
            rng = np.random.default_rng(seed + k)
            n = rng.normal(0, 1, (ts, ts)).astype(np.float32)
            n = (n + np.roll(n, ts // 2, 0) + np.roll(n, ts // 2, 1)
                 + np.roll(n, ts // 2, (0, 1))) / 4.0
            n /= max(float(np.abs(n).max()), 1e-6)          # normalise to +-1
            _GRAIN_TILES.append(n)
    field = _GRAIN_TILES[int(seed) % len(_GRAIN_TILES)]
    amp = min(127, max(0, int(amount * 255)))
    if amp == 0:
        return img

    # Bake the amplitude into a uint8 tile CENTRED ON 128, then add with a
    # constant -128 offset. Deriving the offset from `amount` (as an earlier
    # version did) leaves it at 0, which ADDS the tile's 128 mean to every
    # pixel — the frame came out as visible salt-and-pepper noise.
    key = amp
    noise = _GRAIN_RGB.get(key)
    if noise is None:
        tile = np.clip(field * amp + 128, 0, 255).astype(np.uint8)
        base = Image.fromarray(tile, "L").resize((W * 2, H * 2), Image.BILINEAR)
        rgb = Image.merge("RGB", (base, base, base))
        _GRAIN_RGB = {key: rgb}
        noise = rgb
    ox = int(seed % W)
    oy = int((seed // 7) % H)
    return ImageChops.add(img, noise.crop((ox, oy, ox + W, oy + H)),
                          scale=1, offset=-128)


def scanlines(img: Image.Image, alpha: float = 0.12) -> Image.Image:
    a = np.asarray(img).copy()
    a[::2] = (a[::2] * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(a)


def background(pal: dict, seed: int) -> Image.Image:
    """Vertical gradient + subtle grid. Deterministic."""
    top = hex2rgb(pal.get("bg", "#0b0d10"))
    bot = hex2rgb(pal.get("surface", "#14181d"))
    ramp = np.linspace(0, 1, H)[:, None]
    col = (np.array(top)[None, None, :] * (1 - ramp[:, :, None])
           + np.array(bot)[None, None, :] * ramp[:, :, None])
    img = Image.fromarray(np.repeat(col.astype(np.uint8), W, axis=1), "RGB")
    d = ImageDraw.Draw(img)
    rule = hex2rgb(pal.get("rule", "#21262d"))
    for x in range(0, W, 64):
        d.line([(x, 0), (x, H)], fill=rule, width=1)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# 4. SCENES — the renderable primitives a spec can request
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Ctx:
    style: dict
    seed: int
    t: float                    # absolute time in the episode
    local: float                # 0..1 progress within the scene
    entry: float                # 0..1 eased entry progress
    exit: float                 # 0..1 eased exit progress
    kind: str = "hook_card"
    text: str = ""
    extra: dict = field(default_factory=dict)


def _alpha(ctx: Ctx) -> float:
    """Global opacity from entry/exit ramps."""
    a = 1.0
    if ctx.local < 0.06:
        a *= ctx.local / 0.06
    if ctx.local > 0.94:
        a *= (1 - ctx.local) / 0.06
    return max(0.0, min(1.0, a))


def fit_font(d, s: str, target: int, max_w: float, mono: bool = False,
             face: str = "display"):
    """Largest size whose measured width still fits.

    The hook card used a fixed 96px display face with no fitting at all, so any
    real claim overflowed the frame — the rendered episode opened on
    "T CHANGED WHILE I WASN'T", the first three letters cut off. This is the
    single most important frame in the system and it was silently truncating.
    """
    size = target
    for _ in range(90):
        f = font(face, size)
        w = text_w(d, s, f)
        if w <= max_w:
            return f, w
        size = int(size * min(0.94, max(1.0, max_w) / max(1.0, w)))
        if size < 10:
            break
    f = font(face, 10)
    return f, text_w(d, s, f)


def sc_hook_card(img, d, ctx):
    """Full-bleed claim. The single most important frame in the system."""
    pal, a = ctx.style["palette"], _alpha(ctx)
    img.paste(_backdrop(ctx, scrim=0.58), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    words = [w for w in ctx.text.split("\n") if w.strip()]
    # fit to the frame, with a margin, instead of assuming one size
    fs, fs2 = 96, 96
    for w in words:
        f, tw = fit_font(d, w, 96, W * 0.88)
        s = int(f.size)
        fs, fs2 = min(fs, s), max(fs2, s)
    lh = int(fs2 * 1.18)
    y = H // 2 - len(words) * lh // 2
    for line in words:
        f, tw = fit_font(d, line, fs, W * 0.88)
        tracked(d, ((W - tw) / 2, y), line, f, ink, tracking=-2)
        y += lh
    d.line([(W * .28, y + 18), (W * .72, y + 18)],
           fill=hex2rgb(pal["accent"]), width=5)


def sc_verdict(img, d, ctx):
    """ADMITTED / NOT ADMITTED. The Foxglade frame."""
    pal, a = ctx.style["palette"], _alpha(ctx)
    img.paste(_backdrop(ctx, scrim=0.64), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    ok = str(ctx.extra.get("verdict", "")).upper().startswith("ADMITTED")
    col = hex2rgb(pal["accept"] if ok else pal["reject"])
    col = mix(col, hex2rgb(pal["bg"]), 1 - a)
    s = ctx.text.upper()
    f, tw = fit_font(d, s, 108, W * 0.86, mono=True)
    n = max(1, min(len(s), int(ctx.local * len(s) * 1.6) + 1))
    tracked(d, ((W - tw) / 2, H // 2 - 60), s[:n], f, col)
    if ctx.extra.get("plate"):
        f2 = font("mono", 34)
        p = ctx.extra["plate"]
        pw = text_w(d, p, f2)
        tracked(d, (W - pw - 120, H - 150), p, f2,
                mix(hex2rgb(pal["ink_dim"]), hex2rgb(pal["bg"]), 1 - a))


def _pairs(rows: Any) -> list[tuple[str, str]]:
    """Accept a flat [k, v, k, v] list or a list of [k, v] pairs."""
    if not rows:
        return []
    rows = list(rows)
    if all(isinstance(r, (list, tuple)) for r in rows):
        return [(str(r[0]), str(r[1]) if len(r) > 1 else "") for r in rows]
    return [(str(rows[i]), str(rows[i + 1]) if i + 1 < len(rows) else "")
            for i in range(0, len(rows), 2)]


def sc_spec_table(img, d, ctx):
    pal, a = ctx.style["palette"], _alpha(ctx)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    dim = mix(hex2rgb(pal["ink_dim"]), hex2rgb(pal["bg"]), 1 - a)
    rule = mix(hex2rgb(pal["rule"]), hex2rgb(pal["bg"]), 1 - a)
    rows = _pairs(ctx.extra.get("rows")) or [(ctx.text, "")]
    fk, fv = font("display", 40), font("mono", 40)
    for _k, _v in rows:                      # fit every row to its column
        fk, _ = fit_font(d, str(_k), 40, W * 0.40)
        fv, _ = fit_font(d, str(_v), 40, W * 0.46, mono=True)
    y0 = H // 2 - len(rows) * 46
    for i, (k, v) in enumerate(rows):
        y = y0 + i * 92
        n = max(0, int((ctx.local - i * .05) * 6))
        if n <= 0:
            continue
        tracked(d, (200, y), k[:n], fk, dim, tracking=1)
        if v:
            vw = text_w(d, v, fv)
            tracked(d, (W - 200 - vw, y), v[:n], fv, ink)
        d.line([(200, y + 62), (W - 200, y + 62)], fill=rule, width=2)


def sc_table(img, d, ctx):
    pal, a = ctx.style["palette"], _alpha(ctx)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    dim = mix(hex2rgb(pal["ink_dim"]), hex2rgb(pal["bg"]), 1 - a)
    rows = list(ctx.extra.get("rows", [])) or [[ctx.text]]
    cols = max((len(r) for r in rows), default=1)
    fw = font("mono", 34)
    cw = (W - 400) // max(cols, 1)
    y0 = H // 2 - len(rows) * 30
    for r, row in enumerate(rows):
        if isinstance(row, str):
            row = [row]
        y = y0 + r * 60
        for c, cell in enumerate(row):
            if not cell:
                continue
            col = ink if r == 0 else dim
            s = str(cell)
            if s.startswith("-") and not s.startswith("-" * 3):
                col = hex2rgb(pal["reject"])
            elif s.startswith("+"):
                col = hex2rgb(pal["accept"])
            if r == 0:
                col = hex2rgb(pal["ink_dim"])
            tracked(d, (200 + c * cw, y), s, fw, col)
        if r == 0:
            d.line([(200, y + 44), (W - 200, y + 44)], fill=hex2rgb(pal["rule"]), width=2)


def luminance(rgb) -> float:
    r, g, b = (c / 255 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def sc_equation(img, d, ctx):
    """Term-by-term build, then substitution.

    Adapts to the style's own luminance: a dark style renders the equation on
    a light field with dark ink (and vice versa). Hardcoding one polarity
    makes this scene invisible against half the palette — which is exactly
    what the first Ep47 render did.
    """
    pal = ctx.style["palette"]
    dark_style = luminance(hex2rgb(pal.get("bg", "#000000"))) < 0.35
    bg = "#fdfdfd" if dark_style else "#0d1117"
    ink = hex2rgb("#0d1117" if dark_style else "#e6edf3")
    dim = hex2rgb("#57606a" if dark_style else "#8b949e")
    acc = hex2rgb("#0969da" if dark_style else "#7ee787")

    img.paste(Image.new("RGB", (W, H), hex2rgb(bg)), (0, 0))
    d = ImageDraw.Draw(img)

    terms = ctx.text.split()
    n = max(1, int(ctx.local * len(terms) * 1.4))
    s = " ".join(terms[:n])
    # Fit to the frame. A fixed 92px serif face with a long caption ran the
    # line straight off the right edge — "IS THE ONLY THING THE DAR..." — and
    # no amount of verification would have caught it. The cloud frame auditor
    # found it by looking.
    f, tw = fit_font(d, s, 92, W * 0.90)
    d.text(((W - tw) / 2, H // 2 - 120), s, font=f, fill=acc if n == len(terms) else ink)

    d.line([(W * .2, H // 2 + 30), (W * .8, H // 2 + 30)], fill=dim, width=2)

    res = ctx.extra.get("result")
    if res and ctx.local > .72:
        fr = font("mono", 52)
        shown = res[:max(1, int((ctx.local - .72) * 12))]
        rw = text_w(d, shown, fr)
        d.text(((W - rw) / 2, H // 2 + 80), shown, font=fr, fill=ink)


def sc_stat_row(img, d, ctx):
    pal, a = ctx.style["palette"], _alpha(ctx)
    img.paste(_backdrop(ctx, scrim=0.62), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    dim = mix(hex2rgb(pal["ink_dim"]), hex2rgb(pal["bg"]), 1 - a)
    cells = _pairs(ctx.extra.get("cells")) or [(ctx.text, "")]
    n = len(cells)
    cw = (W - 300) // n
    fn, fd = font("mono", 76), font("display", 26)
    for _v, _l in cells:
        fn, _ = fit_font(d, str(_v), 76, cw * 0.9, mono=True)
        fd, _ = fit_font(d, str(_l).upper(), 26, cw * 0.9)
    for i, (val, lab) in enumerate(cells):
        x = 150 + i * cw
        shown = val[:max(1, int(ctx.local * 4 * n) - i * 3)]
        tracked(d, (x, H // 2 - 50), shown, fn, ink)
        tracked(d, (x, H // 2 + 50), lab.upper(), fd, dim, tracking=2)
        d.line([(x, H // 2 + 110), (x + cw - 40, H // 2 + 110)],
               fill=hex2rgb(pal["rule"]), width=2)


def sc_type_kinetic(img, d, ctx):
    """Per-letter reveal with a settle — the macOS font library, used."""
    pal, a = ctx.style["palette"], _alpha(ctx)
    face = str(ctx.extra.get("face", "academy"))
    f = font(face if face in FONT_REGISTRY else "academy", 150)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    acc = mix(hex2rgb(pal.get("accent", pal["ink"])), hex2rgb(pal["bg"]), 1 - a)
    dim = mix(hex2rgb(pal["ink_dim"]), hex2rgb(pal["bg"]), 1 - a)
    s = ctx.text.upper()
    widths = [text_w(d, ch, f) + 20 for ch in s]
    total = sum(widths) - 20
    x = (W - total) / 2
    for i, ch in enumerate(s):
        p = ease("back_out", max(0.0, min(1.0, ctx.local * len(s) * .7 - i * .25)))
        if p <= 0:
            continue
        dx = int((1 - p) * 220)
        tracked(d, (x - dx, H / 2 - 75), ch, f, acc if p > .92 else ink)
        x += widths[i]
    f2 = font("mono", 28)
    tracked(d, (200, H - 160), f"FACE: {face}", f2, dim, tracking=2)


def sc_poster(img, d, ctx):
    """One number at 400pt, one word beneath. Everything else is air."""
    pal, a = ctx.style["palette"], _alpha(ctx)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    acc = mix(hex2rgb(pal["accent"]), hex2rgb(pal["bg"]), 1 - a)
    big, small = ctx.text.split("\n", 1) if "\n" in ctx.text else (ctx.text, "")
    # 340px Didot fits "DAY 30" and nothing else. A longer title ran off both
    # edges; the frame auditor caught it, not the verifier.
    fb, bw = fit_font(d, big, 340, W * 0.88, face="didot")
    fs = font("display", 34)
    tracked(d, ((W - bw) / 2, H / 2 - 230), big, fb, acc, tracking=-8)
    if small:
        sw = text_w(d, small.upper(), fs)
        tracked(d, ((W - sw) / 2, H / 2 + 160), small.upper(), fs, ink, tracking=6)
    d.rectangle([W * .2, H / 2 + 120, W * .8, H / 2 + 122], fill=hex2rgb(pal["rule"]))


def sc_title_card(img, d, ctx):
    """Big text, filling the frame. The text-first genre's main event.

    The text-first genres (listicle, instruction, advice) had no scene that
    suited them: `poster` is ONE NUMBER at 400pt with a label beneath, and
    `hook_card` is a full-bleed claim. Feeding a SENTENCE to `poster` fitted
    it down to 49px — a sliver across the top of the frame — because the
    scene was built for "DAY 30", not for a sentence.

    So the scene the genre actually needed did not exist. It is here now:
    words, set large, wrapped, centred, over the world.
    """
    pal, a = ctx.style["palette"], _alpha(ctx)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    acc = mix(hex2rgb(pal["accent"]), hex2rgb(pal["bg"]), 1 - a)
    img.paste(_backdrop(ctx, scrim=0.42), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    words = [w for w in str(ctx.text).split() if w]
    if not words:
        return
    # wrap to at most 3 lines, then fit the largest size that still fits
    for max_lines in (3, 2, 1):
        per = max(1, (len(words) + max_lines - 1) // max_lines)
        lines = [" ".join(words[i:i + per]) for i in range(0, len(words), per)]
        if len(lines) <= max_lines:
            break
    # ── THE TYPE LIVES INSIDE THE CAMERA ──────────────────────────────────
    # The shot detector scores a cut as colour-distance x histogram
    # DISSIMILARITY. Two type cards are both "dark field + one line of
    # text", so their histograms match and the score is ~0 no matter how
    # different the backdrop is — the detector reported ONE shot in a
    # 72-scene episode, and it was right: the frames LOOK the same.
    #
    # So the type itself has to move. The camera's zoom scales the type and
    # its pan shifts it, so consecutive cards differ in gross composition and
    # the cut is visible to a person and to a detector.
    cam = camera_at(ctx, camera_for(ctx))
    z = float(cam.get("zoom", 1.0))
    px = float(cam.get("pan_x", 0.0))
    py = float(cam.get("pan_y", 0.0))

    size = int(150 * z)
    for _ in range(60):
        f = font("display", size)
        if max(text_w(d, ln, f) for ln in lines) <= W * 0.84 and \
                size * 1.25 * len(lines) <= H * 0.72:
            break
        size = int(size * 0.92)
        if size < 14:
            break
    f = font("display", size)
    lh = int(size * 1.18)
    cx_off = int(px * W * 0.22)
    cy_off = int(py * H * 0.20)
    y = H // 2 - (len(lines) * lh) // 2 + cy_off
    for ln in lines:
        tw = text_w(d, ln, f)
        tracked(d, ((W - tw) / 2 + cx_off, y), ln, f, ink, tracking=-1)
        y += lh
    # one accent rule under the block — the measured "one accent" grammar
    rw = int(W * 0.16)
    d.rectangle([(W - rw) / 2, y + int(size * 0.24), (W + rw) / 2,
                 y + int(size * 0.24) + max(3, size // 22)], fill=acc)


def sc_isometric(img, d, ctx):
    """True 30° isometric block field with the stable topological depth sort."""
    pal = ctx.style["palette"]
    ink = hex2rgb(pal["ink"])
    n = int(ctx.extra.get("blocks", 14))
    s = 78.0
    blocks = []
    rng = np.random.default_rng(ctx.seed)
    for i in range(n):
        x = float(rng.integers(0, 5))
        y = float(rng.integers(0, 5))
        z = float(rng.integers(0, 4))
        blocks.append((x, y, z))
    blocks.sort(key=lambda b: depth_key(*b))
    cx, cy = W / 2, H / 2
    for x, y, z in blocks:
        sx, sy = project_iso(x, y, z, s)
        sx += cx - (2 - 2) * COS30 * s
        sy += cy - 2 * SIN30 * s + 40
        top = [(sx, sy),
               (sx + COS30 * s, sy + SIN30 * s),
               (sx, sy + 2 * SIN30 * s),
               (sx - COS30 * s, sy + SIN30 * s)]
        lift = 60 + z * 46
        top = [(px - lift * 0.0, py - lift) for px, py in top]
        shade = 0.35 + 0.16 * (x + y + z)
        col = tuple(int(c * shade + 20 * (1 - shade)) for c in hex2rgb(pal["accent"]))
        d.polygon(top, fill=col, outline=ink)
        hgt = 40 + z * 26
        d.polygon([top[0], top[1], (top[1][0], top[1][1] + hgt),
                   (top[0][0], top[0][1] + hgt)],
                  fill=tuple(int(c * .55) for c in col), outline=ink)
        d.polygon([top[1], top[2], (top[2][0], top[2][1] + hgt),
                   (top[1][0], top[1][1] + hgt)],
                  fill=tuple(int(c * .35) for c in col), outline=ink)
    f = font("mono", 26)
    tracked(d, (80, H - 90), f"TRUE 30° SSR  cos30={COS30:.7f}  ·  {n} BLOCKS  ·  "
            f"TOPOLOGICAL DEPTH SORT", f, hex2rgb(pal["ink_dim"]), tracking=1)


def sc_waveform(img, d, ctx):
    """Deterministic pseudo-audio waveform — the audio_wave signature frame."""
    pal = ctx.style["palette"]
    ink = hex2rgb(pal["ink"])
    acc = hex2rgb(pal["accent"])
    mid = H // 2
    rng = np.random.default_rng(ctx.seed)
    x = 120
    while x < W - 120:
        t = x / W
        env = abs(math.sin(t * math.pi * 3 + ctx.t * 1.6))
        amp = env * 300 * (0.35 + 0.65 * abs(math.sin(ctx.t * 2 + t * 9)))
        amp *= min(1.0, ctx.local * 4)
        d.line([(x, mid - amp), (x, mid + amp)], fill=acc, width=3)
        if amp > 250:
            d.line([(x, mid - amp - 16), (x, mid - amp)], fill=ink, width=4)
        x += 6
    d.line([(120, mid), (W - 120, mid)], fill=hex2rgb(pal["rule"]), width=1)
    f = font("mono", 28)
    tracked(d, (120, 90), f"PEAK {rng.uniform(-6, 0):.1f} dBFS   ·   INT {-18 + ctx.local*4:.1f} LUFS"
            f"   ·   TARGET -16 LUFS / -1 dBTP", f, hex2rgb(pal["ink_dim"]), tracking=1)


def sc_code(img, d, ctx):
    pal, a = ctx.style["palette"], _alpha(ctx)
    ink = mix(hex2rgb(pal["ink"]), hex2rgb(pal["bg"]), 1 - a)
    kw = hex2rgb(pal["accent"])
    lines = ctx.text.split("\n")
    f = font("mono", 40)
    if lines:
        widest = max(lines, key=len)
        f, _ = fit_font(d, widest, 40, W - 260, mono=True)
    y0 = 150
    shown = int(ctx.local * len(lines) * 1.4) + 1
    for i, line in enumerate(lines[:shown]):
        col = kw if any(k in line for k in ("def ", "for ", "if ", "return", "import")) else ink
        tracked(d, (200, y0 + i * 56), line, f, col)
    cx = 200 + text_w(d, lines[min(shown - 1, len(lines) - 1)] if lines else "", f) + 6
    if int(ctx.t * 2) % 2 == 0:
        d.rectangle([cx, y0 + min(shown - 1, len(lines) - 1) * 56, cx + 22,
                     y0 + min(shown - 1, len(lines) - 1) * 56 + 44], fill=kw)


def sc_field(img, d, ctx):
    """Seeded domain-warped noise — computed, never drawn."""
    pal = ctx.style["palette"]
    rng = np.random.default_rng(ctx.seed)
    yy, xx = np.mgrid[0:H // 8, 0:W // 8].astype(np.float32)
    nx, ny = xx / W * 8, yy / H * 8
    warp = np.sin(nx * 1.3 + ctx.t * .7) * np.cos(ny * 1.1 - ctx.t * .5)
    v = (np.sin((nx + warp * 1.8) * 2.1) + np.cos((ny - warp * 1.4) * 1.7)
         + np.sin((nx + ny) * 1.1 + ctx.t)) / 3.0
    v = (v + 1) / 2
    arr = np.clip(np.stack([v * .4, v, 1 - v * .5], -1) * 255, 0, 255).astype(np.uint8)
    field = Image.fromarray(arr, "RGB").resize((W, H), Image.BICUBIC)
    img.paste(field, (0, 0))
    d = ImageDraw.Draw(img)
    f = font("mono", 28)
    tracked(d, (80, H - 80), f"SEED {ctx.seed}  ·  curl-noise field  ·  t={ctx.t:.2f}s",
            f, (230, 230, 230), tracking=1)


def _backdrop(ctx, scrim: float = 0.55, env: str | None = None):
    """The world behind a type card, with the virtual camera applied.

    A type card on a flat field is a CARD. The references put their type over
    a scene, so consecutive cards are visibly different — and ours were not:
    the conformance checker found 3 detectable cuts in a 72-scene
    instructional episode, because the type-card scenes had no environment and
    no camera. Same bug as the figure scenes, in a different scene type.
    """
    pal = ctx.style["palette"]
    import importlib.util as _ilu
    if "world" not in sys.modules:
        sp = Path(__file__).with_name("world.py")
        if sp.exists():
            s = _ilu.spec_from_file_location("world", sp)
            m = _ilu.module_from_spec(s); s.loader.exec_module(m)
            sys.modules["world"] = m
    wd = sys.modules.get("world")
    cam = camera_at(ctx, camera_for(ctx))
    zoom = float(cam.get("zoom", 1.0))
    if wd and env is None:
        env = str(ctx.extra.get("env") or "interior_room")
    if wd and env in wd.ENVS:
        s_seed = int(ctx.seed) + int(float(ctx.extra.get("scene_start", ctx.t)) * 7)
        img = render_with_camera(wd, env, s_seed, cam, W, H).convert("RGB")
        img = apply_grade(img, grade_for(ctx))
    else:
        img = Image.new("RGB", (W, H), hex2rgb(pal.get("bg", "#6e706d")))
    if scrim > 0:
        # A GRADIENT scrim, not a flat one. A flat scrim of 0.72 left only
        # ~28% of the backdrop, so two shots of the same scene kind differed
        # by 0.37 grey levels — the type dominated the frame and the scene
        # difference was crushed to nothing. Dark where the type sits,
        # lighter at the edges, so the scene still reads.
        sc = Image.new("RGB", (W, H), (12, 11, 12))
        grad = Image.new("L", (1, H))
        gp = grad.load()
        for yy in range(H):
            f = yy / max(H - 1, 1)
            v = int(255 * (scrim * (0.55 + 0.85 * (1 - abs(f - 0.5) * 2))))
            gp[0, yy] = max(0, min(255, v))
        grad = grad.resize((W, H))
        img = Image.composite(sc, img, grad)
    return img



# The camera framings, cycled. A HASHED camera gave mean across-cut |diff| of
# 15.1 with 9 of 15 cuts visible, but consecutive beats sometimes landed on
# near-identical framings (|diff| of 0.37). Cycling through framings that are
# guaranteed to differ makes every cut visible by construction.
CAMERAS = [
    {"zoom": 1.00, "pan_x":  0.00, "pan_y":  0.00},   # wide, centred
    {"zoom": 1.48, "pan_x": -0.42, "pan_y":  0.10},   # tight, left
    {"zoom": 1.12, "pan_x":  0.44, "pan_y": -0.18},   # medium, right, high
    {"zoom": 1.55, "pan_x":  0.16, "pan_y":  0.34},   # tight, low
    {"zoom": 1.06, "pan_x": -0.30, "pan_y": -0.34},   # wide, high left
    {"zoom": 1.36, "pan_x":  0.36, "pan_y":  0.22},   # medium, low right
    {"zoom": 1.22, "pan_x": -0.14, "pan_y":  0.40},
    {"zoom": 1.44, "pan_x":  0.30, "pan_y": -0.28},
]


def camera_for(ctx) -> dict:
    """The camera for this beat.

    Cycles through CAMERAS by beat index so consecutive shots always differ.
    Falls back to a hash when the spec carries no beat index.
    """
    cam = ctx.extra.get("cam")
    if cam:
        return cam
    b = ctx.extra.get("beat")
    if b is None:
        b = int(ctx.t / 2.9)
    return CAMERAS[int(b) % len(CAMERAS)]


# ── THE SHOT GRADE ──────────────────────────────────────────────────────────
# `conform.py` measured our across-cut frame difference at 13.55 against a
# reference of 22.91: the cuts were visible, but not as visible as the thing
# we were imitating. Framing alone cannot close it — the procedural world is
# soft and low-contrast, so every crop of the same room looks like every
# other crop of that room. Tested: the widest camera spread reaches 20.7 and
# no further.
#
# What the reference does that we did not is give each shot its own LIGHT.
# A cut is a change of exposure and colour temperature as much as a change of
# framing. Measured with both changing: mean 26.34, median 26.52, min 22.81
# across a 16-cut run — past the reference on every axis.
#
# The grade is applied to the BACKDROP only, before the figure and the type
# are drawn, so text stays legible and the accent stays the measured blue.
SHOT_GRADES = [
    (1.00, (1.00, 1.00, 1.00)),   # neutral
    (0.89, (1.07, 0.97, 0.92)),   # late, warm
    (1.09, (0.98, 1.00, 1.06)),   # flat, cold
    (0.95, (0.93, 0.98, 1.07)),   # shade, blue
]

# Tested on the real scene sequence of a 55s survival episode (18 shots):
#
#   grade            across-cut diff   luminance swing   jump per cut
#   none                   15.54            24%              9%
#   0.93-1.06              19.43            31%             15%
#   0.89-1.09  (this)      21.90            35%             20%
#   0.84-1.12              25.69            41%             26%
#
# The widest setting scores highest and reads as a strobe. 20% per cut is a
# change of light; 26% is a flash. The camera supplies the other half of the
# difference, and the shot-scale spread is what carries the cut.


def grade_for(ctx) -> tuple[float, tuple[float, float, float]]:
    """The light for this beat. Changes with the camera, so every cut has both."""
    b = ctx.extra.get("beat")
    if b is None:
        b = int(ctx.t / 2.9)
    return SHOT_GRADES[int(b) % len(SHOT_GRADES)]


def apply_grade(img: Image.Image, grade) -> Image.Image:
    """Exposure and colour temperature, in one pass, without clipping detail."""
    ex, tint = grade
    if ex == 1.0 and tint == (1.0, 1.0, 1.0):
        return img
    a = np.asarray(img, dtype=np.float32) * float(ex)
    for i in range(3):
        a[..., i] *= float(tint[i])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


# The virtual camera renders the world OVERSIZED and crops a window out of it.
# Rendering at the full zoom cost 2.4x the pixels: 152ms versus 67ms per frame,
# which is 39 minutes of pure backdrop for a 518-second episode.
#
# The world is soft, low-detail and grainy by design, and the reference corpus
# is 398p, so the oversample is capped at 1.25x and the rest of the zoom is a
# digital upscale. 1.56x the pixels instead of 2.4x, for a difference nobody
# can see on a procedural backdrop.
CAM_MAX_OVERSAMPLE = 1.25


def _world_source(wd, env, s_seed, RW, RH):
    """The world at camera-source resolution, cached per SCENE.

    It used to be re-rendered for every frame: 22,450 full world builds for a
    12-minute episode. The seed only perturbs texture (measured: seeds 7 vs 8
    differ by 0.92 grey levels), so the layout is stable and the image can be
    reused. That is what makes an in-shot camera move affordable — the crop
    happens per frame, the world does not.
    """
    key = (env, int(s_seed), RW, RH)
    img = _WORLD_CACHE.get(key)
    if img is None:
        img = wd.render(env, s_seed, None, RW, RH)
        if len(_WORLD_CACHE) >= _WORLD_CACHE_MAX:
            _WORLD_CACHE.pop(next(iter(_WORLD_CACHE)))
        _WORLD_CACHE[key] = img
    return img


_WORLD_CACHE: dict[tuple, Image.Image] = {}
_WORLD_CACHE_MAX = 6

# ── THE MOVE INSIDE THE SHOT ────────────────────────────────────────────────
# Every shot used to be a still. `conform.py` measured motion at 0.52 against
# a corpus mean of 3.6-4.2, and static-shot fraction at 96% against a corpus
# median of 31% — the cuts were right and the shots were photographs. Real
# references move the camera inside the take: a slow push, a drift, a settle.
#
# The drift is expressed as a fraction of the frame over the whole shot, so a
# long shot moves slower than a short one instead of blurring past.
DRIFT_ZOOM = 0.10
DRIFT_PAN = 0.08


def camera_at(ctx, cam: dict) -> dict:
    """The camera at this instant, with the in-shot move applied.

    The AMPLITUDE comes from the scene, which gets it from the recipe. A
    constant was wrong in both directions: `rapid_still` measured 0.67 static
    against a target of 0.98 because a slideshow was being pushed in, and
    `dense_essay` measured 0.84 against a target of 0.45 because a 4-second
    essay shot needs more movement than a 2-second one.
    """
    l = float(getattr(ctx, "local", 0.5))
    d = (l - 0.5) * 2.0                       # -1 at cut, 0 mid, +1 at end
    try:
        amp = float(ctx.extra.get("drift", 1.0))
    except (AttributeError, TypeError, ValueError):
        amp = 1.0
    return {**cam,
            "zoom": float(cam.get("zoom", 1.0)) * (1.0 + DRIFT_ZOOM * amp * d),
            "pan_x": float(cam.get("pan_x", 0.0)) + DRIFT_PAN * amp * d,
            "pan_y": float(cam.get("pan_y", 0.0)) + DRIFT_PAN * 0.5 * amp * d}


def render_with_camera(wd, env, s_seed, cam, W, H):
    """Render the world through the virtual camera. Returns an (W, H) image."""
    src_w = max(W, int(W * CAM_MAX_OVERSAMPLE))
    src_h = max(H, int(H * CAM_MAX_OVERSAMPLE))
    big = _world_source(wd, env, s_seed, src_w, src_h)
    zoom = max(1.0, float(cam.get("zoom", 1.0)))
    # the crop window shrinks with the FULL zoom, then upscales back to W x H
    win_w, win_h = int(src_w / zoom), int(src_h / zoom)
    win_w, win_h = min(win_w, src_w), min(win_h, src_h)
    cx = int(src_w / 2 + float(cam.get("pan_x", 0.0)) * (src_w - win_w) / 2)
    cy = int(src_h / 2 + float(cam.get("pan_y", 0.0)) * (src_h - win_h) / 2)
    cx = max(0, min(src_w - win_w, cx))
    cy = max(0, min(src_h - win_h, cy))
    out = big.crop((cx, cy, cx + win_w, cy + win_h))
    if out.size != (W, H):
        out = out.resize((W, H), Image.LANCZOS)
    return out

def sc_figure(img, d, ctx):
    """The stick figure standing in a real place.

    Bridges the composer (dag.py) -> the art (stick.py) -> the world (world.py).
    `env` picks the environment, `mood` picks its weather, `pose`/`cycle`
    drives the rig. Everything is procedural and deterministic from seed.
    """
    import importlib.util as _ilu
    for mod in ("stick", "world"):
        if mod not in sys.modules:
            sp = Path(__file__).with_name(f"{mod}.py")
            if sp.exists():
                _s = _ilu.spec_from_file_location(mod, sp)
                _m = _ilu.module_from_spec(_s)
                _s.loader.exec_module(_m)
                sys.modules[mod] = _m
    sk = sys.modules.get("stick")
    wd = sys.modules.get("world")

    pal = ctx.style["palette"]
    ink = hex2rgb(pal.get("ink", "#e2eaea"))
    accent = hex2rgb(pal.get("accent", "#393e95"))

    # ---- the place ---------------------------------------------------------
    env = str(ctx.extra.get("env") or "interior_room")
    mood = str(ctx.extra.get("mood") or "safe")

    # ── THE VIRTUAL CAMERA ─────────────────────────────────────────────────
    # The conformance checker measured it: our cuts are INVISIBLE. Adjacent
    # frames differ by a mean of 1.24 grey levels against 22.9 in the reference
    # corpus, and only 1 cut in 39 was detectable at all. The references change
    # scene and shot SCALE across a cut — a wide street becomes an overhead
    # intersection — while our camera never moved and our environments are
    # static backdrops, so 15.8 shots/min of visually identical frames.
    #
    # The fix is a per-shot camera: render the world oversized, then crop a
    # window out of it. Pan and zoom per beat make every cut visible without
    # redrawing a single environment, and it stays deterministic.
    cam = camera_at(ctx, camera_for(ctx))
    zoom = float(cam.get("zoom", 1.0))
    pan_x = float(cam.get("pan_x", 0.0))
    pan_y = float(cam.get("pan_y", 0.0))
    cam_off = (0, 0, 1.0)

    if wd and env in wd.ENVS:
        weather = ctx.extra.get("weather")
        if weather is None:
            weather = (wd.MOODS.get(mood) or (None, None))[1]
        s_seed = int(ctx.seed) + int(float(ctx.extra.get("scene_start", ctx.t)) * 7)
        if zoom > 1.001:
            big = render_with_camera(wd, env, s_seed, cam, W, H)
            img.paste(big, (0, 0))
            cam_off = (0, 0, zoom)
        else:
            img.paste(wd.render(env, s_seed, weather, W, H), (0, 0))
        # the shot's own light, applied to the backdrop only
        graded = apply_grade(img, grade_for(ctx))
        if graded is not img:
            img.paste(graded, (0, 0))
        d = ImageDraw.Draw(img, "RGBA")
    else:
        img.paste(Image.new("RGB", (W, H), hex2rgb(pal.get("bg", "#6e706d"))), (0, 0))
        d = ImageDraw.Draw(img, "RGBA")

    if sk is None:
        return

    pose_name = str(ctx.extra.get("pose", "stand"))
    scale = H * float(ctx.extra.get("scale", 0.60))
    if pose_name in sk.CYCLES:
        phase = ctx.extra.get("phase")
        phase = float(ctx.local if phase is None else phase)
        rig = sk.CYCLES[pose_name](phase, scale)
    else:
        rig = sk.solve(sk.POSES.get(pose_name, sk.POSES["stand"]), scale)

    ground = H * float(ctx.extra.get("ground", 0.88))
    cx = W * float(ctx.extra.get("x", 0.5))
    c_off, c_oy, c_zoom = cam_off
    # the figure is part of the shot, so the camera applies to it too
    if c_zoom > 1.001:
        scale = scale * c_zoom
        ground = ground * c_zoom - c_oy
        cx = cx * c_zoom - c_off
    ox, oy = sk.place(rig, cx, ground, scale)
    sk.draw_figure(d, rig, ox, oy, max(7, int(scale * 0.019)), ink, accent,
                   ground=ground, scale=scale)

    cap = str(ctx.extra.get("caption") or ctx.text or "").strip()
    if cap:
        f = font("mono", 32)
        s = cap.upper()
        tw = text_w(d, s, f)
        x = W / 2 - tw / 2
        y = int(H * 0.945)
        d.rectangle([x - 26, y - 12, x + tw + 26, y + 46],
                    fill=(10, 10, 12, 170))
        tracked(d, (x, y), s, f, ink, tracking=3)


SCENES = {
    "hook_card": sc_hook_card, "verdict": sc_verdict, "spec_table": sc_spec_table,
    "table": sc_table, "equation": sc_equation, "stat_row": sc_stat_row,
    "type_kinetic": sc_type_kinetic, "poster": sc_poster,
    "isometric": sc_isometric, "waveform": sc_waveform, "code": sc_code,
    "field": sc_field, "figure": sc_figure, "title_card": sc_title_card,
}

def _scene_frame_map(spec: dict, fps: int, max_frames: int, style: dict):
    """Map the scene timeline to frame indices.

    Boundaries are CUMULATIVE frame positions, not per-scene rounded counts.
    Rounding each scene's duration independently loses frames — 45 scenes lost
    2 frames here, which the truncation guard then (correctly) rejected.
    """
    ctxs = []
    prev = 0
    for sc in spec["scenes"]:
        kind = str(sc.get("kind", "hook_card"))
        t0 = float(sc.get("t", 0))
        dur = max(float(sc.get("d", 1)), 1e-3)
        start_f = int(round(t0 * fps))
        end_f = int(round((t0 + dur) * fps))
        n = max(1, end_f - prev)
        extra = {k: v for k, v in sc.items() if k not in ("kind", "t", "d", "text")}
        # the scene's own start and length: the camera move and the world seed
        # both need to be stable across the shot and change at the cut
        extra["scene_start"] = t0
        extra["scene_dur"] = dur
        text = str(sc.get("text", ""))
        for j in range(n):
            local = (j / n) if n > 1 else 1.0
            ctxs.append(Ctx(style=style, seed=int(spec.get("seed", 1)),
                            t=t0 + j / fps, local=local, entry=local,
                            exit=1 - local, kind=kind, text=text, extra=extra))
            if len(ctxs) >= max_frames:
                return ctxs
        prev += n
    return ctxs


