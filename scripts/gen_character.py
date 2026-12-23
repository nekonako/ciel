#!/usr/bin/env python3
"""Generate placeholder character layers (RGBA PNGs) + rig.json for ciel-avatar.

Art style: flat warm-neutral anime chibi, using the user's base00-base0F palette.
Run: uv run --with pillow python3 scripts/gen_character.py
"""
import json
import math
import os

from PIL import Image, ImageDraw, ImageFilter, ImageChops

SS = 2  # supersampling factor
W, H = 720, 960
CW, CH = W * SS, H * SS
OUT = os.path.join(os.path.dirname(__file__), "..", "public", "character")
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)

# --- palette (warm neutrals, flat) ---
SKIN = (234, 217, 194, 255)
SKIN_SHADE = (219, 196, 166, 255)
HAIR = (124, 107, 93, 255)
HAIR_DARK = (96, 83, 71, 255)
HAIR_LIGHT = (150, 132, 112, 255)
LASH = (72, 62, 54, 255)
BROW = (110, 95, 82, 255)
SCLERA = (248, 244, 236, 255)
IRIS = (137, 149, 165, 255)      # dusty blue
IRIS_DARK = (104, 116, 133, 255)
PUPIL = (56, 52, 49, 255)
HILITE = (255, 252, 246, 235)
BLUSH = (184, 137, 145, 110)     # dusty rose
MOUTH_IN = (92, 58, 58, 255)
TONGUE = (178, 120, 126, 255)
LIP = (74, 52, 46, 255)
OUTFIT = (48, 47, 50, 255)
OUTFIT_DARK = (38, 37, 40, 255)
TRIM = (197, 164, 119, 255)      # antique gold
MOUTH_LINE = (139, 106, 94, 255)


def s(v):
    return v * SS


def new_layer():
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def save(im, name):
    im = im.resize((W, H), Image.LANCZOS)
    im.save(os.path.join(OUT, name))
    print(" ", name)


def poly(d, pts, fill):
    d.polygon([(s(x), s(y)) for x, y in pts], fill=fill)


def ell(d, x0, y0, x1, y1, fill=None, outline=None, width=1):
    d.ellipse([s(x0), s(y0), s(x1), s(y1)], fill=fill, outline=outline, width=int(width * SS))


def bezier(p0, p1, p2, n=48):
    return [
        ((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
         (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
        for t in (i / n for i in range(n + 1))
    ]


def cubic(p0, p1, p2, p3, n=56):
    out = []
    for i in range(n + 1):
        t = i / n
        x = ((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0]
             + 3 * (1 - t) * t ** 2 * p2[0] + t ** 3 * p3[0])
        y = ((1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1]
             + 3 * (1 - t) * t ** 2 * p2[1] + t ** 3 * p3[1])
        out.append((x, y))
    return out


def catmull_rom_closed(pts, sub=14):
    n = len(pts)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        for j in range(sub):
            t = j / sub
            t2, t3 = t * t, t * t * t
            x = 0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    return out


def stroke(d, pts, width, color):
    """Round-capped stroke by painting discs along the path."""
    r = width * SS / 2
    for x, y in pts:
        d.ellipse([s(x) - r, s(y) - r, s(x) + r, s(y) + r], fill=color)


def tapered_strand(pts, w0, w1):
    """Build a tapered polygon around a centerline."""
    n = len(pts)
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        t = i / (n - 1)
        w = (w0 + (w1 - w0) * t) / 2
        if i == 0:
            dx, dy = pts[1][0] - x, pts[1][1] - y
        elif i == n - 1:
            dx, dy = x - pts[-2][0], y - pts[-2][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        ln = math.hypot(dx, dy) or 1
        nx, ny = -dy / ln, dx / ln
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    return left + right[::-1]


# ---------------------------------------------------------------- face
im, d = new_layer()
# neck + shading
poly(d, [(322, 448), (398, 448), (406, 575), (314, 575)], SKIN)
ell(d, 316, 442, 404, 490, fill=SKIN_SHADE)
# cranium
ell(d, 360 - 138, 305 - 128, 360 + 138, 305 + 128, fill=SKIN)
# jaw (bezier cheeks to chin tip)
left_jaw = bezier((235, 335), (243, 462), (360, 492))
right_jaw = bezier((360, 492), (477, 462), (485, 335))
poly(d, left_jaw + right_jaw, SKIN)
save(im, "face.png")

# ---------------------------------------------------------------- ears
im, d = new_layer()
ell(d, 222 - 17, 365 - 27, 222 + 17, 365 + 27, fill=SKIN)
ell(d, 498 - 17, 365 - 27, 498 + 17, 365 + 27, fill=SKIN)
ell(d, 222 - 8, 365 - 15, 222 + 8, 365 + 15, fill=SKIN_SHADE)
ell(d, 498 - 8, 365 - 15, 498 + 8, 365 + 15, fill=SKIN_SHADE)
save(im, "ears.png")


# ---------------------------------------------------------------- eyes
def draw_eye_open(cx, cy, side):
    """side=+1: character-left eye (viewer right, outer corner to the right)."""
    im, d = new_layer()
    # sclera
    ell(d, cx - 36, cy - 44, cx + 36, cy + 44, fill=SCLERA)
    # iris (dark top, lighter bottom)
    ell(d, cx - 24, cy + 4 - 32, cx + 24, cy + 4 + 32, fill=IRIS_DARK)
    ell(d, cx - 24, cy + 10 - 32, cx + 24, cy + 10 + 32, fill=IRIS)
    # pupil
    ell(d, cx - 9, cy + 4 - 15, cx + 9, cy + 4 + 15, fill=PUPIL)
    # highlights
    ell(d, cx - 17, cy - 20, cx - 1, cy - 4, fill=HILITE)
    ell(d, cx + 5, cy + 12, cx + 13, cy + 20, fill=HILITE)
    # upper lash band (thick stroke hugging the sclera top edge)
    stroke(d, cubic((cx - 38, cy + 2), (cx - 30, cy - 58), (cx + 30, cy - 58), (cx + 38, cy + 2)), 11, LASH)
    # outer wing flick
    poly(d, [(cx + side * 34, cy - 4), (cx + side * 54, cy - 20), (cx + side * 36, cy + 8)], LASH)
    # lower lash hint
    stroke(d, bezier((cx - 24, cy + 32), (cx, cy + 40), (cx + 24, cy + 30)), 3, (72, 62, 54, 110))
    # crease
    stroke(d, bezier((cx - 28, cy - 40), (cx, cy - 56), (cx + 28, cy - 38)), 3, (72, 62, 54, 90))
    save(im, f"eye_open_{'L' if side > 0 else 'R'}.png")


def draw_eye_closed(cx, cy, side):
    im, d = new_layer()
    stroke(d, bezier((cx - 30, cy - 2), (cx, cy + 14), (cx + 30, cy - 2)), 7, LASH)
    # outer corner tick
    stroke(d, [(cx + side * 30, cy - 2), (cx + side * 44, cy - 12)], 5, LASH)
    save(im, f"eye_closed_{'L' if side > 0 else 'R'}.png")


EYE_L = (425, 345)
EYE_R = (295, 345)
draw_eye_open(*EYE_L, +1)
draw_eye_open(*EYE_R, -1)
draw_eye_closed(*EYE_L, +1)
draw_eye_closed(*EYE_R, -1)


# ---------------------------------------------------------------- brows
def draw_brow(cx, cy, side):
    im, d = new_layer()
    inner = (cx - side * 30, cy - 2)
    outer = (cx + side * 30, cy + 6)
    ctrl = (cx, cy - 12)
    stroke(d, bezier(inner, ctrl, outer), 9, BROW)
    save(im, f"brow_{'L' if side > 0 else 'R'}.png")


draw_brow(425, 285, +1)
draw_brow(295, 285, -1)


# ---------------------------------------------------------------- blush
for name, cx in (("blush_L.png", 448), ("blush_R.png", 272)):
    im, d = new_layer()
    ell(d, cx - 32, 402, cx + 32, 432, fill=BLUSH)
    im = im.filter(ImageFilter.GaussianBlur(9 * SS))
    save(im, name)


# ---------------------------------------------------------------- mouths
MC = (360, 440)


def mouth_line(name, p0, p1, p2, width=5, color=MOUTH_LINE):
    im, d = new_layer()
    stroke(d, bezier(p0, p1, p2), width, color)
    save(im, name)


mouth_line("mouth_closed.png", (332, 436), (360, 448), (388, 436))
mouth_line("mouth_smile.png", (318, 428), (360, 460), (402, 428))
mouth_line("mouth_frown.png", (332, 450), (360, 434), (388, 450))


def mouth_opening(name, rx, ry, tongue=False, teeth=False):
    im, d = new_layer()
    content = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    cd = ImageDraw.Draw(content)
    x0, y0, x1, y1 = MC[0] - rx, MC[1] - ry, MC[0] + rx, MC[1] + ry
    ell(cd, x0, y0, x1, y1, fill=MOUTH_IN)
    if tongue:
        ell(cd, MC[0] - rx * 0.62, MC[1] + ry * 0.25, MC[0] + rx * 0.62, MC[1] + ry * 0.95, fill=TONGUE)
    if teeth:
        cd.rectangle([s(MC[0] - rx * 0.85), s(MC[1] - ry * 0.92), s(MC[0] + rx * 0.85), s(MC[1] - ry * 0.35)],
                     fill=(246, 243, 237, 255))
    mask = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(mask).ellipse([s(x0), s(y0), s(x1), s(y1)], fill=255)
    im = Image.composite(content, im, mask)
    d = ImageDraw.Draw(im)
    ell(d, x0, y0, x1, y1, outline=LIP, width=3.5)
    save(im, name)


mouth_opening("mouth_a.png", 25, 29, tongue=True, teeth=True)
mouth_opening("mouth_i.png", 34, 14, teeth=True)
mouth_opening("mouth_u.png", 10, 14)
mouth_opening("mouth_o.png", 17, 22, tongue=True)


# ---------------------------------------------------------------- hair back
im, d = new_layer()
back_pts = [
    (360, 148), (250, 163), (196, 240), (178, 360), (168, 500), (158, 640),
    (180, 730), (250, 762), (310, 735), (360, 768), (410, 735), (470, 762),
    (540, 730), (562, 640), (552, 500), (542, 360), (524, 240), (470, 163),
]
poly(d, catmull_rom_closed(back_pts), HAIR_DARK)
save(im, "hair_back.png")

# ---------------------------------------------------------------- hair front
im, d = new_layer()
# bangs: smooth top over cranium + zigzag bottom
bang_top = bezier((232, 262), (360, 150), (488, 262))
zigzag = [
    (472, 330), (442, 262), (412, 335), (382, 265), (356, 332),
    (326, 262), (296, 335), (266, 265), (240, 322),
]
poly(d, bang_top + zigzag, HAIR)
# side locks
for side in (+1, -1):
    lock = [
        (360 + side * -134, 248), (360 + side * -88, 262), (360 + side * -98, 380),
        (360 + side * -110, 470), (360 + side * -128, 525), (360 + side * -148, 470),
        (360 + side * -154, 360), (360 + side * -150, 290),
    ]
    poly(d, lock, HAIR)
# highlight streaks on bangs
stroke(d, bezier((305, 268), (360, 252), (415, 268)), 4, (150, 132, 112, 120))
save(im, "hair_front.png")

# ---------------------------------------------------------------- ahoge
im, d = new_layer()
center = (cubic((362, 178), (326, 118), (352, 58), (410, 76))
          + cubic((410, 76), (436, 86), (424, 120), (398, 126))[1:])
poly(d, tapered_strand(center, 15, 3), HAIR_LIGHT)
save(im, "ahoge.png")

# ---------------------------------------------------------------- body
im, d = new_layer()
# neck (behind head)
poly(d, [(330, 448), (390, 448), (398, 520), (412, 552), (308, 552), (322, 520)], SKIN)
ell(d, 326, 444, 394, 476, fill=SKIN_SHADE)
# torso
torso = [
    (318, 538), (246, 566), (180, 614), (152, 760), (140, 960),
    (580, 960), (570, 760), (540, 614), (474, 566), (402, 538),
]
poly(d, catmull_rom_closed(torso), OUTFIT)
# collar V (dark) + gold trim
poly(d, [(312, 528), (408, 528), (360, 602)], OUTFIT_DARK)
stroke(d, bezier((314, 532), (338, 578), (360, 598)), 5, TRIM)
stroke(d, bezier((406, 532), (382, 578), (360, 598)), 5, TRIM)
# shoulder trim hints
stroke(d, bezier((246, 572), (200, 606), (176, 644)), 4, (197, 164, 119, 120))
stroke(d, bezier((474, 572), (520, 606), (544, 644)), 4, (197, 164, 119, 120))
save(im, "body.png")

# ---------------------------------------------------------------- rig.json
rig = {
    "width": W,
    "height": H,
    "headPivot": [360, 492],
    "headShift": {"x": 30, "y": 14},
    "headRollMax": 0.10,
    "layers": [
        {"file": "hair_back.png", "anchor": "static", "parallax": 0.30},
        {"file": "body.png", "anchor": "static", "parallax": 0.0},
        {"file": "face.png", "anchor": "head"},
        {"file": "ears.png", "anchor": "head"},
        {"file": "hair_front.png", "anchor": "head"},
        {"file": "ahoge.png", "anchor": "head"},
    ],
    "eyes": {
        "L": {"open": "eye_open_L.png", "closed": "eye_closed_L.png", "center": list(EYE_L)},
        "R": {"open": "eye_open_R.png", "closed": "eye_closed_R.png", "center": list(EYE_R)},
    },
    "brows": {
        "L": {"file": "brow_L.png", "pivot": [425, 285]},
        "R": {"file": "brow_R.png", "pivot": [295, 285]},
    },
    "mouth": {"center": list(MC), "files": {
        "closed": "mouth_closed.png", "smile": "mouth_smile.png", "frown": "mouth_frown.png",
        "a": "mouth_a.png", "i": "mouth_i.png", "u": "mouth_u.png", "o": "mouth_o.png",
    }},
    "blush": {"L": "blush_L.png", "R": "blush_R.png"},
}
with open(os.path.join(OUT, "rig.json"), "w") as f:
    json.dump(rig, f, indent=2)
print("rig.json written")

# ---------------------------------------------------------------- preview composite
layers = ["hair_back.png", "body.png", "face.png", "ears.png",
          "eye_open_L.png", "eye_open_R.png", "brow_L.png", "brow_R.png",
          "mouth_closed.png", "blush_L.png", "blush_R.png",
          "hair_front.png", "ahoge.png"]
preview = Image.new("RGBA", (W, H), (27, 27, 28, 255))  # bg #1B1B1C
for name in layers:
    preview.alpha_composite(Image.open(os.path.join(OUT, name)))
preview.save(os.path.join(os.path.dirname(__file__), "..", "preview.png"))
print("preview.png written")
