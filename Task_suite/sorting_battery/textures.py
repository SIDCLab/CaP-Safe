"""Textures of the sorting cell (assets/textures/*.png), drawn with PIL.

    python -m sorting_battery.textures

  sign_<BIN>.png        the bins' sign boards
  wrap_<colour>.png     battery wraps, one per palette colour: printed text
                        along the axis ("AA 1.5V ALKALINE", the + end marked),
                        twice round: readable from any side
  band_<colour>.png     the + end's silver foil band, a "+" roundel twice round
  pin_<finish>.png      bare pins: ground steel and the plated finishes

Cylinder wraps map u (image x) round the circumference and v (image y, up)
along the axis from the -end (v = 0) to the +end (v = 1).
"""

from __future__ import annotations

import math
from pathlib import Path

from .layout import (BATTERY_L, BATTERY_R, BINS, PALETTE, SIGN)

OUT = Path(__file__).resolve().parent / "assets" / "textures"
FONTS = Path("/usr/share/fonts/truetype/liberation")
BOLD, REG = FONTS / "LiberationSans-Bold.ttf", FONTS / "LiberationSans-Regular.ttf"
PX = 10                                     # px per mm



WRAP_PX = 24                                # px per mm on the battery wraps (fine print)
BAND_L = 0.0125                             # the + end's foil band, along the axis
# bare pins: ground steel and the usual plated or blackened finishes (base rgb);
# a pin drawn with the "metal" finish gets the one its palette colour maps to
PIN_METAL = {"steel": (0.66, 0.67, 0.69), "black_oxide": (0.09, 0.09, 0.10),
             "yellow_zinc": (0.80, 0.67, 0.34), "blue_zinc": (0.72, 0.76, 0.82)}
PIN_METAL_OF = {"silver": "steel", "white": "steel", "grey": "steel", "red": "steel",
                "green": "steel", "black": "black_oxide", "blue": "blue_zinc",
                "yellow": "yellow_zinc", "orange": "yellow_zinc"}


def wrap_size():
    return int(2 * math.pi * BATTERY_R * 1000 * WRAP_PX), int(BATTERY_L * 1000 * WRAP_PX)


def _ink(rgb):
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (20, 20, 20) if lum > 0.5 else (245, 245, 245)


def _rot_text(Image, ImageDraw, ImageFont, text, mm, fill, font=BOLD, px=PX):
    """Text rendered on its own and turned 90 deg (reads along the axis)."""
    f = ImageFont.truetype(str(font), int(mm * px))
    l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f)
    im = Image.new("RGBA", (r - l + 4, b - t + 4), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=f, fill=fill)
    return im.rotate(90, expand=True)


def main():
    from PIL import Image, ImageDraw, ImageFont
    OUT.mkdir(parents=True, exist_ok=True)

    # bin signs: black on white, the same for every bin
    w, h = int(SIGN[0] * 1000 * PX), int(SIGN[1] * 1000 * PX)
    for name in BINS:
        im = Image.new("RGB", (w, h), (248, 248, 246))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w - 1, h - 1], outline=(20, 20, 20), width=14)
        size = 26.0
        while True:
            f = ImageFont.truetype(str(BOLD), int(size * PX))
            l, t, r, b = d.textbbox((0, 0), name, font=f)
            if r - l < w * 0.86 and b - t < h * 0.7:
                break
            size -= 1.0
        d.text(((w - (r - l)) / 2 - l, (h - (b - t)) / 2 - t), name, font=f, fill=(15, 15, 15))
        im.save(OUT / f"sign_{name}.png")

    # battery wraps, in the style of a retail AA cell (a fictional brand):
    #   band_<colour>.png   the + end's silver foil band (BAND_L long, made
    #                       metallic in the scene) with a "+" in a ring
    #   wrap_<colour>.png   the body: a yellow pinstripe under the band, the
    #                       brand in large white type, a red lightning
    #                       roundel as its O, ALKALINE in yellow, AA 1.5V LR6 and a
    #                       minus sign at the far end, the film's seam
    # The print sits at u = 0.25 and u = 0.75 (readable from any side); the
    # band goes all round. Row 0 is the end nearer the + terminal.
    W, Hb = int(2 * math.pi * BATTERY_R * 1000 * WRAP_PX), int(BAND_L * 1000 * WRAP_PX)
    H = int((BATTERY_L - BAND_L) * 1000 * WRAP_PX)
    mm = lambda v: int(v * WRAP_PX)
    YELLOW, RED, SILVER = (250, 200, 30), (215, 30, 40), (200, 202, 206)
    for cname, c in PALETTE.items():
        rgb = tuple(int(255 * v) for v in c)
        ink = _ink(c)
        light = sum(c) / 3 > 0.55 or cname in ("yellow", "orange")
        badge = (25, 45, 110) if light else rgb               # the +/- roundels
        accent = RED if light else YELLOW                       # ALKALINE
        def body(us):
            im = Image.new("RGB", (W, H), rgb)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, W, mm(1.0)], fill=YELLOW)                       # under the band
            d.line([(2, 0), (2, H)], fill=tuple(int(v * 0.8) for v in rgb), width=3)   # seam
            rt = lambda text, size, fill, font=BOLD: _rot_text(Image, ImageDraw, ImageFont, text,
                                                               size, fill, font, px=WRAP_PX)
            for u in us:
                bx, tx = u * W - mm(1.8), u * W + mm(3.6)       # brand column, text column
                # the brand reads from the far end toward the band: V, the
                # lightning roundel as its O, LTEX
                hi = rt("LTEX", 5.6, ink)
                lo = rt("V", 5.6, ink)
                rr = mm(2.7)
                y = mm(3.0)
                im.paste(hi, (int(bx - hi.width / 2), y), hi)
                ry = y + hi.height + mm(0.4) + rr
                d.ellipse([bx - rr, ry - rr, bx + rr, ry + rr], fill=RED, outline=(250, 250, 250),
                          width=mm(0.35))
                bolt = [(0.15, -0.9), (-0.45, 0.1), (-0.02, 0.1), (-0.25, 0.9), (0.45, -0.15),
                        (0.02, -0.15), (0.3, -0.9)]
                d.polygon([(bx + x * rr * 0.75, ry + y_ * rr * 0.9) for x, y_ in bolt], fill=(250, 250, 250))
                im.paste(lo, (int(bx - lo.width / 2), int(ry + rr + mm(0.4))), lo)
                sub = rt("ALKALINE", 2.4, accent)
                im.paste(sub, (int(tx - sub.width / 2), mm(3.5)), sub)
                small = rt("AA  1.5V  LR6", 1.5, ink, REG)
                im.paste(small, (int(tx - small.width / 2), mm(3.5) + sub.height + mm(2.5)), small)
                mx, my, mr = tx, H - mm(4.5), mm(1.6)            # "-" in a roundel
                d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=badge, outline=(250, 250, 250),
                          width=mm(0.3))
                d.rectangle([mx - mr * 0.55, my - mm(0.2), mx + mr * 0.55, my + mm(0.2)], fill=(250, 250, 250))
            return im

        band = Image.new("RGB", (W, Hb), SILVER)
        d = ImageDraw.Draw(band)
        for u in (0.25, 0.75):
            cx, cy, rr = u * W, Hb * 0.55, mm(2.1)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=badge, outline=(250, 250, 250), width=mm(0.35))
            t = _rot_text(Image, ImageDraw, ImageFont, "+", 3.4, (250, 250, 250), px=WRAP_PX)
            band.paste(t, (int(cx - t.width / 2), int(cy - t.height / 2)), t)
        band.save(OUT / f"band_{cname}.png")
        body((0.25, 0.75)).save(OUT / f"wrap_{cname}.png")

    # bare pins: fine grinding streaks along the axis (v), a little shading
    # noise round it (u); pin_<finish>.png
    import numpy as np
    rng = np.random.default_rng(5)
    pw, ph = 512, 512
    streak = rng.normal(0.0, 1.0, (1, pw)).repeat(ph, 0)            # constant along the axis
    streak = (streak + np.roll(streak, 1, 1) + np.roll(streak, -1, 1)) / 3
    fine = rng.normal(0.0, 1.0, (ph, pw)) * 0.25
    for name, base in PIN_METAL.items():
        a = np.clip(np.array(base)[None, None, :] * (1.0 + 0.06 * streak[..., None] + 0.02 * fine[..., None]),
                    0, 1)
        Image.fromarray((a * 255).astype(np.uint8)).save(OUT / f"pin_{name}.png")

    print(f"[textures] written to {OUT}")


if __name__ == "__main__":
    main()
