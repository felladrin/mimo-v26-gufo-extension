#!/usr/bin/env python3
"""Write the synthetic PPM images of the vision check to DIR: shapes, gradients and noise
(deterministic), in sizes that take each preprocessing path: native (256x192, 48 tokens, no
resize), resized (333x250), half-even rounding (400x272: 12.5 x 8.5 units round to 12 x 8),
capped (1600x1500: 50 x 47 units, over the 2116-token cap), enlarged to the minimum (40x30) and tall (96x544, a 3x17 grid
whose column order differs from its row order).
Usage: make_vision_images.py DIR"""
import os
import random
import sys

SIZES = {"native": (256, 192), "resized": (333, 250), "halfeven": (400, 272), "capped": (1600, 1500),
         "tiny": (40, 30), "tall": (96, 544)}


def pixel(x, y, w, h, rng):
    r = int(255 * x / max(1, w - 1))
    g = int(255 * y / max(1, h - 1))
    b = 128
    if (x - w * 0.3) ** 2 + (y - h * 0.4) ** 2 < (min(w, h) * 0.2) ** 2:  # red disc
        r, g, b = 230, 20, 30
    if w * 0.55 < x < w * 0.85 and h * 0.5 < y < h * 0.8:  # blue square
        r, g, b = 20, 40, 220
    n = rng.randint(-12, 12)
    return [max(0, min(255, c + n)) for c in (r, g, b)]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, (w, h) in SIZES.items():
        rng = random.Random(name)
        data = bytearray()
        for y in range(h):
            for x in range(w):
                data += bytes(pixel(x, y, w, h, rng))
        with open(os.path.join(out, name + ".ppm"), "wb") as f:
            f.write(b"P6\n%d %d\n255\n" % (w, h) + bytes(data))


main()
