"""Shared helpers: paths, settings, images, fonts and easing."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
FONTS, WORDS, ASSETS = ROOT / "fonts", ROOT / "words", ROOT / "assets"


def load_config(path=None):
    with open(path or ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def resolve(name):
    """Paths in the settings are relative to the project folder."""
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def font(name, size, weight=None):
    face = ImageFont.truetype(str(FONTS / name), size)
    if weight:                                   # variable fonts
        wanted = {b"Weight": weight, b"Optical size": 36}
        face.set_variation_by_axes(
            [wanted.get(a["name"], a["default"]) for a in face.get_variation_axes()])
    return face


def load_rgb(path):
    """Read a photo with Pillow (any language in the path, rotation honoured)."""
    if not Path(path).exists():
        raise SystemExit(f"Photo not found: {path}")
    try:
        with Image.open(path) as im:
            return np.array(ImageOps.exif_transpose(im).convert("RGB"))
    except OSError:
        raise SystemExit(f"Cannot read {path}. Please use a JPG or PNG photo.")


def load_words():
    """[(language, greyscale sprite)] for every words/NN_Language.png."""
    words = [(p.stem.split("_", 1)[-1], np.array(Image.open(p).convert("L")))
             for p in sorted(WORDS.glob("*.png"))]
    if not words:
        raise SystemExit("The words folder is empty")
    return words


def smooth(a, b, t):
    """0 before a, 1 after b, eased in between."""
    p = min(1.0, max(0.0, (t - a) / (b - a)))
    return p * p * p * (p * (p * 6 - 15) + 10)


def window(start, end, t, fade=0.25):
    """Fade in at start, fade out at end."""
    return smooth(start, start + fade, t) * (1 - smooth(end - fade, end, t))
