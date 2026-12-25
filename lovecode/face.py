"""Find the face, eyes and smile in any photo.  All points are fractions 0..1."""
import hashlib
import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .common import ASSETS


@lru_cache(maxsize=None)
def cascade(name):
    path = ASSETS / f"haarcascade_{name}.xml"
    if not str(path).isascii():                  # OpenCV cannot open such paths
        copy = Path(tempfile.gettempdir()) / path.name
        shutil.copyfile(path, copy)
        path = copy
    found = cv2.CascadeClassifier(str(path))
    if found.empty():
        raise SystemExit(f"Could not load {path.name}")
    return found


def skin_share(rgb, box):
    """How much of the middle of a box is skin coloured."""
    x, y, w, h = box
    patch = rgb[y + h // 4:y + h * 7 // 8, x + w // 4:x + w * 3 // 4]
    ycc = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    return float(np.mean((cr > 135) & (cr < 180) & (cb > 80) & (cb < 135)))


def best_face(rgb, gray):
    """The most certain, most skin coloured, biggest face.  Posters, cups and QR codes
    can fool a detector, so a weak hit only counts if it also has two eyes."""
    finder = cascade("frontalface_alt2")
    side = max(40, min(gray.shape) // 12)
    for step, neighbours in ((1.06, 3), (1.03, 2)):
        found = []
        for image in (gray, cv2.equalizeHist(gray)):
            boxes, counts = finder.detectMultiScale2(image, step, neighbours,
                                                     minSize=(side, side))
            for box, n in zip(boxes, counts):
                if n >= 15 or find_eyes(gray, box)[1] == 2:
                    score = int(n) * (0.15 + skin_share(rgb, box)) * box[2]
                    found.append((score, list(box)))
        if found:
            return max(found, key=lambda item: item[0])[1]
    return None


def find_eyes(gray, box):
    """Left and right eye centres inside the face box (with sensible defaults),
    and how many of the two were really seen."""
    x, y, w, h = box
    top, bottom = y + int(h * 0.2), y + int(h * 0.58)
    eyes, seen = [], 0
    for side, guess in ((0, 0.31), (1, 0.69)):
        x0, x1 = x + int(w * (0.08 + 0.42 * side)), x + int(w * (0.50 + 0.42 * side))
        region = cv2.equalizeHist(gray[top:bottom, x0:x1])
        point = (x + w * guess, y + h * 0.40)
        for name in ("eye", "eye_tree_eyeglasses"):
            hits = cascade(name).detectMultiScale(region, 1.05, 4, minSize=(w // 10, w // 10))
            if len(hits):
                best = min(hits, key=lambda e: abs(x0 + e[0] + e[2] / 2 - point[0])
                           + abs(top + e[1] + e[3] / 2 - point[1]))
                point = (x0 + best[0] + best[2] / 2, top + best[1] + best[3] / 2)
                seen += 1
                break
        eyes.append(point)
    return eyes, seen


def find_smile(rgb, box, eyes):
    """The reddest row in the lower face is almost always the lips."""
    x, y, w, h = box
    middle = (eyes[0][0] + eyes[1][0]) / 2
    top, bottom = y + int(h * 0.70), min(rgb.shape[0], y + int(h * 0.90))
    strip = rgb[top:bottom, max(0, int(middle - w * 0.14)):int(middle + w * 0.14)]
    if strip.size == 0:
        return middle, y + h * 0.78
    redness = cv2.cvtColor(strip, cv2.COLOR_RGB2LAB)[..., 1].mean(axis=1)
    redness = cv2.GaussianBlur(redness.astype(np.float32)[:, None], (1, 0), h * 0.012)[:, 0]
    pull = np.abs(np.linspace(top, bottom, len(redness)) - (y + h * 0.78)) / h
    return middle, top + int(np.argmax(redness - pull * 25))


def detect(rgb):
    """Points for a photo.  Falls back to 'face in the upper middle' if none is found."""
    height, width = rgb.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    box = best_face(small, gray)
    found = box is not None
    if found:
        eyes, _ = find_eyes(gray, box)
        smile = find_smile(small, box, eyes)
    else:
        side = int(min(small.shape[:2]) * 0.34)
        box = ((small.shape[1] - side) // 2, int(small.shape[0] * 0.18), side, side)
        x, y, w, h = box
        eyes = [(x + w * 0.31, y + h * 0.4), (x + w * 0.69, y + h * 0.4)]
        smile = (x + w * 0.5, y + h * 0.78)
    x, y, w, h = [float(v) for v in box]
    sw, sh = small.shape[1], small.shape[0]

    def fraction(p):
        return [round(float(p[0]) / sw, 4), round(float(p[1]) / sh, 4)]

    return {"found": found,
            "face": fraction((x + w / 2, y + h / 2)) + [round(w / sw, 4), round(h / sh, 4)],
            "eyes": [fraction(eyes[0]), fraction(eyes[1])],
            "smile": fraction(smile),
            "third": fraction((x + w / 2, min(sh * 0.92, y + h * 1.9))),
            "third_name": "heart",
            "outline": None}


def points_file(photo):
    return Path(photo).with_suffix(".points.json")


def fingerprint(photo):
    return hashlib.md5(Path(photo).read_bytes()).hexdigest()


def points_for(photo, rgb):
    """Automatic points, replaced by <photo>.points.json if it was made for this photo."""
    points = detect(rgb)
    saved = points_file(photo)
    if saved.exists():
        data = json.loads(saved.read_text(encoding="utf-8"))
        if data.get("made_for") == fingerprint(photo):
            points.update({k: v for k, v in data.items() if k != "made_for"})
            points["found"] = True
    return points


def check(photo, rgb, points):
    """Save check.jpg with the points drawn, and a points file that can be edited."""
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    thick = max(2, w // 300)
    cx, cy, fw, fh = points["face"]
    cv2.rectangle(image, (int((cx - fw / 2) * w), int((cy - fh / 2) * h)),
                  (int((cx + fw / 2) * w), int((cy + fh / 2) * h)), (80, 220, 80), thick)
    for name, p in (("eye", points["eyes"][0]), ("eye", points["eyes"][1]),
                    ("smile", points["smile"]), (points["third_name"], points["third"])):
        at = (int(p[0] * w), int(p[1] * h))
        cv2.circle(image, at, thick * 5, (0, 180, 255), thick)
        cv2.putText(image, name, (at[0] + thick * 7, at[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    w / 1800, (0, 180, 255), thick)
    out = Path(photo).with_name(Path(photo).stem + "_check.jpg")
    cv2.imencode(".jpg", image)[1].tofile(str(out))
    saved = points_file(photo)
    old = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    if old.get("made_for") != fingerprint(photo):
        data = {"made_for": fingerprint(photo)}
        data.update({k: points[k] for k in ("face", "eyes", "smile", "third", "third_name")})
        saved.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return out, saved
