"""The opening: "I love you" surrounded by every language while the camera pulls away."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import font, smooth

W, AH = 1080, 1130
CENTRE = (540, 553)                      # where "I love you" sits on screen
PITCH, TALL = 150, 182                   # row spacing and sprite height in world units
LEVELS = (1.0, 0.5, 0.25, 0.125, 0.0625)
CW, CH = 2200, 2320                      # canvas of each zoom level
BACK = np.float32((16, 10, 5))
PALETTE = ((255, 228, 182), (255, 204, 130), (240, 162, 112), (224, 154, 80), (255, 242, 214))
# screen size of the world over time (1 = opening close-up)
ZOOM = ((0, 1.0), (0.2, 0.985), (0.4, 0.93), (0.8, 0.79), (1.2, 0.62), (1.6, 0.45),
        (2.0, 0.305), (2.4, 0.2), (2.8, 0.125), (3.4, 0.08), (4.4, 0.063))


def zoom_at(t):
    times, sizes = zip(*ZOOM)
    return float(np.exp(np.interp(t, times, np.log(sizes))))


class WordField:
    def __init__(self, words):
        self.layout = self.make_layout(words)
        self.levels = [self.draw_level(words, s) for s in LEVELS]
        self.hero = self.draw_hero()
        yy, xx = np.ogrid[0:AH, 0:W]
        away = ((xx - CENTRE[0]) / 640.0) ** 2 + ((yy - CENTRE[1]) / 600.0) ** 2
        self.haze = (np.exp(-away)[..., None] * np.float32((88, 52, 22))).astype(np.float32)

    @staticmethod
    def make_layout(words):
        """(x, y, word, colour, brightness, blur, birth time) in world units."""
        rng = np.random.default_rng(11)
        half_w, half_h = CW / 2 / LEVELS[-1], CH / 2 / LEVELS[-1]
        widths = [s.shape[1] * TALL / s.shape[0] for _, s in words]
        items, bag = [], []
        for row in range(int(-half_h / PITCH) - 1, int(half_h / PITCH) + 2):
            x = -half_w - rng.uniform(0, 500)
            if abs(row) <= 3:            # keep the opening rows staggered around the title
                x = -(int(half_w / 560) + 1) * 560 + rng.uniform(-260, 260)
            y = row * PITCH
            while x < half_w:
                if not bag:
                    bag = list(rng.permutation(len(words)))
                i = bag.pop()
                width = widths[i]
                if abs(y) < 120 and x + width > -450 and x < 450:      # title space
                    x = 450
                    bag.append(i)
                    continue
                far = np.hypot((x + width / 2) / 700, y / 620)
                birth = -0.05 + 0.55 * min(1.0, far) ** 1.2 + rng.uniform(0, 0.34)
                items.append((x, y - TALL / 2, i, int(rng.integers(len(PALETTE))),
                              rng.uniform(0.5, 1.0), rng.random() < 0.28, birth))
                x += width + rng.uniform(6, 34)
        return items

    def draw_level(self, words, scale):
        tall = max(2, round(TALL * scale))
        sharp, soft = {}, {}
        colour = np.zeros((CH, CW, 3), np.uint8)
        born = np.zeros((CH, CW), np.float32)
        for x, y, i, c, bright, blurred, birth in self.layout:
            px, py = int(x * scale + CW / 2), int(y * scale + CH / 2)
            if px > CW or py > CH or py + tall < 0:
                continue
            if i not in sharp:
                s = words[i][1]
                sharp[i] = cv2.resize(s, (max(1, s.shape[1] * tall // s.shape[0]), tall),
                                      interpolation=cv2.INTER_AREA)
            mask = sharp[i]
            if blurred and scale >= 0.25:
                if i not in soft:
                    soft[i] = cv2.GaussianBlur(mask, (0, 0), 5 * scale)
                mask = soft[i]
            h, w = mask.shape
            x0, x1, y0, y1 = max(0, px), min(CW, px + w), max(0, py), min(CH, py + h)
            if x1 <= x0 or y1 <= y0:
                continue
            part = mask[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) * (bright / 255)
            paint = (part[..., None] * np.float32(PALETTE[c])).astype(np.uint8)
            np.maximum(colour[y0:y1, x0:x1], paint, out=colour[y0:y1, x0:x1])
            born[y0:y1, x0:x1][part > 4 / 255] = birth
        return colour, born

    @staticmethod
    def draw_hero():
        """The glowing "I love you" at twice its opening size."""
        face = font("PlayfairRomanVF.ttf", 344, weight=800)
        size = (2000, 680)
        ink = Image.new("L", size, 0)
        ImageDraw.Draw(ink).text((size[0] / 2, size[1] / 2), "I love you", font=face,
                                 fill=255, anchor="mm")
        halo = np.array(ink.filter(ImageFilter.GaussianBlur(34)), np.float32) / 255
        near = np.array(ink.filter(ImageFilter.GaussianBlur(10)), np.float32) / 255
        ink = np.array(ink, np.float32) / 255
        light = (halo[..., None] * np.float32((255, 160, 70)) * 1.1
                 + near[..., None] * np.float32((255, 196, 120)) * 0.7)
        alpha = ink[..., None]
        return light * (1 - alpha) + np.float32((255, 240, 212)) * alpha, ink

    def frame(self, t):
        k = zoom_at(t)
        index = next((i for i in range(len(LEVELS) - 1, -1, -1) if LEVELS[i] >= k * 0.999), 0)
        scale = LEVELS[index]
        colour, born = self.levels[index]
        r = k / scale
        m = np.float32([[r, 0, CENTRE[0] - CW / 2 * r], [0, r, CENTRE[1] - CH / 2 * r]])
        art = cv2.warpAffine(colour, m, (W, AH), flags=cv2.INTER_LINEAR).astype(np.float32)
        if t < 1.8:
            when = cv2.warpAffine(born, m, (W, AH), flags=cv2.INTER_NEAREST)
            art *= np.clip((t - when) / 0.35, 0, 1)[..., None]
        art *= 1 - 0.45 * smooth(2.2, 3.5, t)                 # settles down before the photo
        glow = cv2.GaussianBlur(cv2.resize(art, (W // 4, AH // 4)), (0, 0), 5)
        art += cv2.resize(glow, (W, AH)) * 0.65
        warmth = smooth(1.0, 2.4, t) * (1 - 0.4 * smooth(2.6, 3.6, t))
        art += BACK + self.haze * warmth           # golden light behind the crowd

        fade = 1 - smooth(1.9, 2.7, t)
        if fade > 0:                                          # the title shrinks with the world
            light, ink = self.hero
            size = k / 2
            m = np.float32([[size, 0, CENTRE[0] - light.shape[1] / 2 * size],
                            [0, size, CENTRE[1] - light.shape[0] / 2 * size]])
            shine = cv2.warpAffine(light, m, (W, AH), flags=cv2.INTER_AREA)
            solid = cv2.warpAffine(ink, m, (W, AH))[..., None] * fade
            art = art * (1 - solid) + shine * solid + shine * (1 - solid) * fade * 0.75
        return np.clip(art, 0, 255).astype(np.uint8)
