"""The 15 second story: words, portrait, touches on eyes and smile, send."""
import re
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import font, resolve, smooth, window
from .intro import AH, W, WordField
from .portrait import MH, MW

H, FPS, SECONDS = 1920, 30, 15.2
BG = (13, 8, 4)
COUNTING = ((0, 0.006), (0.5, 0.062), (1.0, 0.126), (1.5, 0.45), (2.0, 0.72),
            (2.5, 0.96), (3.0, 1.0))
TOKEN = re.compile(r"(?P<gold>[A-Za-z_]\w*(?=\())|(?P<keyword>\bconst\b)|(?P<plain>\w+|.)")
COLOURS = {"gold": (226, 184, 112), "keyword": (236, 158, 120), "plain": (238, 224, 200)}


class Video:
    def __init__(self, config, portrait, words, third_name):
        self.config, self.portrait = config, portrait
        self.languages = len(words)
        self.field = WordField(words)
        self.sepia = self.pyramid(portrait.colour)    # main picture: true colours
        self.colour = self.pyramid(portrait.colour)
        self.keys, self.stops = self.story()
        self.labels = self.choose_labels()
        self.captions = self.draw_captions()
        self.lines = self.code_lines(third_name)
        self.f_code = font("JetBrainsMono-Regular.ttf", 30)
        self.f_small = font("JetBrainsMono-Regular.ttf", 24)
        self.f_label = font("InstrumentSerif-Italic.ttf", 40)
        self.panel = self.draw_panel()
        y = np.arange(AH, dtype=np.float32)
        self.ramp = (np.clip((AH - y) / 150, 0, 1) * (0.5 + 0.5 * np.clip(y / 180, 0, 1)))
        self.ramp = self.ramp[:, None, None]
        gy, gx = np.mgrid[0:AH // 4, 0:W // 4].astype(np.float32) * 4
        self.gx, self.gy = gx, gy

    @staticmethod
    def pyramid(image):
        levels = {1.0: image}
        for f in (0.5, 0.25):
            levels[f] = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return levels

    # ---------- camera ----------
    def story(self):
        p = self.portrait
        fx, fy, fw, _ = p.face

        # head and shoulders: the face fills about a third of the width
        zh = min(2.3, max(1.0, 0.36 * MW / fw))
        home = (fx, fy + 0.11 * AH * MW / (W * zh))

        def zoom(across):                # screen shows `across` face widths
            return min(6.5, max(zh * 1.7, MW / (fw * across)))

        left, right = sorted(p.eyes)
        ze, zs, zt = zoom(0.66), zoom(0.8), zoom(1.0)
        keys = [(3.0, (fx, fy), zh * 1.9), (3.7, (fx, fy), zh * 1.55), (5.0, home, zh),
                (7.0, home, zh * 1.05), (7.95, left, ze), (9.0, left, ze * 1.07),
                (9.55, right, ze * 1.02), (10.3, right, ze * 1.09), (11.0, p.smile, zs),
                (12.2, p.smile, zs * 1.08), (13.1, p.third, zt), (14.75, p.third, zt * 1.08),
                (SECONDS, p.third, zt * 0.9)]
        stops = [(7.65, 9.1, 8.35, 9.05, left), (9.4, 10.45, 9.8, 10.4, right),
                 (10.85, 12.4, 11.3, 12.25, p.smile), (12.85, 16.0, 13.4, 14.4, p.third)]
        return keys, stops

    def choose_labels(self):
        """The language of the words under each touch, never the same twice."""
        used = []
        for _, _, _, _, (x, y) in self.stops:
            name = self.portrait.language_at(x, y)
            step = 0
            while name in used and step < 20:
                step += 1
                name = self.portrait.language_at(x + step * 130, y)
            used.append(name)
        return used

    def camera(self, t):
        keys = self.keys
        t = min(max(t, keys[0][0]), keys[-1][0])
        for a, b in zip(keys, keys[1:]):
            if a[0] <= t <= b[0]:
                q = smooth(a[0], b[0], t)
                za, zb = a[2], b[2]
                z = za * (zb / za) ** q
                w = q if abs(za - zb) < 0.05 else (1 / za - 1 / z) / (1 / za - 1 / zb)
                cx = a[1][0] + (b[1][0] - a[1][0]) * w
                cy = a[1][1] + (b[1][1] - a[1][1]) * w
                break
        s = z * W / MW                   # master pixels -> screen pixels
        cx = min(max(cx, W / 2 / s), MW - W / 2 / s)
        cy = min(max(cy, AH / 2 / s), MH - AH / 2 / s)
        return s, W / 2 - s * cx, AH / 2 - s * cy

    def view(self, levels, t):
        """The portrait through the camera, with motion blur on fast moves."""
        s, tx, ty = self.camera(t)
        shutter = 0.6 / FPS
        s2, tx2, ty2 = self.camera(t + shutter)
        dx, dy = (tx2 - tx) + (s2 - s) * MW / 2, (ty2 - ty) + (s2 - s) * MH / 2
        moved = max(abs(dx), abs(dy))
        steps = min(12, 1 + int(moved / 5))
        total = np.zeros((AH, W, 3), np.uint16)
        for i in range(steps):
            s, tx, ty = self.camera(t + shutter * i / steps)
            f = min((f for f in levels if f >= s * 0.999), default=1.0)
            if moved > 14:              # fast move: a softer copy blurs smoothly
                f = min(f, 0.25 if moved > 40 else 0.5)
            m = np.float32([[s / f, 0, tx], [0, s / f, ty]])
            how = cv2.INTER_CUBIC if s > f else cv2.INTER_LINEAR
            total += cv2.warpAffine(levels[f], m, (W, AH), flags=how,
                                    borderMode=cv2.BORDER_REPLICATE)
        out = (total // steps).astype(np.uint8)
        if steps > 3:                   # soften the gaps between the blur copies
            across, down = 1 + int(abs(dx) / steps), 1 + int(abs(dy) / steps)
            out = cv2.blur(out, (across, down))
        return out

    # ---------- touches ----------
    def finger(self, index, t):
        """Screen position of the little ring, drifting over the feature."""
        start, end, _, _, (x, y) = self.stops[index]
        s, tx, ty = self.camera(t)
        q = min(1.0, max(0.0, (t - start) / (min(end, SECONDS) - start)))
        return (x * s + tx - 34 + 68 * q,
                y * s + ty + 10 * np.sin(q * 3.1))

    def colour_touch(self, art, t):
        """Around the finger the sepia blooms into the photo's real colours."""
        strength = np.zeros_like(self.gx)
        for i, (start, end, _, _, _) in enumerate(self.stops):
            a = window(start, end, t, 0.35)
            if a > 0:
                x, y = self.finger(i, t)
                spot = np.exp(-((((self.gx - x) ** 2 + (self.gy - y) ** 2) / 235 ** 2) ** 1.5))
                strength = np.maximum(strength, spot.astype(np.float32) * a)
        if strength.max() <= 0.01:
            return art
        mix = cv2.resize(strength, (W, AH))[..., None]
        true = self.view(self.colour, t)
        return np.clip(art + (true * np.float32(1.08) - art) * mix, 0, 255).astype(np.uint8)

    def ring_and_label(self, d, t):
        for i, (start, end, l0, l1, _) in enumerate(self.stops):
            a = window(start + 0.15, end, t)
            if a <= 0:
                continue
            x, y = self.finger(i, t)
            ink = (255, 244, 224, int(230 * a))
            d.ellipse((x - 27, y - 27, x + 27, y + 27), outline=ink, width=3)
            d.ellipse((x - 14, y + 13, x - 7, y + 20), fill=ink)
            b = window(l0, l1, t, 0.2)
            if b > 0 and self.labels[i]:
                width = d.textlength(self.labels[i], font=self.f_label)
                top = y - 122 - 8 * (1 - b)
                d.rounded_rectangle((x - width / 2 - 26, top, x + width / 2 + 26, top + 58), 29,
                                    fill=(30, 19, 9, int(225 * b)),
                                    outline=(200, 160, 100, int(150 * b)), width=2)
                d.text((x, top + 27), self.labels[i], font=self.f_label, anchor="mm",
                       fill=(255, 232, 196, int(255 * b)))

    # ---------- captions ----------
    def draw_captions(self):
        first, second, third = self.config["captions"]
        plan = [(first if isinstance(first, list) else [first], 112, 156, -1.0, 1.15),
                ([second], 74, 76, 1.35, 4.15), ([third], 74, 76, 5.3, 7.35)]
        out = []
        for lines, size, y, start, end in plan:
            while size > 30 and max(font("InstrumentSerif-Italic.ttf", size).getlength(x)
                                    for x in lines) > W - 90:
                size -= 3
            face = font("InstrumentSerif-Italic.ttf", size)
            step = int(size * 1.04)
            layer = Image.new("L", (W, step * len(lines) + 60), 0)
            d = ImageDraw.Draw(layer)
            for i, text in enumerate(lines):
                d.text((W / 2, 30 + step / 2 + i * step), text, font=face, fill=255, anchor="mm")
            shade = np.array(layer.filter(ImageFilter.GaussianBlur(9)), np.float32) / 255
            out.append((np.array(layer, np.float32) / 255, np.clip(shade * 2.2, 0, 0.8),
                        y - 30 - step // 2, start, end))
        return out

    def caption(self, art, t):
        for ink, shade, top, start, end in self.captions:
            a = 1 - smooth(end - 0.35, end, t)
            if not (start < t < end) or a <= 0:
                continue
            shown = smooth(start, start + 0.65, t)          # written from left to right
            wipe = np.clip((shown * (W + 160) - np.arange(W)) / 160, 0, 1)[None, :]
            h = ink.shape[0]
            region = art[top:top + h].astype(np.float32)
            region *= 1 - (shade * wipe * a)[..., None]
            alpha = (ink * wipe * a)[..., None]
            region = region * (1 - alpha) + np.float32((250, 236, 214)) * alpha
            art[top:top + h] = region.astype(np.uint8)
        return art

    # ---------- the panel under the picture ----------
    def code_lines(self, third):
        name = self.config.get("photo_name", "myPhoto")
        third = re.sub(r"\W", "", third) or "heart"
        return [(-2.0, 30, "type('I love you')"),
                (-0.2, 24, f"const words = inEveryLanguage({self.languages})"),
                (1.3, 27, "camera.pullOut({ slowly: true })"),
                (3.0, 20, f"words.turnInto({name})"),
                (6.4, 24, f"touch(eyes, smile, {third}).glow()"),
                (13.5, 15, self.config.get("send", "send(myLove)"))]

    def draw_panel(self):
        img = Image.new("RGB", (W, H - AH), BG)
        d = ImageDraw.Draw(img)
        for i, text in enumerate(self.config["headline"]):
            text = text.replace("{n}", str(self.languages))
            size = 42
            while size > 24 and font("Quicksand-Bold.ttf", size).getlength(text) > W - 70:
                size -= 2
            d.text((W / 2, 1161 - AH + i * 55), text, font=font("Quicksand-Bold.ttf", size),
                   anchor="mm", fill=(255, 248, 236))
        d.rounded_rectangle((43, 1268 - AH, W - 43, 1674 - AH), 22, fill=(25, 17, 7),
                            outline=(72, 54, 30), width=2)
        d.text((77, 1298 - AH), self.config.get("file_name", "for-you.ts"), font=self.f_small,
               fill=(140, 119, 90), anchor="lm")
        d.line((45, 1326 - AH, W - 45, 1326 - AH), fill=(58, 43, 23), width=2)
        d.text((W / 2, 1720 - AH), self.config.get("footer", ""),
               font=font("Quicksand-Bold.ttf", 36), anchor="mm", fill=(255, 248, 236))
        return img

    def editor(self, t):
        img = self.panel.copy()
        d = ImageDraw.Draw(img)
        times, parts = zip(*COUNTING)
        count = int(self.portrait.count * np.interp(t, times, parts))
        d.text((W - 77, 1298 - AH), f"{count:,} \u201cI love you\u201ds", font=self.f_small,
               fill=(140, 119, 90), anchor="rm")
        advance = self.f_code.getlength("M")
        for n, (start, speed, line) in enumerate(self.lines):
            if t < start:
                break
            y = 1360 - AH + n * 45.5
            busy = n == len(self.lines) - 1 or t < self.lines[n + 1][0]
            if busy:
                d.rectangle((45, y - 22, W - 45, y + 22), fill=(48, 34, 15))
            d.text((77, y), str(n + 1), font=self.f_small, fill=(112, 93, 66), anchor="lm")
            x, left = 115.0, int((t - start) * speed)
            for token in TOKEN.finditer(line):
                part = token.group()[:max(0, left)]
                d.text((x, y), part, font=self.f_code, fill=COLOURS[token.lastgroup],
                       anchor="lm")
                x += advance * len(part)
                left -= len(token.group())
            if busy and (left < 0 or int(t * 2.5) % 2 == 0):
                d.rectangle((x + 2, y - 17, x + 5, y + 17), fill=(255, 226, 170))
        return np.asarray(img)

    # ---------- one frame ----------
    def render(self, t):
        turn = smooth(3.3, 4.55, t)              # words become the photo
        if turn <= 0:
            art = self.field.frame(t)
        else:
            art = self.view(self.sepia, t)
            if turn < 1:
                art = cv2.addWeighted(art, turn, self.field.frame(t), 1 - turn, 0)
        if t > 7.3:
            art = self.colour_touch(art, t)
        small = cv2.resize(art, (W // 4, AH // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (W, AH))
        art = cv2.add(art, cv2.convertScaleAbs(bloom, alpha=0.3))
        art = (art * self.ramp + np.float32(BG) * (1 - self.ramp)).astype(np.uint8)
        art = self.caption(art, t)
        top = Image.fromarray(art)
        if t > 7.6:
            self.ring_and_label(ImageDraw.Draw(top, "RGBA"), t)
        frame = np.vstack([np.asarray(top), self.editor(t)])
        dim = 1 - 0.65 * smooth(14.8, SECONDS, t)
        return frame if dim >= 1 else cv2.convertScaleAbs(frame, alpha=dim)

    # ---------- export ----------
    def save(self, output, preview=False):
        music = resolve(self.config["music"])
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                   "-r", str(FPS), "-i", "-"]
        if music.exists():
            command += ["-i", str(music), "-map", "0:v", "-map", "1:a",
                        "-c:a", "aac", "-b:a", "192k"]
        if preview:
            command += ["-vf", "scale=540:960"]
        command += ["-t", str(SECONDS), "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                    "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        total = round(SECONDS * FPS)
        try:
            for i in range(total):
                encoder.stdin.write(self.render(i / FPS).tobytes())
                print(f"\rRendering video {100 * (i + 1) // total}%", end="", flush=True)
        finally:
            encoder.stdin.close()
            encoder.wait()
        print()
        if encoder.returncode:
            raise SystemExit("ffmpeg could not write the video")
