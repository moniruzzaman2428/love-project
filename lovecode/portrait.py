"""Turn the photo into rows of "I love you": a warm sepia art and a true-colour one."""
import bisect

import cv2
import numpy as np

MW, MH = 4320, 4520                  # master size: room to zoom 4x and to print
SEPIA = ((0, 64, 128, 192, 255),     # brightness -> (r, g, b)
         ((11, 58, 134, 210, 255), (7, 40, 106, 186, 242), (4, 26, 80, 153, 218)))


def crop(rgb, points):
    """Frame the person: face in the upper middle, every zoom point inside."""
    ph, pw = rgb.shape[:2]
    cx, cy, fw, _ = points["face"]
    lowest = max(points["third"][1], points["smile"][1])
    aspect = MW / MH
    width = max(fw * pw / 0.27, (lowest - cy) * ph / 0.47 * aspect)
    width = min(width, pw, ph * aspect)
    height = width / aspect
    x0 = min(max(cx * pw - width / 2, 0), pw - width)
    y0 = min(max(cy * ph - height * 0.36, 0), ph - height)
    scale = MW / width
    matrix = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    source = rgb
    if scale < 0.7:                  # very large photos: shrink first to avoid jagged edges
        source = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        matrix = np.float32([[1, 0, -x0 * scale], [0, 1, -y0 * scale]])
    master = cv2.warpAffine(source, matrix, (MW, MH), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT)

    def to_master(p):
        return ((p[0] * pw - x0) * scale, (p[1] * ph - y0) * scale)

    return master, to_master, scale * pw, scale * ph


def person_mask(master, face, outline):
    """Soft mask of the person, guessed from where the face is (GrabCut)."""
    w, h = MW // 6, MH // 6
    small = cv2.cvtColor(cv2.resize(master, (w, h), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2BGR)
    cx, cy, fw, fh = (v / 6 for v in face)
    chin = cy + fh * 0.5

    def poly(points):
        return [np.array(points, np.int32)]

    likely = np.zeros((h, w), np.uint8)
    if outline:
        cv2.fillPoly(likely, poly([[x / 6, y / 6] for x, y in outline]), 1)
        sure = cv2.erode(likely, np.ones((13, 13), np.uint8))
    else:
        cv2.ellipse(likely, (int(cx), int(cy - fh * 0.08)), (int(fw * 0.66), int(fh * 0.82)),
                    0, 0, 360, 1, -1)
        cv2.fillPoly(likely, poly([(cx - fw * 0.5, cy), (cx + fw * 0.5, cy),
                                   (cx + fw * 1.55, chin + fh * 0.7), (cx + fw * 1.8, h),
                                   (cx - fw * 1.8, h), (cx - fw * 1.55, chin + fh * 0.7)]), 1)
        sure = np.zeros_like(likely)
        cv2.ellipse(sure, (int(cx), int(cy)), (int(fw * 0.3), int(fh * 0.36)), 0, 0, 360, 1, -1)
        cv2.rectangle(sure, (int(cx - fw * 0.3), int(chin + fh * 0.5)),
                      (int(cx + fw * 0.3), int(min(h - 4, chin + fh * 1.3))), 1, -1)
    near = cv2.dilate(likely, np.ones((17, 17), np.uint8))
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[near == 1] = cv2.GC_PR_BGD
    mask[likely == 1] = cv2.GC_PR_FGD
    mask[sure == 1] = cv2.GC_FGD
    cv2.setRNGSeed(7)
    try:
        cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 6,
                    cv2.GC_INIT_WITH_MASK)
        person = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) & near
    except cv2.error:                # flat pictures with nothing to separate
        person = likely
    n, labels, stats, _ = cv2.connectedComponentsWithStats(person)
    if n > 1:
        person = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    soft = cv2.GaussianBlur(person.astype(np.float32), (0, 0), 3)
    return cv2.resize(soft, (MW, MH), interpolation=cv2.INTER_LINEAR)


def word_rows(words, pitch, tall, seed=3):
    """Rows of phrases as a mask, plus where each language ended up."""
    rng = np.random.default_rng(seed)
    sprites = [cv2.resize(s, (max(1, s.shape[1] * tall // s.shape[0]), tall),
                          interpolation=cv2.INTER_AREA) for _, s in words]
    page = np.zeros((MH, MW), np.uint8)
    rows, count = [], 0
    bag = []
    for y in range(-4, MH, pitch):
        x = -int(rng.integers(0, 160))
        row = []
        while x < MW:
            if not bag:
                bag = list(rng.permutation(len(words)))
            i = bag.pop()
            s = sprites[i]
            x0, x1 = max(0, x), min(MW, x + s.shape[1])
            y0, y1 = max(0, y), min(MH, y + tall)
            if x1 > x0 and y1 > y0:
                part = (s[y0 - y:y1 - y, x0 - x:x1 - x] * rng.uniform(0.68, 1.0)).astype(np.uint8)
                np.maximum(page[y0:y1, x0:x1], part, out=page[y0:y1, x0:x1])
                row.append((x0, words[i][0]))
                count += 1
            x += s.shape[1] + 2
        rows.append(row)
    return page, rows, count


class Portrait:
    def __init__(self, rgb, points, words):
        master, to_master, sw, sh = crop(rgb, points)
        fx, fy = to_master(points["face"][:2])
        self.face = (fx, fy, points["face"][2] * sw, points["face"][3] * sh)
        self.eyes = [to_master(p) for p in points["eyes"]]
        self.smile = to_master(points["smile"])
        self.third = to_master(points["third"])
        outline = points.get("outline")
        if outline:
            outline = [to_master(p) for p in outline]
        person = person_mask(master, self.face, outline)

        # local contrast, then an exposure that suits dark and bright photos alike
        lab = cv2.cvtColor(master, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(1.5, (8, 8)).apply(lab[..., 0])
        natural = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        gray = cv2.cvtColor(natural, cv2.COLOR_RGB2GRAY)
        fw, fh = int(self.face[2]), int(self.face[3])
        skin = gray[max(0, int(fy - fh * 0.3)):int(fy + fh * 0.35):4,
                    max(0, int(fx - fw * 0.3)):int(fx + fw * 0.3):4]
        low = float(np.percentile(gray[::8, ::8], 3))
        middle = float(np.median(skin)) if skin.size else 128.0
        gamma = np.clip(np.log(0.64) / np.log(np.clip((middle - low) / (245 - low), 0.08, 0.92)),
                        0.6, 1.8)
        curve = (np.clip((np.arange(256) - low) / (245 - low), 0, 1) ** gamma * 255)
        curve = curve.astype(np.float32)
        light = curve[gray]
        soft = cv2.GaussianBlur(light, (0, 0), 7)
        light = np.clip(light + (light - soft) * 0.7, 0, 255)     # crisper eyes and lips

        # dark surroundings, lit person, a little extra light on the face
        yy, xx = np.ogrid[0:MH, 0:MW]
        xx, yy = xx.astype(np.float32), yy.astype(np.float32)
        glow = np.exp(-((((xx - fx) / (fw * 0.8)) ** 2 + ((yy - fy) / (fh * 0.85)) ** 2) ** 2))
        edge = ((xx / MW - 0.5) / 0.66) ** 2 + ((yy / MH - 0.45) / 0.74) ** 2
        vignette = np.clip(1.25 - edge * 0.8, 0.3, 1.0)
        keep = (0.24 + 0.76 * person) * vignette
        light = np.clip(light * keep * (1 + 0.1 * glow), 0, 255).astype(np.uint8)

        # the same number of text rows across every face, whatever the photo
        self.pitch = int(np.clip(round(fw / 84), 9, 20))
        page, self.rows, self.count = word_rows(words, self.pitch, round(self.pitch * 1.28))
        # the picture is made only of letters: almost nothing shows between them
        bold = cv2.dilate(page, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        page = cv2.addWeighted(page, 0.5, bold, 0.5, 0)      # a little bolder, still readable
        text = np.clip(page.astype(np.float32) / 255 * 1.25, 0, 1)
        floor = 0.04
        strength = floor + text * (1.7 + 0.2 * glow - floor)
        del glow, edge

        self.sepia = np.empty_like(master)
        self.colour = np.empty_like(master)
        level = light.astype(np.float32)
        for c in range(3):
            tone = np.interp(level, SEPIA[0], SEPIA[1][c]).astype(np.float32)
            self.sepia[..., c] = np.clip(tone * strength + text * (13, 9, 5)[c], 0, 255)
        # real colours: brighten by one gain per pixel so skin never turns red
        gain = (curve[gray] + 12) / (gray.astype(np.float32) + 12) * keep * strength
        for c in range(3):
            soft_colour = natural[..., c] * np.float32(0.8) + gray * np.float32(0.2)
            self.colour[..., c] = np.clip(soft_colour * gain + text * (13, 9, 5)[c], 0, 255)

    def language_at(self, x, y):
        row = self.rows[min(len(self.rows) - 1, max(0, int((y + 4) // self.pitch)))]
        if not row:
            return ""
        i = max(0, bisect.bisect_right([start for start, _ in row], x) - 1)
        return row[i][1]
