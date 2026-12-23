import json
import os
import re
import string
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
UNITS_JSON = os.path.join(DATA, "units.json")
FONTS = os.path.join(DATA, "fonts")
GAME = os.environ.get("GUILDREADER_GAME") or os.path.join(ROOT, "GameAssets", "extracted")
ICONS = os.path.join(GAME, "uniticons", "sprites")
SKILL_TEMPLATE = os.path.join(HERE, "templates", "skill_points.png")
DEBUG_DIR = os.environ.get("GUILDREADER_DEBUG")
USAGE = ("usage: python read.py <image, folder or pattern> [...]\n"
         "prints one JSON line per picture: ign, unit, count, rank, each with a status (ok or unknown)")

SKILL_OFFSET = (6, 4)
BOX_CARD_TITLE = (-130, -262, 120, -222)
ART_CENTER = (-14, -140)
ART_HALF = 90
COUNT_CUTS = (0.16, 0.22, 0.28)
COUNT_BOX = (63.5, -223.5, 102.4, -192.5)
BOX_RANK = (-116, -4, -33, 74)
BOX_FULLNAME = (-110, 85, 280, 200)
BOX_TITLE_TOP = -337
DIALOG_MIN_SCORE = 0.65
DIALOG_SURE_SCORE = 0.80
SKILL_WORD_WIDTH = 88
DIALOG_WORD_SCORE = 0.78
ART_SCALE = 0.415
ART_WORK = 0.7
ART_MIN_SCORE = 0.80
ART_MARGIN = 0.20


OCR_THREADS = 2
_ocr = None


def _rapid():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(use_cls=False, text_score=0.3, intra_op_num_threads=OCR_THREADS, inter_op_num_threads=1,
                        det_limit_side_len=960, det_limit_type="max")
    return _ocr


def ocr_arrays(arrs, modes=None):
    out = []
    for i, a in enumerate(arrs):
        if modes and modes[i] == "line":
            res, _ = _rapid()(a, use_det=False, use_cls=False, use_rec=True)
            h, w = a.shape[:2]
            out.append([{"text": t, "score": float(sc), "words": [{"text": t, "x": 0, "y": 0, "w": w, "h": h}]}
                        for t, sc in (res or []) if t])
            continue
        res, _ = _rapid()(a, use_cls=False)
        lines = []
        for box, text, score in res or []:
            xs, ys = [q[0] for q in box], [q[1] for q in box]
            x, y = min(xs), min(ys)
            lines.append({"text": text, "score": float(score), "words": [
                {"text": text, "x": int(round(x)), "y": int(round(y)),
                 "w": int(round(max(xs) - x)), "h": int(round(max(ys) - y))}]})
        out.append(lines)
    return out


def line_box(l):
    ws = l["words"]
    return (min(w["x"] for w in ws), min(w["y"] for w in ws),
            max(w["x"] + w["w"] for w in ws), max(w["y"] + w["h"] for w in ws))


def line_text(l):
    return re.sub(r"\s+", " ", l["text"]).strip()


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


LOOKALIKE = str.maketrans({"i": "1", "l": "1", "o": "0"})


def loose(s):
    return norm(s).translate(LOOKALIKE)


def save_debug(name, arr):
    if DEBUG_DIR:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, name + ".png"), arr)


_units = None
_icons = None


def load_units():
    global _units
    if _units is None:
        with open(UNITS_JSON, encoding="utf-8") as f:
            _units = json.load(f)
    return _units


def _one_apart(a, b):
    if a == b:
        return False
    if a.startswith(b) or b.startswith(a):
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def near_units(clue, text):
    key = "short" if clue == "title" else "name"
    return sorted({u["name"] for u in load_units() if _one_apart(loose(text), loose(u[key]))})


def near_names(clue, text):
    key = "short" if clue == "title" else "name"
    return sorted({u[key] for u in load_units() if _one_apart(loose(text), loose(u[key]))})


def load_icons():
    global _icons
    if _icons is None:
        _icons = {}
        for ic in sorted({u.get("icon") for u in load_units() if u.get("icon")}):
            a = cv2.imread(os.path.join(ICONS, ic + ".png"), cv2.IMREAD_UNCHANGED)
            if a is None or a.ndim < 3 or a.shape[2] < 4:
                continue
            for s in (0.97, 1.0, 1.03):
                f = ART_SCALE * ART_WORK * s
                t = cv2.resize(a, (round(a.shape[1] * f), round(a.shape[0] * f)), interpolation=cv2.INTER_AREA)
                _icons.setdefault(ic, []).append((t[..., :3].astype(np.float32),
                                                  t[..., 3:4].astype(np.float32) / 255))
    return _icons


def _find_label(T, g, min_score):
    H, W = g.shape
    f = min(1.0, 1300.0 / W)
    small = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else g
    coarse = []
    for s in np.exp(np.linspace(np.log(0.5), np.log(2.4), 45)):
        t = cv2.resize(T, None, fx=s * f, fy=s * f, interpolation=cv2.INTER_AREA)
        if t.shape[0] >= small.shape[0] or t.shape[1] >= small.shape[1]:
            continue
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED))
        coarse.append((mx, s, loc[0] / f, loc[1] / f))
    coarse.sort(reverse=True)
    best = None
    for _, s0, x0, y0 in coarse[:6]:
        for s in s0 * np.linspace(0.95, 1.05, 11):
            t = cv2.resize(T, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            th, tw = t.shape
            rx0, ry0 = max(0, int(x0 - tw * 0.2)), max(0, int(y0 - th))
            rx1, ry1 = min(W, int(x0 + tw * 1.2)), min(H, int(y0 + 2 * th))
            roi = g[ry0:ry1, rx0:rx1]
            if roi.shape[0] <= th or roi.shape[1] <= tw:
                continue
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))
            if best is None or mx > best[0]:
                best = (mx, s, rx0 + loc[0], ry0 + loc[1])
    if best is None or best[0] < min_score:
        return None
    mx, s, x, y = best
    return x, y, s, mx


def find_dialog(img):
    T = cv2.cvtColor(cv2.imread(SKILL_TEMPLATE), cv2.COLOR_BGR2GRAY)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hit = _find_label(T, g, DIALOG_MIN_SCORE)
    loose = False
    if hit is None or hit[3] < DIALOG_SURE_SCORE:
        word = _find_label(T[:, :SKILL_WORD_WIDTH], g, DIALOG_WORD_SCORE)
        if word is not None and (hit is None or (word[3] > hit[3] and max(abs(word[0] - hit[0]), abs(word[1] - hit[1])) > 8 * word[2])):
            hit, loose = word, True
    if hit is None:
        return None
    x, y, s, mx = hit
    return x + SKILL_OFFSET[0] * s, y + SKILL_OFFSET[1] * s, s, (min(mx, DIALOG_SURE_SCORE - 0.01) if loose else mx)


GLYPH = 48
LAKES = (os.path.join(GAME, "fonts", "TT-Lakes-Neue-Black.otf") if os.environ.get("GUILDREADER_LAKES") == "font"
         else os.path.join(DATA, "glyphs", "lakes"))
GLYPH_PX = 200
USE_PICTURES = os.environ.get("GUILDREADER_PICTURES") == "1" and os.path.isdir(ICONS)
TEMPLATE_FONTS = [os.path.join(FONTS, f)
                  for f in ("LiberationSans.ttf", "texgyreheros-regular.otf", "texgyreheros-bold.otf",
                            "BeVietnamPro-Bold.ttf")] + [LAKES]


def _truetype(path, size):
    from PIL import ImageFont
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


_glyph_pics = {}


def _glyph_picture(folder, text):
    key = (folder, text)
    if key not in _glyph_pics:
        p = os.path.join(folder, text + ".png")
        _glyph_pics[key] = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
    return _glyph_pics[key]
_templates = None
_template_holes = None


def _norm_glyph(m):
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = m.shape
    s = GLYPH / max(h, w)
    m = cv2.resize(m, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH, GLYPH), np.uint8)
    y, x = (GLYPH - m.shape[0]) // 2, (GLYPH - m.shape[1]) // 2
    out[y:y + m.shape[0], x:x + m.shape[1]] = m
    return out.astype(np.float32) / 255


def templates():
    global _templates, _template_holes
    if _templates is None:
        from PIL import Image, ImageDraw, ImageFont
        _templates = {ch: [] for ch in "0123456789Max"}
        _template_holes = {ch: [] for ch in _templates}
        for path in TEMPLATE_FONTS:
            font = None if os.path.isdir(path) else _truetype(path, 120)
            for ch in _templates:
                if font is None:
                    g = _glyph_picture(path, ch) > 127
                else:
                    im = Image.new("L", (240, 240), 0)
                    ImageDraw.Draw(im).text((40, 20), ch, font=font, fill=255)
                    g = np.array(im) > 127
                _templates[ch].append(_norm_glyph(g))
                _template_holes[ch].append(glyph_holes(g))
    return _templates


def glyph_holes(m):
    m = np.pad(m.astype(np.uint8), 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    outside = lab[0, 0]
    return sum(1 for i in range(1, n) if i != outside and st[i, cv2.CC_STAT_AREA] >= 0.012 * m.sum())


def shape_digit(g, min_margin, by_loops=False):
    T = templates()
    ng = _norm_glyph(g)
    sc = {ch: max((_corr(ng, t), f) for f, t in enumerate(T[ch])) for ch in "0123456789"}
    order = sorted(sc, key=lambda c: sc[c][0], reverse=True)
    b = order[0]
    s1 = sc[b][0]
    loops = glyph_holes(g)
    close = s1 - sc[order[1]][0] < 0.03
    if close and by_loops and _template_holes[order[1]][sc[order[1]][1]] != loops:
        close = False
    weak = s1 < 0.70
    if weak and by_loops and s1 >= 0.55 and s1 - sc[order[1]][0] >= 0.25:
        weak = False
    if weak or close:
        return None, f"digit unclear (best '{b}' {s1:.2f}, next '{order[1]}' {sc[order[1]][0]:.2f})"
    if loops != _template_holes[b][sc[b][1]] and not (by_loops and b == "4" and loops == 0):
        return None, f"looks like '{b}' but has {loops} closed loop(s)"
    same = [c for c in order[1:] if _template_holes[c][sc[c][1]] == loops]
    if same and s1 - sc[same[0]][0] < min_margin:
        return None, f"digit unclear (best '{b}' {s1:.2f}, next '{same[0]}' {sc[same[0]][0]:.2f})"
    return b, None


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def white_glyphs(c, k, box=False, cut=0.3, merge=True):
    c = cv2.resize(c, None, fx=3.0 / k, fy=3.0 / k, interpolation=cv2.INTER_CUBIC)
    mn = c.min(axis=2)
    thr = 215
    if box:
        bg, peak = np.median(mn), np.percentile(mn, 99.5)
        thr = min(215, bg + cut * (peak - bg))
    m = (mn > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = m.shape
    if n < 2:
        return [], False
    if box:
        marea = st[1:, cv2.CC_STAT_AREA].max()
        parts = sorted((i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.04 * marea), key=lambda i: st[i, 0])
        groups = []
        for i in parts:
            x0, x1, y0, y1 = st[i, 0], st[i, 0] + st[i, 2], st[i, 1], st[i, 1] + st[i, 3]
            g = groups[-1] if groups else None
            if g is not None and min(x1, g[1]) - max(x0, g[0]) > 0.5 * min(x1 - x0, g[1] - g[0]):
                g[0], g[1], g[2], g[3] = min(g[0], x0), max(g[1], x1), min(g[2], y0), max(g[3], y1)
                g[4] |= (lab == i)
            else:
                groups.append([x0, x1, y0, y1, lab == i])
        gh = max(g[3] - g[2] for g in groups)
        top = min(g[2] for g in groups)
        level = all(g[3] - g[2] >= 0.8 * gh and abs(g[2] - top) <= 0.15 * gh for g in groups)
        return [g[4] for g in groups], not level
    inner = [i for i in range(1, n) if st[i, 0] > 0 and st[i, 1] > 0
             and st[i, 0] + st[i, 2] < w and st[i, 1] + st[i, 3] < h]
    if not inner:
        return [], False
    main = max(inner, key=lambda i: st[i, cv2.CC_STAT_AREA])
    mh, marea = st[main, cv2.CC_STAT_HEIGHT], st[main, cv2.CC_STAT_AREA]
    base = st[main, cv2.CC_STAT_TOP] + mh
    seeds = [i for i in inner if st[i, 3] >= 0.5 * mh and abs(st[i, 1] + st[i, 3] - base) <= 0.15 * mh]
    masks = {i: (lab == i) for i in seeds}
    for i in inner if merge else []:
        if i in masks or st[i, cv2.CC_STAT_AREA] < 0.04 * marea:
            continue
        cx, cy = st[i, 0] + st[i, 2] / 2, st[i, 1] + st[i, 3] / 2
        home = [j for j in seeds if st[j, 0] <= cx <= st[j, 0] + st[j, 2]]
        if home and base - mh <= cy <= base:
            masks[home[0]] |= (lab == i)
    return [masks[i] for i in sorted(seeds, key=lambda i: st[i, 0])], False


def find_count_box(img, sx, sy, k):
    H, W = img.shape[:2]
    x0, y0 = int(round(sx + (COUNT_BOX[0] - 24) * k)), int(round(sy + (COUNT_BOX[1] - 22) * k))
    x1, y1 = int(round(sx + (COUNT_BOX[2] + 14) * k)), int(round(sy + (COUNT_BOX[3] + 22) * k))
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None, "outside the picture"
    win = img[y0:y1, x0:x1].min(axis=2).astype(np.int32)
    cx = int(round((COUNT_BOX[0] + COUNT_BOX[2]) / 2 * k + sx)) - x0
    cy = int(round((COUNT_BOX[1] + COUNT_BOX[3]) / 2 * k + sy)) - y0
    r = lambda v: max(1, int(round(v * k)))
    core = win[cy - r(11):cy + r(11), cx - r(16):cx + r(16)]
    hist = np.bincount(core.ravel() // 8, minlength=32)[12:30]
    bg = (12 + int(hist.argmax())) * 8 + 4
    dark = win <= bg - 18
    rows = dark[:, cx - r(13):cx + r(13)].mean(axis=1) >= 0.85
    want = COUNT_BOX[3] - COUNT_BOX[1]
    tops = [y for y in range(0, cy) if rows[y] and not rows[y + 1]]
    bots = [y for y in range(cy + 1, len(rows)) if rows[y] and not rows[y - 1]]
    pairs = [(abs((b - t - 1) / k - want), t, b) for t in tops for b in bots if abs((b - t - 1) / k - want) <= 4]
    if not pairs:
        return None, "can't find the count box's border"
    _, top, bot = min(pairs)
    cols = dark[top + 1:bot].mean(axis=0) >= 0.85
    left, right = cx, cx
    while left > 0 and not cols[left]:
        left -= 1
    while right < len(cols) - 1 and not cols[right]:
        right += 1
    if not (cols[left] and cols[right]) or abs((right - left - 1) / k - (COUNT_BOX[2] - COUNT_BOX[0])) > 4:
        return None, "can't find the count box's border"
    return (x0 + left, y0 + top, x0 + right, y0 + bot), None


COUNT_FONT = os.path.join(FONTS, "texgyreheros-bold.otf")
COUNT_SIZE = 18.0
COUNT_MAXW = 36.3
COUNT_TRACK = 1.13
DIGIT_SS = 8
DIGIT_K = 0.85
DIGIT_CLEAR = 1.75
DIGITS_CLEAR = 2.0
DIGIT_RMS = 0.10
COUNT_CHECK_K = 0.97
DIGIT_RMS_SMALL = 0.25
DIGIT_TRACE = None
_dfonts, _disks, _boxm = {}, {}, {}


def _dfont(size):
    key = max(6, int(round(size * DIGIT_SS)))
    if key not in _dfonts:
        from PIL import ImageFont
        _dfonts[key] = _truetype(COUNT_FONT, key)
    return _dfonts[key]


def _disk(r):
    if r not in _disks:
        _disks[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return _disks[r]


def _count_masks(text, p, shape):
    from PIL import Image, ImageDraw
    size, cx, by, bold, outl, track = p[:6]
    H, W = shape
    im = Image.new("L", (W * DIGIT_SS, H * DIGIT_SS), 0)
    d = ImageDraw.Draw(im)
    f = _dfont(size)
    step = f.getlength("0") / DIGIT_SS * track
    n = len(text)
    for i, ch in enumerate(text):
        d.text(((cx + (i - (n - 1) / 2) * step) * DIGIT_SS, by * DIGIT_SS), ch, font=f, fill=255, anchor="ms")
    g = np.array(im)
    kb, ko = int(round(bold * DIGIT_SS)), int(round((bold + outl) * DIGIT_SS))
    inner = cv2.dilate(g, _disk(kb)) if kb > 0 else g
    outer = cv2.dilate(g, _disk(ko)) if ko > 0 else g
    return (cv2.resize(outer, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
            cv2.resize(inner, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)


def _box_masks(shape, rect, bt):
    key = (shape, tuple(int(round(v * DIGIT_SS)) for v in rect), int(round(bt * DIGIT_SS)))
    if key not in _boxm:
        H, W = shape
        m = np.zeros((H * DIGIT_SS, W * DIGIT_SS), np.uint8)
        x0, y0, x1, y1 = key[1]
        a, b = max(1, key[2]) // 2, (max(1, key[2]) + 1) // 2
        m[max(0, y0 - a):y0 + b, max(0, x0 - a):x1 + b] = 255
        m[max(0, y1 - a):y1 + b, max(0, x0 - a):x1 + b] = 255
        m[max(0, y0 - a):y1 + b, max(0, x0 - a):x0 + b] = 255
        m[max(0, y0 - a):y1 + b, max(0, x1 - a):x1 + b] = 255
        ins = np.zeros_like(m)
        ins[max(0, y0):y1, max(0, x0):x1] = 255
        _boxm[key] = (cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                      cv2.resize(ins, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
    return _boxm[key]


def _count_resid(gray, rect, text, p):
    outer, inner = _count_masks(text, p, gray.shape)
    B, I = _box_masks(gray.shape, [rect[0] + p[6], rect[1] + p[7], rect[2] + p[6], rect[3] + p[7]], p[8])
    H, W = gray.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bgv = 1 - outer
    ins = bgv * (1 - B) * I
    A = np.stack([ins, bgv * B, outer - inner, inner, ins * (xx - W / 2) / W, ins * (yy - H / 2) / H,
                  bgv * (1 - B) * (1 - I)], -1).reshape(-1, 7)
    coef, *_ = np.linalg.lstsq(A, gray.reshape(-1), rcond=None)
    return (gray.reshape(-1) - A @ coef).reshape(H, W), coef


def _count_fit(gray, rect, text, p, lim, steps, which=range(9)):
    def cost(q):
        r, coef = _count_resid(gray, rect, text, q)
        sse = float((r * r).sum())
        return sse if coef[3] - coef[2] >= 60 else sse * 10 + 1e9
    p = list(p)
    best = cost(p)
    for st in steps:
        moved = True
        while moved:
            moved = False
            for j in which:
                for dlt in (-st[j], st[j]):
                    q = list(p)
                    q[j] += dlt
                    if not lim[j][0] <= q[j] <= lim[j][1]:
                        continue
                    c = cost(q)
                    if c < best - 1e-6:
                        best, p, moved = c, q, True
    return best, p


def count_fine(img0, cb, k):
    H0, W0 = img0.shape[:2]
    x0, y0 = int(np.floor(cb[0] - 1.5)), int(np.floor(cb[1] - 1.5))
    x1, y1 = int(np.ceil(cb[2] + 1.5)), int(np.ceil(cb[3] + 1.5))
    if x0 < 0 or y0 < 0 or x1 > W0 or y1 > H0:
        return None, "outside the picture", None, False
    gray = cv2.cvtColor(img0[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    rect = [cb[0] - x0, cb[1] - y0, cb[2] - x0, cb[3] - y0]
    if k > DIGIT_K:
        f = DIGIT_K / k
        gray = cv2.resize(gray, (max(1, int(round(gray.shape[1] * f))), max(1, int(round(gray.shape[0] * f)))),
                          interpolation=cv2.INTER_AREA)
        fx, fy = gray.shape[1] / (x1 - x0), gray.shape[0] / (y1 - y0)
        rect = [rect[0] * fx, rect[1] * fy, rect[2] * fx, rect[3] * fy]
        k = DIGIT_K
    ix0, iy0 = int(np.ceil(rect[0] + 0.5 + 0.6 * k)), int(np.ceil(rect[1] + 0.5 + 0.6 * k))
    ix1, iy1 = int(np.floor(rect[2] - 0.5 - 0.6 * k)), int(np.floor(rect[3] - 0.5 - 0.6 * k))
    inside = gray[iy0:iy1, ix0:ix1]
    if inside.size < 20:
        return None, "count box too small", None, False
    energy = np.abs(inside - float(np.median(inside)))
    if energy.max() < 40:
        return None, "no digits in the count box", None, False
    colsum = energy.sum(axis=0)
    on = np.nonzero(colsum > 0.2 * colsum.max())[0]
    gap = max(2, int(round(4.5 * k)))
    a = b = int(colsum.argmax())
    for c in on[on < a][::-1]:
        if a - c > gap:
            break
        a = c
    for c in on[on > b]:
        if c - b > gap:
            break
        b = c
    span = b - a + 1
    ecx = ix0 + 0.5 + float((colsum * np.arange(len(colsum))).sum() / colsum.sum())
    rcx, rcy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    adv = _dfont(100).getlength("0") / DIGIT_SS / 100
    coarse = (0.5 * k, 0.5 * k, 0.5 * k, 0.15 * k, 0.15 * k, 0.02, 0.25 * k, 0.25 * k, 0.15 * k)
    fine = tuple(v / 4 for v in coarse)
    cand = {}
    for n in range(1, 6):
        size = COUNT_SIZE * k * min(1.0, COUNT_MAXW / (n * adv * COUNT_SIZE * COUNT_TRACK))
        step = adv * size * COUNT_TRACK
        if not (n - 1) * step + 0.25 * size + 1.4 * k - 2.5 <= span <= (n - 1) * step + 0.62 * size + 2.6 * k + 2.5:
            continue
        lim = [(size * 0.93, size * 1.07), (rcx - 4.0 * k, rcx + 1.5 * k), (rcy + 5.0 * k, rcy + 9.0 * k),
               (0.0, 0.5 * k), (0.5 * k, 1.7 * k), (1.0, 1.26) if n > 1 else (COUNT_TRACK, COUNT_TRACK),
               (-1.0, 1.0), (-1.0, 1.0), (0.3 * k, 1.6 * k)]

        def cell_err(t, q, i):
            r, _ = _count_resid(gray, rect, t, q)
            st = adv * q[0] * q[5]
            c = q[1] + (i - (n - 1) / 2) * st
            a, b = max(0, int(c - 0.6 * st)), min(gray.shape[1], int(np.ceil(c + 0.6 * st)))
            return float((r[:, a:b] ** 2).sum()), b - a

        def decode(text, q):
            for _ in range(2):
                for i in range(n):
                    errs = {d: cell_err(text[:i] + d + text[i + 1:], q, i)[0]
                            for d in ("123456789" if i == 0 and n > 1 else "0123456789")}
                    text = text[:i] + min(errs, key=errs.get) + text[i + 1:]
            return text
        best = None
        for cx in (rcx - 1.75 * k, min(max(ecx, lim[1][0]), lim[1][1])):
            for by in (rcy + 6.6 * k, rcy + 7.6 * k):
                q = [size, cx, by, 0.0, 1.0 * k, 1.14 if n > 1 else COUNT_TRACK, 0.0, 0.0, 0.75 * k]
                text = decode("1" + "0" * (n - 1), q)
                for _ in range(2):
                    sse, q = _count_fit(gray, rect, text, q, lim, (coarse, fine))
                    text = decode(text, q)
                sse, q = _count_fit(gray, rect, text, q, lim, (fine,))
                if best is None or sse < best[0]:
                    best = (sse, text, q)
        cand[n] = best + (lim, cell_err)
    if not cand:
        return None, "the digits' width fits no number of digits", None, False
    n = min(cand, key=lambda m: cand[m][0])
    sse, text, p, lim, cell_err = cand[n]
    _, coef = _count_resid(gray, rect, text, p)
    contrast = coef[3] - coef[2]
    rms = float(np.sqrt(sse / gray.size))
    allowed = DIGIT_RMS + DIGIT_RMS_SMALL * max(0.0, 0.8 - k)
    fit_ok = contrast >= 100 and coef[3] > coef[0] - 25 and coef[2] < coef[0] - 40 and rms <= allowed * contrast
    if not fit_ok:
        return None, (f"the drawn number doesn't match the box closely enough (best '{text}', "
                      f"{rms / max(contrast, 1):.3f}, colours {np.round(coef[:4]).tolist()})"), text, False
    for m, other in cand.items():
        if DIGIT_TRACE is not None and m != n:
            DIGIT_TRACE.append((text, "n", other[1], round(other[0] / sse, 2)))
        if m != n and other[0] < DIGITS_CLEAR * sse:
            return None, f"can't tell how many digits ('{text}' or '{other[1]}')", text, True
    floor = (0.025 * contrast) ** 2
    for i in range(n):
        e0, w = cell_err(text, p, i)
        e0 += floor * w * gray.shape[0]
        for d in ("123456789" if i == 0 and n > 1 else "0123456789"):
            if d == text[i]:
                continue
            alt = text[:i] + d + text[i + 1:]
            _, q = _count_fit(gray, rect, alt, p, lim, (fine,), which=(0, 1, 2))
            e = cell_err(alt, q, i)[0] + floor * w * gray.shape[0]
            if DIGIT_TRACE is not None:
                DIGIT_TRACE.append((text, i, d, round(e / e0, 2)))
            if e < DIGIT_CLEAR * e0:
                return None, f"digit {i + 1} could be '{text[i]}' or '{d}'", text, True
    return text, None, text, True


RANK_LOOKS = {
    "new": (LAKES, {"d": (26.5, -69.5, 27.3), "Max": (27.0, -69.6, 28.0)}),
    "old": (os.path.join(FONTS, "texgyreheros-bold.otf"), {"d": (24.0, -80.6, 30.6), "Max": (24.0, -79.6, 30.2)}),
}
RANK_FIT = 0.30
_rfonts = {}


def _rank_masks(text, path, p, shape):
    from PIL import Image, ImageDraw, ImageFont
    size, cx, cy, bold, outl = p
    H, W = shape
    if os.path.isdir(path):
        pic = _glyph_picture(path, text)
        f = size * DIGIT_SS / GLYPH_PX
        M = np.float32([[f, 0, cx * DIGIT_SS - f * pic.shape[1] / 2], [0, f, cy * DIGIT_SS - f * pic.shape[0] / 2]])
        g = cv2.warpAffine(pic, M, (W * DIGIT_SS, H * DIGIT_SS), flags=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    else:
        key = (path, max(6, int(round(size * DIGIT_SS))))
        if key not in _rfonts:
            _rfonts[key] = _truetype(path, key[1])
        im = Image.new("L", (W * DIGIT_SS, H * DIGIT_SS), 0)
        ImageDraw.Draw(im).text((cx * DIGIT_SS, cy * DIGIT_SS), text, font=_rfonts[key], fill=255, anchor="mm")
        g = np.array(im)
    kb, ko = int(round(bold * DIGIT_SS)), int(round((bold + outl) * DIGIT_SS))
    inner = cv2.dilate(g, _disk(kb)) if kb > 0 else g
    outer = cv2.dilate(g, _disk(ko)) if ko > 0 else g
    return (cv2.resize(outer, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
            cv2.resize(inner, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)


def _rank_resid(gray, masks):
    outer, inner = masks
    H, W = gray.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx, yy = (xx - W / 2) / W, (yy - H / 2) / H
    b = 1 - outer
    A = np.stack([b, b * xx, b * yy, b * xx * xx, b * yy * yy, b * xx * yy, outer - inner, inner], -1).reshape(-1, 8)
    coef, *_ = np.linalg.lstsq(A, gray.reshape(-1), rcond=None)
    return (gray.reshape(-1) - A @ coef).reshape(H, W), coef


def rank_fine(img0, sx, sy, k, allowed=None):
    cands = {}
    for look, (path, prior) in RANK_LOOKS.items():
        cx, cy = sx + prior["d"][1] * k, sy + prior["d"][2] * k
        x0, x1 = int(cx - 28 * k), int(np.ceil(cx + 28 * k))
        y0, y1 = int(cy - 15 * k), int(np.ceil(cy + 15 * k))
        if x0 < 0 or y0 < 0 or x1 > img0.shape[1] or y1 > img0.shape[0]:
            continue
        gray = img0[y0:y1, x0:x1].min(axis=2).astype(np.float32)
        kk, f = k, 1.0
        if k > DIGIT_K:
            f = DIGIT_K / k
            gray = cv2.resize(gray, (int(round(gray.shape[1] * f)), int(round(gray.shape[0] * f))),
                              interpolation=cv2.INTER_AREA)
            kk = DIGIT_K
        st = (0.5 * kk, 0.5 * kk, 0.5 * kk, 0.2 * kk, 0.2 * kk)
        for t in list("123456789") + ["Max"]:
            if allowed is not None and t not in allowed:
                continue
            size, pcx, pcy = prior["Max" if t == "Max" else "d"]
            p = [size * kk, (sx + pcx * k - x0) * f, (sy + pcy * k - y0) * f, 0.0, 1.5 * kk]
            lim = [(p[0] * 0.9, p[0] * 1.1), (p[1] - 3 * kk, p[1] + 3 * kk), (p[2] - 3 * kk, p[2] + 3 * kk),
                   (0.0, 0.8 * kk), (0.6 * kk, 2.4 * kk)]

            def cost(q):
                r, c = _rank_resid(gray, _rank_masks(t, path, q, gray.shape))
                sse = float((r * r).sum())
                return sse if c[7] - c[6] >= 60 else sse * 10 + 1e9
            best = cost(p)
            for step in (st, tuple(v / 4 for v in st)):
                moved = True
                while moved:
                    moved = False
                    for j in range(5):
                        for dlt in (-step[j], step[j]):
                            q = list(p)
                            q[j] += dlt
                            if lim[j][0] <= q[j] <= lim[j][1]:
                                c = cost(q)
                                if c < best - 1e-6:
                                    best, p, moved = c, q, True
            m = _rank_masks(t, path, p, gray.shape)
            r, coef = _rank_resid(gray, m)
            cands[(look, t)] = (best, r, m, coef[7] - coef[6], gray.size, (x0, y0, f))
    if not cands:
        return None, "outside the picture", None, False
    best = min(cands, key=lambda c: cands[c][0])
    sse, rB, mB, contrast, npix, _ = cands[best]
    rms = float(np.sqrt(sse / npix))
    if contrast < 100 or rms > RANK_FIT * contrast:
        return None, f"the drawn badge doesn't match closely enough (best '{best[1]}')", best[1], False
    for key, (_, rA, mA, _, _, _) in cands.items():
        if key[0] != best[0] or key[1] == best[1]:
            continue
        diff = (np.abs(mA[0] - mB[0]) + np.abs(mA[1] - mB[1])) > 0.08
        diff = cv2.dilate(diff.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        fl = diff.sum() * (0.03 * contrast) ** 2
        ratio = ((rA[diff] ** 2).sum() + fl) / ((rB[diff] ** 2).sum() + fl)
        if ratio < DIGIT_CLEAR:
            return None, f"the badge could be '{best[1]}' or '{key[1]}'", best[1], True
    other = [c for c in cands if c[0] != best[0]]
    if other:
        o = min(other, key=lambda c: cands[c][0])
        if o[1] != best[1] and cands[o][0] < 1.5 * sse:
            return None, f"the badge could be '{best[1]}' or, drawn the other way, '{o[1]}'", best[1], True
    return best[1], None, best[1], True


BAR_IN = (-30, 24, 215, 42)
BAR_READ = (-30, 22, 215, 44)
BAR_ICON = (250, 5, 318, 68)
BAR_TEXT = 0.08
BAR_WHITE = 0.03
ICON_GREEN = 0.08
TIMER_RE = re.compile(r"(\d{1,3}d)?(\d{1,2}h)?(\d{1,2}m)?(\d{1,2}s)?")


def skill_bar(img0, sx, sy, k):
    H, W = img0.shape[:2]

    def box(b):
        return [int(round(v)) for v in (sx + b[0] * k, sy + b[1] * k, sx + b[2] * k, sy + b[3] * k)]
    x0, y0, x1, y1 = box(BAR_IN)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or y1 - y0 < 6 or x1 - x0 < 40:
        return None
    w = img0[y0:y1, x0:x1].astype(np.int32)
    g, r = w[..., 1], w[..., 2]
    v = w.max(axis=2)
    cyan = (g > 130) & (g - r > 50)
    black = v < 45
    white = w.min(axis=2) > 215
    colc, colb = cyan.mean(axis=0) > 0.85, black.mean(axis=0) > 0.95
    n = len(colc)
    first_black = int(np.argmax(colb)) if colb.any() else n
    plain = (colc | colb).mean() >= 0.95 and colc[first_black:].mean() <= 0.02 if first_black < n else colc.mean() >= 0.95
    rows_vary = float(np.mean(np.std(v, axis=1)) / 255.0)
    if plain:
        state = "plain"
    elif white.mean() > BAR_WHITE and cyan.mean() > 0.3:
        state = "white text"
    elif (cyan.mean() >= 0.45 and colb.mean() < 0.05 and rows_vary > BAR_TEXT and white.mean() <= BAR_WHITE):
        state = "dark text"
    else:
        state = "unclear"
    icon = None
    ix0, iy0, ix1, iy1 = box(BAR_ICON)
    if ix0 >= 0 and iy0 >= 0 and ix1 <= W and iy1 <= H and ix1 - ix0 > 8 and iy1 - iy0 > 8:
        hsv = cv2.cvtColor(img0[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2HSV).astype(np.int32)
        green = ((hsv[..., 0] >= 35) & (hsv[..., 0] <= 72) & (hsv[..., 1] > 60) & (hsv[..., 2] > 120)).mean()
        icon = bool(green > ICON_GREEN)
    cx0, cy0, cx1, cy1 = box(BAR_READ)
    crop = cv2.resize(img0[max(0, cy0):cy1, cx0:cx1], None, fx=3.0 / k, fy=3.0 / k, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(200, 245, 40))
    return {"state": state, "icon": icon, "crop": crop}


def promotion(bar, text):
    if bar is None:
        return None, "the skill bar is not in the picture"
    t = re.sub(r"\s+", "", text or "").lower()
    signs = [name for name, on in (("dark text on a full bar", bar["state"] == "dark text"),
                                   ("a timer in the bar", bool(t) and TIMER_RE.fullmatch(t) is not None),
                                   ("the pod icon", bar["icon"] is True)) if on]
    if len(signs) >= 2:
        return True, ", ".join(signs)
    if not signs and bar["state"] in ("plain", "white text"):
        return False, bar["state"]
    if signs:
        return None, f"only one sign of a promotion: {signs[0]}"
    return None, "the skill bar is unclear"


def template_read(glyphs, min_score, min_margin):
    if not glyphs:
        return None, "nothing found"
    T = templates()
    gs = [_norm_glyph(g) for g in glyphs]
    best = None
    for f in range(len(TEMPLATE_FONTS)):
        rows = [sorted(((_corr(g, T[ch][f]), ch) for ch in T), reverse=True) for g in gs]
        fit = sum(r[0][0] for r in rows) / len(rows)
        if best is None or fit > best[0]:
            best = (fit, rows)
    rows = best[1]
    if (len(rows) == 3 and rows[0][0][1] == "M" and rows[2][0][1] == "x" and "a" in (rows[1][0][1], rows[1][1][1])
            and all(r[0][0] >= min_score and r[0][0] - r[1][0] >= min_margin for r in (rows[0], rows[2]))):
        return "Max", None
    text = ""
    for i, r in enumerate(rows):
        (s1, c1), (s2, c2) = r[0], r[1]
        clear = (s1 >= min_score and s1 - s2 >= min_margin) or (s1 >= 0.40 and s1 - s2 >= 0.25)
        if not clear:
            return None, f"character {i + 1} unclear (best '{c1}' {s1:.2f}, next '{c2}' {s2:.2f})"
        text += c1
    if re.search(r"[Max]", text) and text != "Max":
        return None, f"read as '{text}'"
    return text, None


def ocr_strip(glyphs):
    m = np.zeros(glyphs[0].shape, np.uint8)
    for g in glyphs:
        m |= g.astype(np.uint8)
    ys, xs = np.nonzero(m)
    g = np.where(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0, 0, 255).astype(np.uint8)
    f = 40.0 / g.shape[0]
    g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    gap = np.full((g.shape[0], 30), 255, np.uint8)
    return cv2.copyMakeBorder(np.hstack([g, gap, g, gap, g]), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


def ocr_strip_text(lines):
    s = re.sub(r"\s+", "", " ".join(l["text"] for l in lines))
    if not s or len(s) % 3:
        return None
    n = len(s) // 3
    return s[:n] if s == s[:n] * 3 else None


NAME_FONT = os.path.join(FONTS, "CourierPrime-Bold.ttf")
NAME_CHARS = string.ascii_letters + string.digits + "_-.!*#@+=~'"
TAG_CLOSE = "])"
NAME_ADV = 0.6 * 0.90
INK_SOME = 0.012
NAME_UP = 3.0
NAME_BAND_MAX = 120
NAME_LEFT = (150, 650)
NAME_ABOVE = (380, 720)
NAME_TRIES = 16
MAX_SIDE = 4096
LOOKALIKES = ("0OoQD", "1lIi!", "5Ss", "8B", "2Zz", "6G", "9gq")
_name_cells = {}


def lookalike(a, b):
    return a.lower() == b.lower() or any(a in g and b in g for g in LOOKALIKES)


def _name_font(size):
    from PIL import ImageFont
    return _truetype(NAME_FONT, size)


def name_cells(size):
    if size not in _name_cells:
        from PIL import Image, ImageDraw
        f = _name_font(size)
        asc, desc = f.getmetrics()
        d = {}
        for ch in NAME_CHARS + TAG_CLOSE:
            im = Image.new("L", (int(np.ceil(f.getlength("M"))), asc + desc), 255)
            ImageDraw.Draw(im).text((0, 0), ch, font=f, fill=0)
            d[ch] = np.array(im)
        _name_cells[size] = (NAME_ADV * size, d)
    return _name_cells[size]


def name_line(size, text):
    from PIL import Image, ImageDraw
    f = _name_font(size)
    asc, desc = f.getmetrics()
    adv = NAME_ADV * size
    im = Image.new("L", (int(np.ceil((len(text) - 1) * adv + f.getlength("M"))), asc + desc), 255)
    d = ImageDraw.Draw(im)
    for i, ch in enumerate(text):
        d.text((int(round(i * adv)), 0), ch, font=f, fill=0)
    return np.array(im)


def _cells_at(g, x, y, size):
    adv, d = name_cells(size)
    h, w = d["M"].shape
    pad = 3

    def ink(i):
        x0 = int(round(x + i * adv))
        c = g[max(0, y):y + h, max(0, int(x0 + 0.15 * w)):max(0, int(x0 + 0.85 * w))]
        return float((c < 110).mean()) if c.size else 0.0

    def scores(i):
        x0 = int(round(x + i * adv))
        win = g[max(0, y - pad):y + h + pad, max(0, x0 - pad):x0 + w + pad]
        if win.shape[0] < h or win.shape[1] < w:
            return None
        return {c: float(cv2.matchTemplate(win, d[c], cv2.TM_CCOEFF_NORMED).max()) for c in NAME_CHARS}
    return ink, scores


def _clear_best(sc):
    b = max(sc, key=sc.get)
    rest = max(v for c, v in sc.items() if c != b and not lookalike(c, b))
    return b if sc[b] >= 0.75 and sc[b] - rest >= 0.03 else None


def _decode(ink, scores, vouched=None):
    got, tot, i = {}, [], 0

    def cell(i):
        sc = scores(i)
        if sc is None:
            return None
        b = _clear_best(sc)
        if b is None and vouched and 0 <= i < len(vouched) and vouched[i] in sc \
                and sc[vouched[i]] >= 0.55 and sc[vouched[i]] >= max(sc.values()) - 0.04:
            b = vouched[i]
        if b is not None:
            tot.append(sc[b])
        return b
    while ink(i) > INK_SOME and i < 40:
        got[i] = cell(i)
        if got[i] is None:
            return None
        i += 1
    i = -1
    while ink(i) > INK_SOME and i > -40:
        b = cell(i)
        if b is None:
            break
        got[i] = b
        i -= 1
    if len(got) < 2:
        return None
    return "".join(got[j] for j in sorted(got)), float(np.mean(tot))


def font_read(g, bx0, by0, by1):
    bx0, by0, by1 = int(round(bx0)), int(round(by0)), int(round(by1))
    hgt = by1 - by0 + 1
    best = None
    for ratio in (0.65, 0.85, 0.47, 0.67):
        for tweak in np.arange(0.94, 1.19, 0.03):
            size = float(round(hgt / ratio * tweak))
            if size < 12:
                continue
            adv, d = name_cells(size)
            h, w = d["M"].shape
            wy0, wx0 = max(0, int(by0 - 0.5 * size)), max(0, int(bx0 - 0.4 * adv))
            win = g[wy0:int(by1 + 0.4 * size), wx0:int(bx0 + 0.4 * adv) + w]
            if win.shape[0] < h or win.shape[1] < w:
                continue
            first = None
            for c in NAME_CHARS:
                _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(win, d[c], cv2.TM_CCOEFF_NORMED))
                if first is None or mx > first[0]:
                    first = (mx, loc)
            if first[0] < 0.75:
                continue
            x, y = wx0 + first[1][0], wy0 + first[1][1]
            ink, scores = _cells_at(g, x, y, size)
            got = _decode(ink, scores)
            if not got:
                continue
            T = name_line(size, got[0])
            win = g[max(0, y - 4):y + T.shape[0] + 4, max(0, x - 4):x + T.shape[1] + 4]
            if win.shape[0] < T.shape[0] or win.shape[1] < T.shape[1]:
                continue
            fit = float(cv2.matchTemplate(win, T, cv2.TM_CCOEFF_NORMED).max())
            if best is None or fit > best[1]:
                best = (got[0], fit)
    return best[0] if best and best[1] >= 0.70 else None


def verify_name(g, text, sizes, strict=False):
    bad = [c for c in text if c not in NAME_CHARS and c != " "]
    asked = text
    if bad:
        text = "".join(c if c in NAME_CHARS or c == " " else "o" for c in text)
    best = None

    def try_size(size):
        nonlocal best
        T = name_line(size, text)
        if T.shape[0] >= g.shape[0] or T.shape[1] >= g.shape[1]:
            return
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g, T, cv2.TM_CCOEFF_NORMED))
        if best is None or mx > best[0]:
            best = (mx, size, loc)
    for size in sizes[::3]:
        try_size(float(size))
    if best is not None:
        for size in (best[1] - 2, best[1] - 1, best[1] + 1, best[1] + 2):
            try_size(float(size))
    if best is None or best[0] < 0.45:
        return False, "its shape doesn't fit the game's name font" + (f" (fit {best[0]:.2f})" if best else ""), None, None
    _, size, (x, y) = best
    adv, d = name_cells(size)
    h, w = d["M"].shape
    pad = 3
    ink, scores = _cells_at(g, x, y, size)
    clear_best = _clear_best

    def decode(aligned=False):
        got = _decode(ink, scores, text if aligned else None)
        return got[0] if got and got[0] != asked else None

    if bad:
        return False, f"can't check the character(s) {''.join(sorted(set(bad)))!r}", decode(), None
    if best[0] < 0.70:
        return False, f"its shape doesn't fit the game's name font (fit {best[0]:.2f})", decode(), None
    fixes, alts = {}, {}
    for i, ch in enumerate(text):
        if ch == " " and ink(i) <= INK_SOME:
            continue
        sc = scores(i)
        if sc is None:
            return False, f"character {i + 1} is outside the picture", None, None
        if ch == " ":
            b, b2 = sorted(sc, key=sc.get, reverse=True)[:2]
            if b in "_-.'~" and sc[b] >= 0.75 and sc[b] - sc[b2] >= 0.08:
                fixes[i] = b
                continue
            return False, f"character {i + 1} was read as a space but isn't empty", None, None
        b = max(sc, key=sc.get)
        alts[i] = [c for c in sorted(sc, key=sc.get, reverse=True) if c != ch and not lookalike(c, ch)][:2]
        if strict and clear_best(sc) is None:
            return False, f"character {i + 1} ('{ch}') isn't a clear enough match for a name OCR didn't read", None, None
        if b != ch and lookalike(b, ch):
            continue
        if sc[ch] < 0.55:
            return False, f"character {i + 1} ('{ch}') doesn't look like the font's '{ch}' ({sc[ch]:.2f})", decode(True), None
        if b != ch and sc[b] - sc[ch] > 0.04:
            return False, f"character {i + 1}: OCR read '{ch}', the font fits '{b}' better ({sc[b]:.2f} vs {sc[ch]:.2f})", decode(True), None
    for i in (len(text), len(text) + 1, len(text) + 2):
        if ink(i) > INK_SOME:
            return False, "there is more gold text right after the name that wasn't read", decode(True), None
    if any(ink(i) > INK_SOME for i in (-1, -2, -3)):
        xa, xb = int(round(x - 2.1 * adv)), int(round(x - 1.25 * adv)) + w
        win = g[max(0, y - pad):y + h + pad, max(0, xa):max(0, xb)]
        tag = max((float(cv2.matchTemplate(win, d[c], cv2.TM_CCOEFF_NORMED).max()) for c in TAG_CLOSE),
                  default=0.0) if win.shape[0] >= h and win.shape[1] >= w else 0.0
        if tag < 0.75:
            return False, "there is more gold text right before the name that wasn't read", None, None
    if fixes:
        fixed = "".join(fixes.get(i, ch) for i, ch in enumerate(text))
        return False, f"the name font clearly shows {fixed!r} instead", fixed, None
    return True, None, None, (x, y, size, alts)


NAME_SS = 8
PAIR_CLEAR = 1.5
_fine_fonts = {}
NAME_TRACE = None


def name_coverage(strip):
    px = strip.reshape(-1, 3).astype(np.float32)
    far = np.linalg.norm(px - GOLD, axis=1) > 110
    if far.sum() < 10:
        return None
    bg = np.median(px[far], axis=0)
    v = GOLD - bg
    a = ((strip.astype(np.float32) - bg) @ v) / float(v @ v)
    off = np.linalg.norm(strip.astype(np.float32) - (bg + np.clip(a, 0, 1)[..., None] * v), axis=2)
    a[off > 60] = 0
    return np.clip(a, 0, 1)


def name_render(text, size, fx, fy, shape, bold):
    from PIL import Image, ImageDraw, ImageFont
    key = int(round(size * NAME_SS))
    f = _fine_fonts.get(key)
    if f is None:
        f = _fine_fonts[key] = _truetype(NAME_FONT, key)
    H, W = shape
    im = Image.new("L", (W * NAME_SS, H * NAME_SS), 0)
    d = ImageDraw.Draw(im)
    for i, ch in enumerate(text):
        if ch != " ":
            d.text((int(round((fx + i * NAME_ADV * size) * NAME_SS)), int(round(fy * NAME_SS))), ch, font=f,
                   fill=255, stroke_width=int(bold), stroke_fill=255)
    return cv2.resize(np.array(im), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def name_fine(strip, text, x, y, size, alts=None):
    n = len(text)
    cx0, cy0 = max(0, int(x - 1.3 * size)), max(0, int(y + 0.05 * size - 1.5))
    strip = strip[cy0:int(np.ceil(y + 1.0 * size + 1.5)), cx0:int(x + (NAME_ADV * n + 1.3) * size) + 1]
    x, y = x - cx0, y - cy0
    cov = name_coverage(strip) if strip.size else None
    if cov is None:
        return None, "can't separate the name from its background", []
    H, W = cov.shape

    def cols(fx, sz, i0, i1):
        return max(0, int(np.floor(fx + i0 * NAME_ADV * sz)) - 1), min(W, int(np.ceil(fx + i1 * NAME_ADV * sz + 0.06 * sz)) + 1)

    def fit(sz, fx, fy, bold):
        a, b = cols(fx, sz, 0, n)
        if b - a < 4 or sz < 5:
            return -1.0
        return _corr(cov[:, a:b], name_render(text, sz, fx, fy, (H, W), bold)[:, a:b])

    par = [float(size), float(x), float(y), 1]
    best = fit(*par)
    for step in ((0.5, 0.5, 0.5, 1), (0.125, 0.125, 0.125, 1)):
        moved = True
        while moved:
            moved = False
            for j in range(4):
                for dlt in (-step[j], step[j]):
                    q = list(par)
                    q[j] += dlt
                    if not 0 <= q[3] <= 8:
                        continue
                    sc = fit(*q)
                    if sc > best + 1e-4:
                        best, par, moved = sc, q, True
    if best < 0.80:
        return None, f"the name doesn't fit the game's font closely enough to check its letters ({best:.2f})", []
    sz, fx, fy, bold = par
    a0, b0 = cols(fx, sz, 0, n)
    base = name_render(text, sz, fx, fy, (H, W), bold)[:, a0:b0]
    gain = float((cov[:, a0:b0] * base).sum() / max((base * base).sum(), 1e-6))
    C = cov / min(1.5, max(0.5, gain))
    cache = {}

    def err(i, c):
        if (i, c) not in cache:
            a, b = cols(fx, sz, i, i + 1)
            lo, hi = max(0, i - 1), min(n, i + 2)
            snippet = text[lo:i] + c + text[i + 1:hi]
            xs = fx + lo * NAME_ADV * sz - a
            cache[(i, c)] = 0.3 + min(
                float(((C[:, a:b] - name_render(snippet, sz, xs + dx, fy, (H, b - a), bo)) ** 2).sum())
                for bo in range(max(0, int(bold) - 2), min(8, int(bold) + 3) + 1) for dx in (-0.25, 0.0, 0.25))
        return cache[(i, c)]

    out, unclear = list(text), []
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        rivals = [c for c in NAME_CHARS if c != ch and lookalike(c, ch)]
        if NAME_TRACE is not None:
            NAME_TRACE.append((text, i, ch, round(best, 3),
                               sorted((round(err(i, c) / err(i, ch), 2), c) for c in rivals + (alts or {}).get(i, []))[:3]))
        if not all(err(i, c) >= PAIR_CLEAR * err(i, ch) for c in rivals):
            for c in sorted((c for c in rivals if err(i, ch) >= PAIR_CLEAR * err(i, c)), key=lambda c: err(i, c)):
                if all(err(i, d) >= PAIR_CLEAR * err(i, c) for d in NAME_CHARS if d != c and lookalike(d, c)):
                    out[i] = c
                    break
            else:
                opts = [ch] + [c for c in rivals if err(i, c) < PAIR_CLEAR * err(i, ch)]
                unclear.append((i, sorted(opts, key=lambda c: err(i, c))))
        for c in (alts or {}).get(i, []):
            if c == out[i]:
                continue
            if err(i, out[i]) >= PAIR_CLEAR * err(i, c):
                return None, f"character {i + 1} was read as '{ch}', but '{c}' fits the picture clearly better", []
            if err(i, c) < PAIR_CLEAR * err(i, out[i]):
                if unclear and unclear[-1][0] == i:
                    if c not in unclear[-1][1]:
                        unclear[-1][1].append(c)
                else:
                    unclear.append((i, [out[i], c]))
    return "".join(out), None, unclear


def _spellings(text, unclear):
    out = [""]
    opts = dict(unclear)
    for i, ch in enumerate(text):
        out = [o + c for o in out for c in opts.get(i, [ch])][:64]
    return out


def field(value=None, status="unknown", why=None, **extra):
    d = {"value": value, "status": status}
    if why:
        d["why"] = why
    d.update(extra)
    return d


GOLD = np.array([18, 140, 179], np.float32)
IGN_SCALES = (1.25, 1.5, 2.0, 2.5)


def gold_text(a):
    d = np.linalg.norm(a.astype(np.float32) - GOLD, axis=2)
    g = np.clip(d * 255.0 / 90.0, 0, 255).astype(np.uint8)
    return cv2.copyMakeBorder(g, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def match_art(img, cx, cy, k):
    icons = load_icons()
    half = ART_HALF * k
    x0, y0, x1, y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return None
    roi = cv2.resize(img[y0:y1, x0:x1], None, fx=ART_WORK / k, fy=ART_WORK / k, interpolation=cv2.INTER_AREA)
    q = (roi // 8).reshape(-1, 3).astype(np.int32)
    keys, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_counts=True)
    mode = keys[counts.argmax()]
    sel = (q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]) == mode
    bg = roi.reshape(-1, 3)[sel].mean(axis=0).astype(np.float32)
    c = roi.shape[1] / 2, roi.shape[0] / 2
    pad = 8
    scores = []
    for ic, variants in icons.items():
        best = -2.0
        for col, alpha in variants:
            h, w = col.shape[:2]
            sub = roi[int(c[1] - h / 2 - pad):int(c[1] + h / 2 + pad), int(c[0] - w / 2 - pad):int(c[0] + w / 2 + pad)]
            if sub.shape[0] <= h or sub.shape[1] <= w:
                continue
            t = (col * alpha + bg * (1 - alpha)).astype(np.uint8)
            r = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(np.nan_to_num(r, nan=-2, posinf=-2, neginf=-2).max()))
        scores.append((best, ic))
    scores.sort(reverse=True)
    return scores[0][1], scores[0][0], scores[1][0]


def read(src, label=None):
    if isinstance(src, (bytes, bytearray, memoryview)):
        img = cv2.imdecode(np.frombuffer(bytes(src), np.uint8), cv2.IMREAD_COLOR)
        label = label or "image"
    elif isinstance(src, np.ndarray):
        img = src if src.ndim == 3 and src.shape[2] == 3 else (
            cv2.cvtColor(src, cv2.COLOR_GRAY2BGR) if src.ndim == 2 else
            cv2.cvtColor(src, cv2.COLOR_BGRA2BGR) if src.ndim == 3 and src.shape[2] == 4 else None)
        label = label or "image"
    else:
        path = os.fspath(src)
        img = cv2.imread(path)
        label = label or os.path.basename(path)
    if img is None or img.shape[0] < 40 or img.shape[1] < 40:
        why = "cannot open image" if img is None else "the picture is too small"
        return {"image": label, "error": why, "ign": field(why=why), "unit": field(why=why),
                "count": field(why=why), "rank": field(why=why)}
    if max(img.shape[:2]) > MAX_SIDE:
        f = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out = {"image": label}
    name = os.path.splitext(label)[0]

    dlg = find_dialog(img)
    if dlg is None:
        why = "no Unit Information dialog found ('Skill Points' not in the picture)"
        out.update(ign=field(why=why), unit=field(why=why), count=field(why=why), rank=field(why=why))
        return out
    sx, sy, k, dlg_score = dlg
    img0, s0 = img, 1.0
    if k < 0.97:
        img = cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_CUBIC)
        s0 = k
        sx, sy, k = sx / k, sy / k, 1.0
    H, W = img.shape[:2]

    def box(b):
        return (int(round(sx + b[0] * k)), int(round(sy + b[1] * k)),
                int(round(sx + b[2] * k)), int(round(sy + b[3] * k)))

    def cut(b):
        x0, y0, x1, y1 = box(b)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        return img[y0:y1, x0:x1] if x1 - x0 > 4 and y1 - y0 > 4 else None

    def inside(l, b, dx=0, dy=0):
        x0, y0, x1, y1 = line_box(l)
        bx0, by0, bx1, by1 = box(b)
        cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        return bx0 <= cx <= bx1 and by0 <= cy <= by1

    fx0, fy0, fx1, fy1 = box(BOX_FULLNAME)
    fx0, fy0, fx1, fy1 = max(0, fx0 - int(20 * k)), max(0, fy0), min(W, fx1 + int(20 * k)), min(H, fy1)
    full_crop = img[fy0:fy1, fx0:fx1]
    jobs, keys, modes = [full_crop if full_crop.size else np.full((40, 40, 3), 255, np.uint8)], ["full"], ["search"]
    title_top = int(sy + BOX_TITLE_TOP * k)
    ign_area = img[0:max(0, title_top - int(10 * k)), 0:int(sx)]
    if ign_area.size:
        f3 = 2.0 / k
        gt = gold_text(cv2.resize(ign_area, None, fx=f3, fy=f3, interpolation=cv2.INTER_CUBIC))
        ink = gt < 110
        filled = np.nonzero(ink.sum(axis=1) >= 2)[0]
        bands = []
        for r in filled:
            if bands and r - bands[-1][1] <= 3:
                bands[-1][1] = r
            else:
                bands.append([r, r])
        bands = sorted((b for b in bands if 10 <= b[1] - b[0] <= NAME_BAND_MAX),
                       key=lambda b: -int(ink[b[0]:b[1] + 1].sum()))[:2]
        for r0, r1 in bands:
            cols = np.nonzero(ink[r0:r1 + 1].any(axis=0))[0]
            c0, c1 = int(cols[0]), int(cols[-1])
            one = gt[max(0, r0 - 12):r1 + 13, max(0, c0 - 12):c1 + 13]
            for pad in (12, 24):
                jobs.append(cv2.copyMakeBorder(one, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255))
                keys.append(("ignline", (c0, r0, c1, r1)))
                modes.append("line")
            gap = np.full((one.shape[0], 50), 255, np.uint8)
            jobs.append(cv2.copyMakeBorder(np.hstack([one, gap, one, gap, one]), 30, 30, 30, 30,
                                           cv2.BORDER_CONSTANT, value=255))
            keys.append(("ign3", ((c0 - 20) / f3, (r0 - 20) / f3, (c1 - 20) / f3, (r1 - 20) / f3)))
            modes.append("line")
    tb = cut(BOX_CARD_TITLE)
    if tb is not None:
        jobs.append(cv2.resize(tb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
        keys.append("title2")
        modes.append("search")

    digit = {}
    glyphs = {}
    count_tries = {}
    count_soft = {}
    cb, why = find_count_box(img, sx, sy, k)
    count_box = cb
    if cb is None:
        digit["count"] = (None, why)
    else:
        c = img[cb[1]:cb[3] + 1, cb[0]:cb[2] + 1]
        for fr in COUNT_CUTS:
            gl, uneven = white_glyphs(c, k, box=True, cut=fr)
            if not gl:
                count_tries[fr] = (None, "no digits found")
            elif uneven:
                count_tries[fr] = (None, "the digits don't line up (broken or cut off)")
            else:
                reads = [shape_digit(g, 0.08) for g in gl]
                if any(d is None for d, _ in reads):
                    why = "; ".join(f"digit {i + 1}: {w}" for i, (d, w) in enumerate(reads) if d is None)
                    reads = [shape_digit(g, 0.08, by_loops=True) for g in gl]
                    if any(d is None for d, _ in reads):
                        count_tries[fr] = (None, why)
                        continue
                    count_soft[fr] = why
                count_tries[fr] = ("".join(d for d, _ in reads), None)
                glyphs[("count", fr)] = gl
                strip = ocr_strip(gl)
                save_debug(f"{name}_count{int(fr * 100)}", strip)
                jobs.append(strip)
                keys.append(("digits", ("count", fr)))
                modes.append("line")
    b = BOX_RANK
    c = cut(b)
    if c is None or c.shape[0] < 0.6 * (box(b)[3] - box(b)[1]) or c.shape[1] < 0.6 * (box(b)[2] - box(b)[0]):
        digit["rank"] = (None, "outside the picture")
    else:
        def badge(gl):
            if not gl:
                return None, "no digits found", None
            if len(gl) == 1:
                t, why = shape_digit(gl[0], 0.12)
                if t is None:
                    t2, _ = shape_digit(gl[0], 0.12, by_loops=True)
                    if t2:
                        return None, why, t2
                return t, why, None
            t, why = template_read(gl, 0.50, 0.10)
            return (None, why, "Max") if t == "Max" else (None, why or f"read as '{t}'", None)

        gl, _ = white_glyphs(c, k)
        t, why, need = badge(gl)
        if t is None and need is None:
            gl2, _ = white_glyphs(c, k, merge=False)
            t2, why2, need2 = badge(gl2)
            if t2 is not None or need2 is not None:
                gl, t, why, need = gl2, t2, why2, need2
        digit["rank"] = (t, why)
        rank_need = need
        if need is not None:
            glyphs["rank"] = gl
            strip = ocr_strip(gl)
            save_debug(f"{name}_rank", strip)
            jobs.append(strip)
            keys.append(("digits", "rank"))
            modes.append("line")
    bar = skill_bar(img0, sx * s0, sy * s0, k * s0)
    if bar is not None:
        save_debug(f"{name}_bar", bar["crop"])
        jobs.append(bar["crop"])
        keys.append("bar")
        modes.append("line")
    res = dict(zip(range(len(jobs)), ocr_arrays(jobs, modes)))
    promo, promo_why = promotion(bar, " ".join(l["text"] for i, key in enumerate(keys) if key == "bar"
                                               for l in res[i]))
    lines = res[0]
    for l in lines:
        for w in l["words"]:
            w["x"] += fx0
            w["y"] += fy0

    cands = {}
    for i, key in enumerate(keys):
        if isinstance(key, tuple) and key[0] == "ignline":
            full = " ".join(line_text(l) for l in res[i]).strip()
            if len(norm(full)) < 2:
                continue
            text = re.sub(r"^\S*[\[(]\S*\s+", "", full).strip()
            if not text:
                continue
            c0, r0, c1, r1 = key[1]
            f = 2.0 / k
            rb = ((c0 - 20) / f, (r0 - 20) / f, (c1 - 20) / f, (r1 - 20) / f)
            prev = cands.get(text)
            cands[text] = ((prev[0] if prev else []) + [rb], (prev[1] if prev else False) or text != full)
    for i, key in enumerate(keys):
        if isinstance(key, tuple) and key[0] == "ign3":
            o = ocr_strip_text(res[i])
            if o and len(o) >= 2 and o not in cands:
                cands[o] = ([key[1]], False)
    passed, fails = {}, []
    queue = [(text, rbs, tag, None) for text, (rbs, tag) in cands.items()]
    for text, (rbs, tag) in cands.items():
        if " " in text:
            queue.append((text.replace(" ", ""), rbs, tag, None))
            queue.append((text.rsplit(" ", 1)[1], rbs, True, None))
        m = re.match(r"^[\[(][^\])\s]{1,8}[\])](\S.*)$", text)
        if m:
            queue.append((m.group(1), rbs, True, None))
    tried = set()
    doubtful = {}
    font_rows = [key[1] for key in keys if isinstance(key, tuple) and key[0] == "ign3"]
    while queue or font_rows:
        if not queue:
            if passed or doubtful:
                break
            rb = font_rows.pop(0)
            queue.append((None, [rb], False, ""))
        if len(tried) >= NAME_TRIES:
            passed.clear()
            doubtful.clear()
            fails.append("too many possible readings")
            break
        text, rbs, tag, parent = queue.pop(0)
        if text is not None:
            if text in tried:
                continue
            tried.add(text)
        lh = float(np.median([b[3] - b[1] for b in rbs]))
        y0 = max(0, int(min(b[1] for b in rbs) - lh))
        y1 = min(ign_area.shape[0], int(max(b[3] for b in rbs) + lh))
        x0, x1 = 0, ign_area.shape[1]
        up = NAME_UP / k
        strip = ign_area[y0:y1, x0:x1]
        g = gold_text(cv2.resize(strip, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC))
        save_debug(f"{name}_name", g)
        if text is None:
            text = font_read(g, (rbs[0][0] - x0) * up + 20, (rbs[0][1] - y0) * up + 20, (rbs[0][3] - y0) * up + 20)
            if not text or text in tried:
                continue
            tried.add(text)
        sizes = np.arange(max(12.0, round(lh * up * 0.6)), round(lh * up * 2.3) + 1, 1.0)
        ok, why, fixed, geom = verify_name(g, text, sizes, strict=parent is not None)
        if not ok:
            fails.append(f"'{text}': {why}")
            if fixed and parent is None:
                queue.append((fixed, rbs, tag, text))
            continue
        nx, ny, ns = x0 + (geom[0] - 20) / up, y0 + (geom[1] - 20) / up, geom[2] / up
        room = (nx - 0.3 * ns, ign_area.shape[1] - (nx + (len(text) * NAME_ADV + 0.3) * ns),
                ny + 0.125 * ns - max(1.0, 0.08 * ns), ign_area.shape[0] - (ny + 0.975 * ns) - max(1.0, 0.05 * ns))
        if NAME_TRACE is not None:
            NAME_TRACE.append(("room", text, [round(float(v), 1) for v in room]))
            NAME_TRACE.append(("place", text, [round(float(v), 1) for v in ((sx - nx) / k, (sy - ny) / k, ns / k)]))
        if min(room) < 0:
            fails.append(f"'{text}': the name is at the edge of the picture and may be cut off")
            continue
        if not (NAME_LEFT[0] <= (sx - nx) / k <= NAME_LEFT[1] and NAME_ABOVE[0] <= (sy - ny) / k <= NAME_ABOVE[1]):
            fails.append(f"'{text}': it is not where this dialog's player name belongs "
                         f"(another screenshot in the same picture?)")
            continue
        ox, oy = int(x0 * s0), int(y0 * s0)
        strip0 = img0[oy:int(np.ceil(y1 * s0)), ox:int(np.ceil(x1 * s0))]
        final, why, unclear = name_fine(strip0, text, (x0 + (geom[0] - 20) / up) * s0 - ox,
                                        (y0 + (geom[1] - 20) / up) * s0 - oy, geom[2] / up * s0, geom[3])
        if final is None:
            fails.append(f"'{text}': {why}")
        elif unclear:
            doubtful[final] = unclear
        else:
            passed[final] = (["OCR read nothing usable; read from the name font"] if parent == "" else
                             [f"OCR read {parent!r}; the name font shows {final!r}"] if parent is not None else
                             [f"OCR read {text!r}; upper/lower case and look-alike letters set by the name font"]
                             if final != text else [])
    if len(passed) == 1 and not any(set(_spellings(t, u)) - set(passed) for t, u in doubtful.items()):
        text, nts = next(iter(passed.items()))
        out["ign"] = field(text, "ok", **({"note": "; ".join(nts)} if nts else {}))
    elif not cands and not fails:
        out["ign"] = field(why="no gold player name found top-left")
    elif len(passed) > 1:
        out["ign"] = field(why=f"several different names passed the font check: {sorted(passed)}")
    elif doubtful:
        text, unclear = next(iter(doubtful.items()))
        spell = sorted(set(sp for t, u in doubtful.items() for sp in _spellings(t, u)) | set(passed))
        out["ign"] = field(why="can't tell look-alike letters apart: " + ", ".join(
            f"character {i + 1} ({' or '.join(o)})" for i, o in unclear), candidates=spell[:16])
    else:
        out["ign"] = field(why="player name failed the font check: " + " | ".join(fails))

    units = load_units()
    clues, notes = [], []
    def whole(x0, y0, x1, y1, white):
        hgt = y1 - y0
        if x0 < 0.4 * hgt or x1 > W - 0.4 * hgt:
            return False
        xa, xb = max(0, int(x0 - 1.5 * hgt)), min(W, int(x1 + 1.5 * hgt))
        band = img[max(0, int(y0)):int(y1), xa:xb]
        if band.size == 0:
            return False
        if white:
            ink = (band.min(axis=2) > 200).any(axis=0)
        else:
            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.int32)
            ink = (gray < np.median(gray) - 70).any(axis=0)
        xs = np.nonzero(ink)[0] + xa
        return not len(xs) or (xs.min() >= x0 - 0.5 * hgt and xs.max() <= x1 + 0.5 * hgt)

    titles, cut_titles = [], []
    for l in lines:
        if inside(l, BOX_CARD_TITLE):
            (titles if whole(*line_box(l), True) else cut_titles).append(line_text(l))
    if "title2" in keys:
        tx0, ty0 = max(0, box(BOX_CARD_TITLE)[0]), max(0, box(BOX_CARD_TITLE)[1])
        for l in res[keys.index("title2")]:
            x0, y0, x1, y1 = line_box(l)
            ok = whole(tx0 + x0 / 2, ty0 + y0 / 2, tx0 + x1 / 2, ty0 + y1 / 2, True)
            (titles if ok else cut_titles).append(line_text(l))
    title_hits = {}
    for t in titles:
        hit = {u["name"] for u in units if loose(u["short"]) == loose(t)}
        if hit:
            title_hits[t] = hit
    clue_text = {}
    if title_hits:
        sets = list(title_hits.values())
        if any(s != sets[0] for s in sets):
            notes.append(f"title reads point to different units {list(title_hits)}")
        clues.append(("title", set.union(*sets)))
        clue_text["title"] = next(iter(title_hits))
    elif titles or cut_titles:
        notes.append(f"title read as {titles + cut_titles}, not a known unit" if titles else
                     f"title only partly read ({cut_titles})")
    rows = []
    for l in sorted((l for l in lines if inside(l, BOX_FULLNAME)), key=lambda l: line_box(l)[1]):
        b = line_box(l)
        if rows and b[1] < rows[-1][1] - 0.5 * (b[3] - b[1]):
            rows[-1][1] = max(rows[-1][1], b[3])
            rows[-1][2].append(l)
        else:
            rows.append([b[1], b[3], [l]])
    full, full_ok = [], []
    for y0, y1, ls in rows[:3]:
        ls.sort(key=lambda l: line_box(l)[0])
        full.append(" ".join(line_text(l) for l in ls))
        full_ok.append(whole(min(line_box(l)[0] for l in ls), y0, max(line_box(l)[2] for l in ls), y1, False))
    for n in range(len(full), 0, -1):
        hit = {u["name"] for u in units if loose(u["name"]) == loose(" ".join(full[:n]))}
        if hit:
            if all(full_ok[:n]):
                clues.append(("full name", hit))
                clue_text["full name"] = " ".join(full[:n])
            else:
                notes.append("full name only partly read")
            break
    m = match_art(img, sx + ART_CENTER[0] * k, sy + ART_CENTER[1] * k, k) if USE_PICTURES else None
    if m is not None:
        ic, s1, s2 = m
        if s1 >= ART_MIN_SCORE and s1 - s2 >= ART_MARGIN:
            clues.append(("picture", {u["name"] for u in units if u.get("icon") == ic}))
        else:
            notes.append(f"picture unclear ({s1:.2f} vs {s2:.2f})")
    unit_names = None
    if not clues:
        out["unit"] = field(why="; ".join(notes) or "no unit name or picture readable")
    else:
        common = set.intersection(*(c[1] for c in clues))
        used = [c[0] for c in clues]
        if not common:
            out["unit"] = field(why="clues disagree: " + "; ".join(f"{c[0]} says {sorted(c[1])}" for c in clues))
        elif len(common) > 1:
            out["unit"] = field(why=f"{' + '.join(used)} fit several units", candidates=sorted(common))
        elif notes and any("different units" in n for n in notes):
            out["unit"] = field(why="; ".join(notes))
        elif len(clues) == 1 and used[0] != "picture" and near_names(used[0], clue_text[used[0]]):
            near = near_names(used[0], clue_text[used[0]])
            out["unit"] = field(why=f"only the {used[0]} was read ('{clue_text[used[0]]}'), and another unit's is "
                                    f"nearly the same ({', '.join(near)}); a second clue is needed",
                                candidates=sorted(common | set(near_units(used[0], clue_text[used[0]]))))
        else:
            unit_names = common
            out["unit"] = field(next(iter(common)), "ok", checked_by=used)

    for i, key in enumerate(keys):
        if isinstance(key, tuple) and key[0] == "digits":
            kind, gl = key[1], glyphs[key[1]]
            o = ocr_strip_text(res[i])
            if kind == "rank":
                if o is None:
                    digit[kind] = (None, (digit[kind][1] + "; " if digit[kind][1] else "")
                                   + "OCR couldn't read it the same three times")
                elif o.lower() == rank_need.lower():
                    digit[kind] = (rank_need, None)
                else:
                    digit[kind] = (None, f"shapes read '{rank_need}' but OCR read '{o}'")
            elif o is not None and o.isdigit() and o != count_tries[kind[1]][0]:
                count_tries[kind[1]] = (None, f"shapes read '{count_tries[kind[1]][0]}' but OCR read '{o}'")
            elif kind[1] in count_soft and o != count_tries[kind[1]][0]:
                count_tries[kind[1]] = (None, count_soft[kind[1]] + "; OCR didn't confirm it")
    if count_tries:
        good = sorted({v for v, _ in count_tries.values() if v is not None})
        n_good = sum(v is not None for v, _ in count_tries.values())
        fails = "; ".join(sorted({w for v, w in count_tries.values() if v is None}))
        if len(good) == 1 and n_good >= 2:
            digit["count"] = (good[0], None)
        elif len(good) > 1:
            digit["count"] = (None, f"reads differently at different cut-offs: {good}")
        elif n_good == 1:
            digit["count"] = (None, f"only one of {len(count_tries)} cut-offs gave a clean read ({fails})", good[0])
        else:
            digit["count"] = (None, fails)
    fine_note = "read by drawing it in the game's font at the picture's own size"
    count_note = None
    if digit["count"][0] is not None and count_box is not None and k * s0 < COUNT_CHECK_K:
        v, _, guess, fit_ok = count_fine(img0, [(c + 0.5) * s0 for c in count_box], k * s0)
        if fit_ok and guess != digit["count"][0]:
            digit["count"] = (None, f"the shape checks read '{digit['count'][0]}', but drawn in the game's font "
                                    f"it looks like '{guess}'")
    elif digit["count"][0] is None and count_box is not None:
        v, fwhy, _, _ = count_fine(img0, [(c + 0.5) * s0 for c in count_box], k * s0)
        clean = {w for w, _ in count_tries.values() if w is not None}
        if v is not None and clean - {v}:
            digit["count"] = (None, f"drawn in the game's font it reads '{v}', but a shape check read {sorted(clean)}")
        elif v is not None:
            digit["count"], count_note = (v, None), fine_note
        else:
            digit["count"] = (None, f"{digit['count'][1]}; drawn in the game's font: {fwhy}")
    t, why = digit["count"][:2]
    if t is None:
        out["count"] = field(why="count: " + why)
    elif not re.fullmatch(r"[1-9]\d{0,4}", t):
        out["count"] = field(why=f"count read as '{t}', not a number")
    else:
        out["count"] = field(int(t), "ok", **({"note": count_note} if count_note else {}))

    maxr = top = None
    if unit_names:
        mine = [u for u in units if u["name"] in unit_names and u["ranks"]]
        rs = {u["ranks"] for u in mine if u["grows"]} or {u["ranks"] for u in mine}
        maxr = next(iter(rs)) if len(rs) == 1 else None
        top = max(rs) if rs else None
    rank_note = None
    if digit["rank"][0] is None and digit["rank"][1] != "outside the picture":
        v, fwhy, _, _ = rank_fine(img0, sx * s0, sy * s0, k * s0,
                                  {str(i) for i in range(1, top)} if promo and top else None)
        if v is not None:
            digit["rank"], rank_note = (v, None), fine_note
        else:
            digit["rank"] = (None, f"{digit['rank'][1]}; drawn in the game's font: {fwhy}")
    t, why = digit["rank"]
    notes_r = [rank_note] if rank_note else []
    badge_read = False
    if t is None:
        out["rank"] = field(why="rank badge: " + why)
    elif t == "Max":
        if promo:
            out["rank"] = field(why=f"the badge says Max, but the skill bar shows a promotion ({promo_why})", badge="Max")
        else:
            out["rank"] = (field(maxr, "ok", badge="Max", **({"note": rank_note} if rank_note else {})) if maxr else
                           field(why="badge says Max, but the unit's top rank isn't certain"
                                 + (f" (game has versions with {sorted(rs)} ranks)" if top else ""), badge="Max"))
    elif re.fullmatch(r"[1-9]\d?", t) and (not top or int(t) <= top):
        shown = int(t)
        if not top:
            notes_r.append("unit's number of ranks not known, so not cross-checked")
        if promo is None:
            badge_read = True
            out["rank"] = field(why=f"the badge shows {shown}, but can't tell whether the unit is being promoted "
                                    f"({promo_why})", badge=t)
        elif promo and top and shown + 1 > top:
            out["rank"] = field(why=f"the badge reads {shown} and the unit is being promoted, but it has only "
                                    f"{top} ranks", badge=t)
        elif promo:
            notes_r.append(f"being promoted ({promo_why}): the badge shows {shown}")
            out["rank"] = field(shown + 1, "ok", promoting=True, badge=t, note="; ".join(notes_r))
        else:
            out["rank"] = field(shown, "ok", **({"note": "; ".join(notes_r)} if notes_r else {}))
    else:
        out["rank"] = field(why=f"rank badge read as '{t}'" + (f", but this unit has at most {top} ranks" if top else ""))
    confirmed = out["unit"]["status"] == "ok" and (len(out["unit"]["checked_by"]) >= 2 or count_box is not None
                                                   or out["rank"]["status"] == "ok" or badge_read)
    if dlg_score < DIALOG_SURE_SCORE and not confirmed:
        why = (f"the dialog was only found loosely ({dlg_score:.2f}) and nothing confirmed it (two unit "
               "clues, or one plus the count box or the rank badge where they belong), so the positions may be wrong")
        for f in ("ign", "unit", "count", "rank"):
            if out[f]["status"] == "ok":
                out[f] = field(why=why, read=out[f]["value"])
    return out


def main(argv):
    if not argv:
        print(USAGE)
        return 2
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import glob
    paths = []
    for a in argv:
        if os.path.isdir(a):
            paths += sorted(p for p in glob.glob(os.path.join(a, "*"))
                            if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")))
        elif any(ch in a for ch in "*?"):
            paths += sorted(glob.glob(a))
        else:
            paths.append(a)
    for p in paths:
        print(json.dumps(read(p), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
