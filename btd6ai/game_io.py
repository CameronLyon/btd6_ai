"""Everything that touches the real screen / keyboard / mouse (Windows).

  Screen   - fast screen capture (mss)
  Inputs   - game-friendly mouse + keyboard (pydirectinput sends scancodes, which Unity games accept)
  Anchor   - "is this picture on screen right now?" via template matching (play button, defeat banner, ...)
  OCR      - reads the money / lives / round numbers from the HUD
  Game     - ties them together: state detection, reading numbers, placing/upgrading, reset sequences
"""
import json
import logging
import os
import re
import threading
import time
from collections import Counter

import cv2
import numpy as np

from . import actions
from .envbase import GameStateError, UserStop
from .hudmap import adapt_cfg_to_screen, aspect_bucket, screen_scale

log = logging.getLogger("game")


def save_debug_image(filename, img, keep_prefix=None, keep=4):
    """Write one diagnostic picture under debug/ and drop older ones that share keep_prefix.

    These are the few pictures worth keeping after a bad read. The Discord panel does not use this:
    its screenshots stay in memory and replace the previous one on the channel message."""
    try:
        folder = "debug"
        os.makedirs(folder, exist_ok=True)
        cv2.imwrite(os.path.join(folder, filename), img)
        if not keep_prefix:
            return
        paths = []
        for name in os.listdir(folder):
            if name.startswith(keep_prefix) and name.lower().endswith(".png"):
                path = os.path.join(folder, name)
                try:
                    paths.append((os.path.getmtime(path), path))
                except OSError:
                    continue
        paths.sort()
        stale = paths if keep <= 0 else paths[:-keep]
        for _mtime, path in stale:
            try:
                os.remove(path)
            except OSError:
                pass
    except Exception:
        pass


# ------------------------------------------------------------------------------------ parsing
_CONF = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "l": "1", "I": "1", "|": "1", "i": "1",
                       "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "g": "9", "G": "6"})


def pop_digit_crop(img):
    """The pop number, after the pop icon has been blanked. A one-pixel leftover of the burst is skipped, so the
    crop is the digit itself. None when nothing digit-sized is left."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.size == 0:
        return None
    white = img.min(axis=2) >= 215
    cols = np.where(white.sum(axis=0) >= 2)[0]
    if cols.size == 0:
        return None
    gap = 14
    short = 8
    runs, start, prev = [], int(cols[0]), int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - prev > gap:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    wide = [(a, b) for a, b in runs if b - a >= short]
    if not wide:
        return None
    lo, hi = wide[0]
    return img[:, max(0, lo - 2): min(img.shape[1], hi + 3)]


def lone_pop_zero(ocr, masked):
    """True when the only number in the digit crop is 0. A counter of 0 is one round glyph; the wide picture reads
    as nothing, and one of the two binarisations of a messy crop can turn that glyph into a 1."""
    img = pop_digit_crop(masked)
    if img is None:
        return False
    nums = []
    for v in ocr.variants(img):
        nums.extend(val for val, _wt in money_votes(ocr.text(v)))
    return bool(nums) and all(n == 0 for n in nums)


def trim_to_text(img, gap=14, pad=5):
    """HUD numbers are white glyphs with a dark outline. Crop a (deliberately too wide) strip down to the
    first run of white glyphs, so a 5-digit '$12,345' fits and the map behind it isn't read as text."""
    white = img.min(axis=2) >= 215
    dark = img.max(axis=2) <= 70
    # A glyph column has white AND its black outline. Bare white scenery (the barn roof along the top of One Two Tree sits
    # right next to the counter) is white with no outline, and counted as text it made the strip 219 px of 'glyphs' that
    # read as '' - 'could not read the money counter' six times running on a clearly readable '$46'.
    cols = np.where((white.sum(axis=0) >= 2) & (dark.sum(axis=0) >= 2))[0]
    if cols.size == 0:
        cols = np.where(white.sum(axis=0) >= 2)[0]
    if cols.size == 0:
        return img
    end = cols[0]
    for c in cols[1:]:
        if c - end > gap:
            break
        end = c
    return img[:, max(0, cols[0] - pad): min(img.shape[1], end + pad + 1)]


# Cash-strip sizes measured on 1920x1080. Other screens scale these by the live screen height.
_CASH_GAP = 14
_CASH_SHORT = 8
_CASH_DOLLAR_W = (16, 18)
_CASH_PAD = 5
_CASH_REF_H = 1080


def cash_scale(img=None, cfg=None):
    """How much larger this cash strip is than the 1080p sizes above."""
    if cfg:
        h = int(((cfg.get("screen") or {}).get("h")) or 0)
        if h > 0:
            return max(1.0, h / float(_CASH_REF_H))
    if img is not None and getattr(img, "shape", None) is not None and img.shape[0] > 0:
        return max(1.0, img.shape[0] / 40.0)
    return 1.0


def _cash_px(scale, px):
    return max(1, int(round(float(px) * float(scale or 1.0))))


def _banana_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Laptop banana is yellow-orange. The drawn test icon is yellow-green. Dull scenery is left out.
    banana = ((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 45) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 140))
    return hsv, banana


def _mask_runs(mask, gap):
    cols = np.where(mask)[0]
    if cols.size == 0:
        return []
    runs, start, prev = [], int(cols[0]), int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - prev > gap:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    return runs


def banana_start(img, scale=None):
    """First column of the banana icon beside the cash digits, or None when the icon is not in the crop."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[1] < 8:
        return None
    scale = cash_scale(img) if scale is None else scale
    _hsv, banana = _banana_mask(img)
    white = img.min(axis=2) >= 215
    dark = img.max(axis=2) <= 70
    cfrac = banana.mean(axis=0)
    wfrac = white.mean(axis=0)
    dfrac = dark.mean(axis=0)
    digit = (wfrac >= 0.18) & (dfrac >= 0.12)
    color_start = None
    # An orange HUD can paint most of the crop. Only trust a banana blob when the crop is not mostly that colour.
    if float(banana.mean()) < 0.50:
        gap = max(2, _cash_px(scale, 3))
        min_w = max(8, _cash_px(scale, 10))
        for a, b in reversed(_mask_runs(cfrac >= 0.22, gap)):
            if (b - a + 1) >= min_w and a > img.shape[1] * 0.35:
                color_start = a
                break
    start = color_start
    if start is not None:
        # The white shine sits just left of the yellow banana. Stop before a digit column.
        c = start - 1
        limit = max(0, start - _cash_px(scale, 28))
        while c >= limit and not digit[c] and (wfrac[c] >= 0.10 or cfrac[c] >= 0.10 or dfrac[c] >= 0.20):
            start = c
            c -= 1
    if start is None:
        if float(wfrac[-3:].mean()) >= 0.7:
            c = img.shape[1] - 1
            while c > 0 and wfrac[c] >= 0.45 and not digit[c]:
                c -= 1
            start = c + 1
        else:
            dcols = np.where(digit)[0]
            if dcols.size:
                last = int(dcols[-1])
                for a, b in _mask_runs(wfrac >= 0.25, 2):
                    if a > last and (b - a + 1) >= max(5, _cash_px(scale, 5)):
                        start = a
                        break
    dcols = np.where(digit)[0]
    if start is not None and dcols.size:
        start = max(int(start), int(dcols[-1]) + 1)
    if start is None or start <= _cash_px(scale, _CASH_DOLLAR_W[0]) or start >= img.shape[1] - 2:
        return None
    return int(start)


def clean_money(img, scale=None):
    """Paint out the banana icon next to the cash number.

    The icon's highlight is what OCR reads as an extra digit on the end ('$399' -> '3991').
    """
    if img is None or getattr(img, "ndim", 0) != 3 or img.size == 0:
        return img
    scale = cash_scale(img) if scale is None else scale
    start = banana_start(img, scale=scale)
    if start is None:
        return img
    out = img.copy()
    pad = _cash_px(scale, 2)
    out[:, max(0, start - pad):] = 0
    return out


def money_kept_runs(img, gap=None, pad=None, scale=None):
    """White outlined glyph runs in the cash strip, left to right. Short leftover banana highlights are dropped."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[1] < 4:
        return []
    scale = cash_scale(img) if scale is None else scale
    gap = _cash_px(scale, _CASH_GAP) if gap is None else int(gap)
    short = _cash_px(scale, _CASH_SHORT)
    white = img.min(axis=2) >= 215
    dark = img.max(axis=2) <= 70
    cols = np.where((white.sum(axis=0) >= 2) & (dark.sum(axis=0) >= 2))[0]
    if cols.size == 0:
        cols = np.where(white.sum(axis=0) >= 2)[0]
    if cols.size == 0:
        return []
    runs, start, prev = [], int(cols[0]), int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - prev > gap:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    kept = []
    banana_at = banana_start(img, scale=scale)
    for a, b in runs:
        if banana_at is not None and a >= banana_at:
            continue
        if (b - a + 1) < short and kept:
            continue
        kept.append((a, b))
    return kept


def cash_crop_has_one_digit(img, scale=None):
    """True when the cleaned cash crop holds one digit-sized glyph. A real $1-$9 after a purchase looks like this."""
    if img is None or getattr(img, "ndim", 0) != 3:
        return False
    scale = cash_scale(img) if scale is None else scale
    cleaned = clean_money(img, scale=scale)
    runs = money_kept_runs(cleaned, scale=scale)
    if not runs:
        return False
    dollar_lo, dollar_hi = (_cash_px(scale, w) for w in _CASH_DOLLAR_W)
    digits = []
    for a, b in runs:
        width = b - a + 1
        if dollar_lo <= width <= dollar_hi + _cash_px(scale, 4) and not digits:
            continue
        digits.append((a, b))
    if len(digits) == 1:
        return True
    if len(runs) == 1:
        return True
    return False


def cash_without_banana(img, scale=None):
    """Cash crop cut off at the banana. Painting the icon black made '$12' read as '2'."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[1] < 8:
        return img
    scale = cash_scale(img) if scale is None else scale
    start = banana_start(img, scale=scale)
    if start is None:
        return img
    return img[:, :start]


def cash_votes_from_texts(texts):
    """OCR votes for a cash crop. A leading 0 is the '$' misread, not a balance."""
    votes = []
    for txt in texts:
        digits = re.sub(r"[^0-9]", "", txt or "")
        if digits.startswith("0") and len(digits) > 1:
            continue
        votes.extend(money_votes(txt))
    return votes


def trim_money(img, gap=None, pad=None, scale=None):
    """Crop the cash strip to the digits after the banana icon has been painted out.

    The banana sits inside the money box. One OCR look reads its highlight as an extra digit
    ('$331' -> '3317', '$186' -> '1867'). Pixel sizes are the 1080p values, scaled to this crop.
    """
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[1] < 8:
        return img
    scale = cash_scale(img) if scale is None else scale
    gap = _cash_px(scale, _CASH_GAP) if gap is None else int(gap)
    pad = _cash_px(scale, _CASH_PAD) if pad is None else int(pad)
    cleaned = clean_money(img, scale=scale)
    runs = money_kept_runs(cleaned, gap=gap, pad=pad, scale=scale)
    if not runs:
        return trim_to_text(cleaned, gap=gap, pad=pad)
    start, end = runs[0][0], runs[-1][1]
    trimmed = cleaned[:, max(0, start - pad): min(cleaned.shape[1], end + pad + 1)]
    # A misfire that keeps only the '$' leaves a sliver the OCR cannot read. Keep the untrimmed strip then.
    if trimmed.shape[1] < _cash_px(scale, 16):
        return cleaned if cleaned is not None else img
    return trimmed


def parse_int(text):
    """'$1,250' -> 1250, 'S0O' -> 500 (common OCR confusions fixed); None if there are no digits."""
    digits = re.sub(r"[^0-9]", "", (text or "").translate(_CONF))
    return int(digits) if digits else None


def money_votes(text):
    """The HUD shows money with a thousands separator ('$3,887'). The two OCR binarisations disagree about that
    comma: one keeps it ('3.887'), the other reads it as a '1' ('31887'). Return [(value, weight)] so the
    voting settles on the right number: a reading with a real separator counts double; a separator-less
    reading with a '1' where the comma should be has that '1' dropped."""
    t = (text or "").translate(_CONF).strip()
    digits = re.sub(r"[^0-9]", "", t)
    if not digits:
        return []
    if re.search(r"\d[.,:;']\d{3}$", t):
        return [(int(digits), 2)]
    if len(digits) >= 5 and digits[-4] == "1":
        return [(int(digits[:-4] + digits[-3:]), 1)]
    return [(int(digits), 1)]


# Digits-only cash crop. At 1920x1080 the tested left edge is x=364; the calibrated box starts at 348.
# This 2880x1800 PC keeps a thin leading 1 at x=576. Other sizes scale with the live screen.
_MONEY_DIGITS_X = {
    "16:9": (1920, 364),
    "16:10": (2880, 576),
    "4:3": (1920, 364),
}
LARGE_CASH_RISE = 15000


def leading_dollar_suspect(old, new):
    """True when `new` looks like `old` with a misread '$' kept as a leading digit.

    5133 -> 85133 keeps the old digits at the end. 5133 -> 8133 keeps the length and changes only
    the first digit. Either reading is treated as suspect until a digits-only crop agrees.
    """
    try:
        before, after = str(int(old)), str(int(new))
        old_n = int(old)
    except (TypeError, ValueError):
        return False
    if old_n <= 0 or not before or not after:
        return False
    # The '$' is one glyph, so a misread adds one leading digit: 5133 -> 85133, 67 -> 567.
    # A longer jump such as 8 -> 228 is a real correction, not that glyph.
    if len(after) == len(before) + 1 and after.endswith(before):
        return True
    if len(after) == len(before) and after[1:] == before[1:] and after[0] != before[0]:
        return True
    return False


def large_cash_rise(old, new):
    """True when cash jumped by more than the recorder's impossible-balance step."""
    try:
        return int(new) > int(old) + LARGE_CASH_RISE
    except (TypeError, ValueError):
        return False


def extra_digit_cash(old, new):
    """True when `new` looks like `old` with one extra digit.

    630 -> 6302 keeps the old digits and adds one. 529 -> 55550 is a larger jump and is
    caught by the rise check. A real 999 -> 1000 adds a digit too, so the caller confirms.
    """
    try:
        before, after = str(int(old)), str(int(new))
        old_n, new_n = int(old), int(new)
    except (TypeError, ValueError):
        return False
    if old_n <= 0 or new_n <= old_n:
        return False
    if len(after) != len(before) + 1:
        return False
    if after.startswith(before) or after.endswith(before):
        return True
    # One inserted digit: the old digits stay in order inside the new reading.
    i = 0
    for ch in after:
        if i < len(before) and ch == before[i]:
            i += 1
    return i == len(before)


def cash_jump_suspect(old, new):
    """A cash look the trainer must confirm before it is logged."""
    return leading_dollar_suspect(old, new) or large_cash_rise(old, new) or extra_digit_cash(old, new)


def cash_reads_agree(a, b):
    try:
        a, b = int(a), int(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(20, int(0.05 * max(abs(a), abs(b), 1)))


def parse_round(text, max_round):
    """'12/40' -> 12. Also copes with the slash being read as a digit ('1240')."""
    text = text or ""
    m = re.search(r"(\d+)\s*[/\\]\s*(\d+)", text)
    if m:
        return int(m.group(1))
    digits = re.sub(r"[^0-9]", "", text.translate(_CONF))
    mx = str(max_round)
    if digits.endswith(mx) and len(digits) > len(mx):
        digits = digits[: -len(mx)]
    return int(digits) if digits else None


# ------------------------------------------------------------------------------------ upgrade prices
_PRICE_CONF = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "s": "5", "B": "8", "Z": "2"})


def price_digits_images(crop):
    """The price of an upgrade button is '$' + digits in white (affordable) or red (not), outlined in dark green, on a green
    or blue-grey button. `crop` = a 40-px-high strip centred on where the price sits. Returns the digits alone as
    black-on-white images for the OCR (two renderings), or [] when the strip does not hold a price.

    The '$' glyph is short (12-14 px) and the digits are tall (18-22), the OCR keeps misreading the '$' as a 5 or an S
    so it is cut off by shape, and so is everything else that is not a digit: the thousands comma sits low, 'Needs Water'
    and 'Upgrade Locked' sit above the band, a selection frame or a gleam is far too wide. Found on real frames of both
    panel sides."""
    if crop is None or crop.ndim != 3 or crop.shape[0] < 36:
        return []
    # The 1080p limits below were measured on a 40 px strip. This screen's strip is taller, and the
    # '$' on a 2880x1800 panel is about 31 px, so a fixed 16 px cap rejected every live price.
    scale = crop.shape[0] / 40.0
    mid = crop.shape[0] // 2
    min_w, max_w = max(3, int(round(4 * scale))), max(40, int(round(40 * scale)))
    min_h = max(8, int(round(10 * scale)))
    min_digit_h = max(12, int(round(16 * scale)))
    b, g, r = (crop[..., i].astype(np.int16) for i in range(3))
    mask = ((crop.min(axis=2) >= 215) | ((r >= 170) & (g <= 90) & (b <= 90))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a >= 6 and min_w <= w <= max_w and h >= min_h and y <= mid <= y + h:   # the glyph crosses the strip's middle
            keep.append((x, y, w, h, i))
    keep.sort()
    if len(keep) < 3:                                   # the '$' and at least two digits
        return []
    # On the tall panel the '$' is nearly as tall as the digits, so it is dropped by position, not by being short.
    if keep[0][3] > max(k[3] for k in keep[1:]) + max(2, int(round(4 * scale))):
        return []
    if any(k[3] < min_digit_h for k in keep[1:]):
        return []                                       # not '$' followed by digit-sized glyphs
    digits = keep[1:]
    only = np.zeros_like(mask)
    for _, _, _, _, i in digits:
        only[lab == i] = 255
    x0, x1 = max(0, digits[0][0] - 4), digits[-1][0] + digits[-1][2] + 4
    sub = only[:, x0:x1]
    out = []
    for scale, grow in ((3, 3), (4, 0)):
        im = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        _, im = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
        if grow:
            im = cv2.dilate(im, np.ones((grow, grow), np.uint8))
        out.append(cv2.copyMakeBorder(255 - im, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255))
    return out


def price_from_text(text):
    """OCR text of the digits of a price -> int, or None if it is not a plausible upgrade price (letters, nothing, < 20)."""
    t = (text or "").translate(_PRICE_CONF)
    if re.search(r"[A-Za-z]", t):
        return None
    digits = re.sub(r"[^0-9]", "", t)
    if len(digits) < 2 or len(digits) > 5:
        return None
    v = int(digits)
    return v if 20 <= v <= 99999 else None


# ------------------------------------------------------------------------------------ screen
def is_reward_splash(frame):
    """The full-screen purple starfield of the reward screens (Insta Monkey!, Level up!, medal ...). There is no HUD on
    them, so a normal game screen never looks like this: >55% of the picture is dark purple (seen: 0.59-0.75 on the
    splashes, 0.00-0.005 on the game, the Victory card and the Defeat screen)."""
    small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h >= 115) & (h <= 150) & (s_ >= 50) & (v >= 25) & (v <= 200)
    return float(mask.mean()) >= 0.35


# BitBlt fails when two captures run at once, or when one mss handle is used from a different thread
# than the one that opened it. One lock covers every grab; a failed handle is thrown away and opened again.
_CAPTURE_LOCK = threading.Lock()


class Screen:
    def __init__(self):
        self.sct = None
        self.mon = None
        self.w = self.h = 0
        self.layout = []
        self._open()

    def _open(self):
        import mss
        self.sct = mss.mss()
        mons = self.sct.monitors[1:]
        if not mons:
            raise RuntimeError("no monitors found")
        # The primary monitor always sits at the virtual-desktop origin (0,0) - the same coordinate system the
        # mouse uses. mss does NOT guarantee it is listed first, so pick it by position (not monitors[1]).
        self.mon = next((m for m in mons if m["left"] == 0 and m["top"] == 0), mons[0])
        self.w, self.h = self.mon["width"], self.mon["height"]
        self.layout = [(m["left"], m["top"], m["width"], m["height"]) for m in mons]

    def close(self):
        sct, self.sct = self.sct, None
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass

    def _grab_once(self, rect):
        x, y, w, h = (0, 0, self.w, self.h) if rect is None else [int(v) for v in rect]
        box = {"left": self.mon["left"] + x, "top": self.mon["top"] + y, "width": max(1, w), "height": max(1, h)}
        return np.ascontiguousarray(np.asarray(self.sct.grab(box))[:, :, :3])  # BGR

    def grab(self, rect=None):
        with _CAPTURE_LOCK:
            try:
                return self._grab_once(rect)
            except Exception as exc:
                if "bitblt" not in str(exc).lower() and "graphics function" not in str(exc).lower():
                    raise
                log.warning("screen capture failed (%s) - reopening it", exc)
                self.close()
                self._open()
                return self._grab_once(rect)


def placeable_cells(cfg):
    """Every spot a tower can stand on in this map (land and water cells of the saved sweep), as an (N, 2) array of screen
    pixels - or None when the map has no usable sweep. A click that lands near one of these can hit a tower."""
    try:
        from .mapswitch import current
        from . import slotscan as _S
        slug, _mode = current(cfg)
        info = _S.load_scan(slug) if slug else None
        sc = cfg.get("screen") or {}
        w, h = int(sc.get("w") or 1920), int(sc.get("h") or 1080)
        got = _S.zone_arrays(info, w, h) if info else None
        if not got:
            return None
        land, water, xs, ys = got[0], got[1], got[2], got[3]
        jj, ii = np.nonzero(land | water)
        if not len(jj):
            return None
        return np.stack([np.asarray(xs, float)[ii], np.asarray(ys, float)[jj]], axis=1)
    except Exception:       # noqa: BLE001 - a click-off spot must never stop a game from starting
        return None


def _clearance(grid, pts, chunk=400):
    """For each grid point: the distance to the nearest of `pts` (999 when there are none)."""
    if pts is None or not len(pts):
        return np.full(len(grid), 999.0)
    out = np.empty(len(grid))
    for i in range(0, len(grid), chunk):
        g = grid[i:i + chunk]
        out[i:i + chunk] = np.min(np.linalg.norm(g[:, None, :] - pts[None, :, :], axis=2), axis=1)
    return out


# A tower's click area reaches about this far past the spot it stands on, so a click-off spot must be at least this far from
# every spot a tower can stand on. (Seen live: the old top-center spot sat on the pond's tower spots and kept re-opening a tower.)
CLICKOFF_CLEARANCE = 80


def _live_px(cfg, px, axis="avg"):
    """A distance measured on the calibration screen, in this screen's pixels."""
    sx, sy = screen_scale(cfg)
    scale = sx if axis == "x" else sy if axis == "y" else (sx + sy) / 2.0
    return max(1, int(round(float(px) * scale)))


def compute_safe_points(cfg, n=3):
    """Empty-ground spots to click so a selected tower's info panel closes.

    BTD6 puts that panel on the far left (x < ~430) or - when the tower is on the left half - on the right, in the
    strip just left of the shop (x ~1245-1650). A click that lands ON the panel does not close it, so only the middle
    band is usable: the points are the spots in it that are furthest from every tower slot AND from every spot the
    map sweep says a tower can stand on (towers also go to 'nearby valid spots' when their own slot is refused)."""
    pc = cfg.get("pops") or {}
    x0, x1 = pc.get("safe_x", [480, 1215])
    y0, y1 = pc.get("safe_y", [130, 990])
    inset = _live_px(cfg, 60)                   # stay off the band's edges: the panels start right beside them
    step = _live_px(cfg, 15)
    gx0, gx1, gy0, gy1 = int(x0) + inset, int(x1) - inset, int(y0) + inset, int(y1) - inset
    slots = np.array(cfg.get("slots") or [], dtype=float).reshape(-1, 2)
    cells = placeable_cells(cfg)
    grid = np.array([(x, y) for x in range(gx0, gx1 + 1, step) for y in range(gy0, gy1 + 1, step)], dtype=float)
    d = np.minimum(_clearance(grid, slots), _clearance(grid, cells))
    pts = []
    sc = cfg.get("safe_click")
    if sc and x0 <= sc[0] <= x1 and y0 <= sc[1] <= y1:
        near = float(min(_clearance(np.array([sc], float), slots)[0], _clearance(np.array([sc], float), cells)[0]))
        if near >= _live_px(cfg, CLICKOFF_CLEARANCE) or (cells is None and not len(slots)):
            pts.append((int(sc[0]), int(sc[1])))
    while len(pts) < n:
        score = d.copy()
        for p in pts:
            score = np.minimum(score, 0.5 * np.linalg.norm(grid - np.array(p, dtype=float), axis=1))
        i = int(np.argmax(score))
        pts.append((int(grid[i][0]), int(grid[i][1])))
    return pts


def _live_screen(cfg, width=None, height=None):
    sc = (cfg or {}).get("screen") or {}
    try:
        w = int(width or sc.get("w") or 0)
        h = int(height or sc.get("h") or 0)
    except (TypeError, ValueError):
        return 0, 0
    return w, h


def _scale_points(points, src_w, src_h, dst_w, dst_h):
    """Map pixel points from one screen size onto another."""
    if src_w < 1 or src_h < 1 or dst_w < 1 or dst_h < 1:
        return list(points)
    if src_w == dst_w and src_h == dst_h:
        return [(float(x), float(y)) for x, y in points]
    sx, sy = float(dst_w) / float(src_w), float(dst_h) / float(src_h)
    return [(float(x) * sx, float(y) * sy) for x, y in points]


_NATIVE_SCAN_CACHE = {}


def _native_scan(info, cfg):
    """The screen size a saved sweep was made on, and its land/water grids.

    A sweep stores pixel steps, not the screen size. The grids only line up on that original size,
    so click-off finds that size and then scales the grids to the screen in use now."""
    from . import slotscan as _S
    rows = (info or {}).get("land_grid") or []
    if not rows or not rows[0]:
        return None
    cache_key = (id(info), str((info or {}).get("slug") or ""), len(rows), len(rows[0]),
                 int((info or {}).get("step_x") or (info or {}).get("step") or 0))
    cached = _NATIVE_SCAN_CACHE.get(cache_key)
    if cached:
        return cached
    prefer = []
    for src in ((cfg or {}).get("screen_calibrated"), (cfg or {}).get("screen")):
        if isinstance(src, dict):
            try:
                prefer.append((int(src.get("w") or 0), int(src.get("h") or 0)))
            except (TypeError, ValueError):
                pass
    prefer.extend((
        (2880, 1800), (1920, 1080), (1920, 1200), (2560, 1440), (2560, 1600),
        (1600, 900), (1366, 768), (3840, 2160), (1280, 720), (1680, 1050),
    ))
    seen = set()
    for w, h in prefer:
        if w < 100 or h < 100 or (w, h) in seen:
            continue
        seen.add((w, h))
        got = _S.zone_arrays(info, w, h)
        if got and len(got[3]) == len(rows) and len(got[2]) == len(rows[0]):
            _NATIVE_SCAN_CACHE[cache_key] = ((w, h), got)
            return (w, h), got
    step_x = int(info.get("step_x") or info.get("step") or 0)
    step_y = int(info.get("step_y") or step_x or 0)
    if step_x < 1 or step_y < 1:
        return None
    cols, nrows = len(rows[0]), len(rows)
    for w in range(800, 4001, 2):
        sx = w / 1920.0
        xs = list(range(int(round(40 * sx)), int(round(1600 * sx)) + 1, step_x))
        if len(xs) != cols:
            continue
        for h in range(600, 2501, 2):
            sy = h / 1080.0
            ys = list(range(int(round(70 * sy)), int(round(1040 * sy)) + 1, step_y))
            if len(ys) != nrows:
                continue
            got = _S.zone_arrays(info, w, h)
            if got:
                _NATIVE_SCAN_CACHE[cache_key] = ((w, h), got)
                return (w, h), got
    return None


def _zones_on_screen(info, cfg, width, height):
    """Land/water grids for `info`, scaled onto `width` x `height`."""
    from . import slotscan as _S
    native = _native_scan(info, cfg)
    if not native:
        got = _S.zone_arrays(info, width, height)
        return got
    (src_w, src_h), got = native
    if src_w == width and src_h == height:
        return got
    land, water, xs, ys, _hud, _sx, _sy = got
    live_xs, live_ys, hud, step_x, step_y = _S._scaled_grid(width, height, None, None)
    xs_a = np.asarray(xs, dtype=float)
    ys_a = np.asarray(ys, dtype=float)
    sx, sy = float(src_w) / float(width), float(src_h) / float(height)
    out_land = np.zeros((len(live_ys), len(live_xs)), dtype=bool)
    out_water = np.zeros_like(out_land)
    land = np.asarray(land, dtype=bool)
    water = np.asarray(water, dtype=bool)
    for j, y in enumerate(live_ys):
        jj = int(np.argmin(np.abs(ys_a - (float(y) * sy))))
        for i, x in enumerate(live_xs):
            ii = int(np.argmin(np.abs(xs_a - (float(x) * sx))))
            out_land[j, i] = bool(land[jj, ii])
            out_water[j, i] = bool(water[jj, ii])
    out_water &= ~out_land
    return out_land, out_water, live_xs, live_ys, hud, step_x, step_y


def _scan_for_clickoff(cfg):
    """Land/water grids for the current map on this screen, or None when there is no usable sweep."""
    try:
        from .mapswitch import current
        from . import slotscan as _S
        slug, _mode = current(cfg)
        info = _S.load_scan(slug) if slug else None
        w, h = _live_screen(cfg)
        if not info or w < 100 or h < 100:
            return None
        got = _zones_on_screen(info, cfg, w, h)
        if not got:
            return None
        return got, w, h
    except Exception:       # noqa: BLE001 - a click-off spot must never stop a game from starting
        return None


# A normal tower footprint is about 50 px on the 1920x1080 reference screen, so its radius is 25 px.
# Click-off tries 8x, then 7x, then 6x, then 5x, then 4x, then 3x. The clickable body reaches
# farther than the footprint, and that reach is measured on the calibration screen.
NORMAL_TOWER_RADIUS = 25
TOWER_CLICK_RADIUS = 60
TOWER_BODY_PX = 42
CLICKOFF_START_MULT = 8
CLICKOFF_MIN_MULT = 3
CLICKOFF_MULTIPLIERS = (8, 7, 6, 5, 4, 3)


def normal_tower_radius(cfg, width=None, height=None):
    """Radius of a normal tower on this screen, scaled from the 1920x1080 reference."""
    w, h = _live_screen(cfg, width, height)
    if w < 100 or h < 100:
        w, h = 1920, 1080
    scale = (w / 1920.0 + h / 1080.0) / 2.0
    return max(1, int(round(NORMAL_TOWER_RADIUS * scale)))


def clickoff_clearance(cfg, multiplier=CLICKOFF_MIN_MULT):
    """Gap from a click-off spot to any slot, tower body, or placeable cell, in tower radii."""
    return int(multiplier) * normal_tower_radius(cfg)


def _xy_points(rows):
    """Pixel points from slot lists. Rows may be [x, y] or {"xy": [x, y]}."""
    pts = []
    for row in rows or []:
        if isinstance(row, dict):
            row = row.get("xy")
        if not row or len(row) < 2:
            continue
        try:
            pts.append((float(row[0]), float(row[1])))
        except (TypeError, ValueError):
            continue
    return pts


def _read_json_file(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _published_geometry(cfg):
    """Cached published layout for this map, or None when this PC has no copy."""
    try:
        from .mapswitch import current, ROOT
        slug, _mode = current(cfg)
        if not slug:
            return None
        path = os.path.join(ROOT, "runs", "_distributed", "maps", slug, "geometry", "geometry.json")
        return _read_json_file(path)
    except Exception:       # noqa: BLE001 - a missing layout must not stop click-off
        return None


def _published_scan(packet):
    if not isinstance(packet, dict):
        return None
    inner = packet.get("geometry") if isinstance(packet.get("geometry"), dict) else packet
    scan = inner.get("scan") if isinstance(inner, dict) else None
    return scan if isinstance(scan, dict) else None


def _published_frame_matches(packet, cfg):
    """True when the published pixels are already this screen's pixels."""
    sc = cfg.get("screen") or {}
    try:
        live_w, live_h = int(sc.get("w") or 0), int(sc.get("h") or 0)
    except (TypeError, ValueError):
        return False
    if live_w < 100 or live_h < 100 or not isinstance(packet, dict):
        return False
    frame = packet.get("reference_screen") if isinstance(packet.get("reference_screen"), dict) else {}
    inner = packet.get("geometry") if isinstance(packet.get("geometry"), dict) else {}
    canon = inner.get("canonical") if isinstance(inner.get("canonical"), dict) else {}
    if not frame:
        frame = canon.get("frame") if isinstance(canon.get("frame"), dict) else {}
    try:
        return int(frame.get("w") or 0) == live_w and int(frame.get("h") or 0) == live_h
    except (TypeError, ValueError):
        return False


def potential_slot_points(cfg):
    """Every slot a tower can stand on: live config, local sweep, and the published layout.

    Published slots are included even when the live config still has the smaller local list,
    so a later layout cannot put a tower next to the click-off spot. Scan and published points
    are scaled onto the live screen."""
    live_w, live_h = _live_screen(cfg)
    pts = []
    for key in ("slots", "big_slots"):
        pts.extend(_xy_points(cfg.get(key)))
    try:
        from .mapswitch import current
        from . import slotscan as _S
        slug, _mode = current(cfg)
        info = _S.load_scan(slug) if slug else None
    except Exception:       # noqa: BLE001
        info = None
    if info:
        scan_pts = _xy_points(info.get("slots")) + _xy_points(info.get("big_slots"))
        native = _native_scan(info, cfg)
        if native and live_w >= 100 and live_h >= 100:
            (src_w, src_h), _got = native
            pts.extend(_scale_points(scan_pts, src_w, src_h, live_w, live_h))
        else:
            pts.extend(scan_pts)
    packet = _published_geometry(cfg)
    if packet:
        try:
            from .dist.layout import canonical_frame, canonical_slots
            pub_pts = _xy_points(canonical_slots(packet))
            src_w, src_h = canonical_frame(packet)
        except Exception:   # noqa: BLE001
            pub_pts = _xy_points(packet.get("slots"))
            src_w, src_h = 0, 0
        scan = _published_scan(packet)
        if scan:
            pub_pts.extend(_xy_points(scan.get("slots")))
            pub_pts.extend(_xy_points(scan.get("big_slots")))
            pub_pts.extend(_xy_points(scan.get("canonical_slots")))
        if src_w < 100 or src_h < 100:
            frame = packet.get("reference_screen") if isinstance(packet.get("reference_screen"), dict) else {}
            try:
                src_w, src_h = int(frame.get("w") or 0), int(frame.get("h") or 0)
            except (TypeError, ValueError):
                src_w, src_h = 0, 0
        if live_w >= 100 and live_h >= 100 and src_w >= 100 and src_h >= 100:
            pts.extend(_scale_points(pub_pts, src_w, src_h, live_w, live_h))
        elif _published_frame_matches(packet, cfg):
            pts.extend(pub_pts)
    seen = set()
    out = []
    for x, y in pts:
        key = (round(x, 1), round(y, 1))
        if key in seen:
            continue
        seen.add(key)
        out.append((x, y))
    return out


def _tower_reach_points(points, cfg):
    """Slot points plus the body and the top of the clickable tower that stands there."""
    body = float(_live_px(cfg, TOWER_BODY_PX))
    reach = float(_live_px(cfg, TOWER_CLICK_RADIUS))
    out = []
    for x, y in points:
        out.append((float(x), float(y)))
        out.append((float(x), float(y) - body))
        out.append((float(x), float(y) - reach))
    return out


def clickoff_x_band(cfg, width):
    """Horizontal span that stays out of the upgrade panels and the tower shop."""
    pc = cfg.get("pops") or {}
    half = int(pc.get("half_w") or _live_px(cfg, 110, "x"))
    pad = _live_px(cfg, 30, "x")
    left_cx = pc.get("left_cx")
    right_cx = pc.get("right_cx")
    x0 = int(left_cx) + half + pad if left_cx else int(round(0.18 * width))
    x1 = int(right_cx) - half - pad if right_cx else int(round(0.68 * width))
    if x1 <= x0:
        x0, x1 = int(round(0.22 * width)), int(round(0.62 * width))
    return x0, x1


def _clickoff_blockers(cfg, land, water, xs, ys):
    """Slots, tower bodies, and every sweep cell a tower can stand on, now or in a later layout."""
    pts = _tower_reach_points(potential_slot_points(cfg), cfg)
    land = np.asarray(land, dtype=bool)
    water = np.asarray(water, dtype=bool)
    cells = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if land[j, i] or water[j, i]:
                cells.append((float(x), float(y)))
    pts.extend(_tower_reach_points(cells, cfg))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.array(pts, dtype=float)


def _union_clickoff_grids(cfg):
    """Local sweep, with any published placeable cell also treated as occupied.

    A cell is a click-off obstacle only when neither sweep says a tower can stand there."""
    got = _scan_for_clickoff(cfg)
    if not got:
        return None
    (land, water, xs, ys, hud, sx, sy), w, h = got
    land = np.asarray(land, dtype=bool).copy()
    water = np.asarray(water, dtype=bool).copy()
    packet = _published_geometry(cfg)
    scan = _published_scan(packet) if packet else None
    if scan:
        try:
            other = _zones_on_screen(scan, cfg, w, h)
        except Exception:   # noqa: BLE001
            other = None
        if other and list(other[2]) == list(xs) and list(other[3]) == list(ys):
            land |= np.asarray(other[0], dtype=bool)
            water |= np.asarray(other[1], dtype=bool)
            water &= ~land
    return (land, water, xs, ys, hud, sx, sy), w, h


def obstacle_click_from_grids(land, water, xs, ys, hud, center, blockers=None, clearance=180, x_band=None):
    """Obstacle cell nearest `center` that is clear of towers and outside the side menus.

    An obstacle is a sweep cell where neither a land tower nor a water tower can stand.
    The cell must also sit at least `clearance` from every blocker, and its x must stay
    inside `x_band` so the click misses the upgrade panels and the tower shop."""
    land = np.asarray(land, dtype=bool)
    water = np.asarray(water, dtype=bool)
    xs = [int(x) for x in xs]
    ys = [int(y) for y in ys]
    cx, cy = float(center[0]), float(center[1])
    block = np.asarray(blockers if blockers is not None else [], dtype=float).reshape(-1, 2)
    x0, x1 = (None, None) if not x_band else (int(x_band[0]), int(x_band[1]))
    best = None
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if land[j, i] or water[j, i]:
                continue
            if any(a <= x <= c and b <= y <= d for a, b, c, d in hud):
                continue
            if x0 is not None and not (x0 <= x <= x1):
                continue
            if len(block):
                gap = float(np.min(np.hypot(block[:, 0] - x, block[:, 1] - y)))
            else:
                gap = 9999.0
            if gap < float(clearance):
                continue
            dist = float(np.hypot(x - cx, y - cy))
            row = (dist, -gap, int(x), int(y))
            if best is None or dist < best[0] or (dist == best[0] and gap > -best[1]):
                best = row
    if best is None:
        return None
    return (int(best[2]), int(best[3]))


def bottom_center_clickoff(cfg, width=None, height=None):
    """Bottom-center of the game area, as far down as the map still goes.

    Used when the sweep has no obstacle cell that is clear of towers and outside the side menus."""
    from . import slotscan as _S
    sc = cfg.get("screen") or {}
    w = int(width or sc.get("w") or 2880)
    h = int(height or sc.get("h") or 1800)
    sx, sy = float(w) / 1920.0, float(h) / 1080.0
    x0, y0, x1, y1 = _S._BASE_FIELD
    field = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
    inset = max(4, int(round(8 * sy)))
    x = int(round((field[0] + field[2]) / 2.0))
    y = min(h - 1, field[3] - inset)
    y = max(field[1], y)
    return (x, y)


def closest_obstacle_center(cfg):
    """Click-off spot: an obstacle cell in the center band, as far from every slot as the map allows.

    The search tries 8x, then 7x, then 6x, then 5x, then 4x, then 3x the normal tower radius.
    None when 3x still finds no cell. The caller then uses the bottom-center of the game area."""
    got = _union_clickoff_grids(cfg)
    if not got:
        return None
    (land, water, xs, ys, hud, _sx, _sy), w, h = got
    center = ((float(xs[0]) + float(xs[-1])) / 2.0, (float(ys[0]) + float(ys[-1])) / 2.0)
    blockers = _clickoff_blockers(cfg, land, water, xs, ys)
    band = clickoff_x_band(cfg, w)
    radius = normal_tower_radius(cfg, w, h)
    for mult in CLICKOFF_MULTIPLIERS:
        clear = mult * radius
        pt = obstacle_click_from_grids(land, water, xs, ys, hud, center, blockers, clear, band)
        if pt:
            log.info("click-off search: %dx normal tower radius (%d px) -> %s", mult, clear, pt)
            return pt
        log.info("click-off search: %dx normal tower radius (%d px) found no center-band click", mult, clear)
    return None


def clickoff_spot(cfg, width=None, height=None):
    """The click that closes a tower panel: 8x, 7x, 6x, 5x, 4x, 3x, then the bottom-center fallback."""
    pt = closest_obstacle_center(cfg)
    if pt:
        return pt
    w, h = _live_screen(cfg, width, height)
    if w < 100 or h < 100:
        w, h = 2880, 1800
    pt = bottom_center_clickoff(cfg, w, h)
    log.info("click-off search: 3x found no center-band click, using bottom center %s", pt)
    return pt


# ------------------------------------------------------------------------------------ input
class FailSafeException(Exception):
    """Raised when the cursor is parked in the top-left corner (the manual kill switch)."""


NEVER_KEYS = ("esc", "escape")       # the bot clicks instead: the Claude app reads a synthetic Escape as the user's stop


def refuse_escape(k):
    if str(k).strip().lower() in NEVER_KEYS:
        raise GameStateError("the bot never presses Escape - click the on-screen button instead (settings cog, back arrow)")


class Inputs:
    def __init__(self):
        import pydirectinput as pdi
        pdi.PAUSE = 0.02
        # pydirectinput's own failsafe fires on EVERY screen corner (the window minimize / close
        # buttons live in the top-right one), so it is replaced by our own top-left-only check.
        pdi.FAILSAFE = False
        self.p = pdi

    def _failsafe(self):
        try:
            pos = tuple(self.p.position())
        except Exception:
            return
        if pos == (0, 0):  # fling the mouse into the TOP-LEFT corner to kill the bot
            raise FailSafeException("cursor is in the top-left corner")

    def move(self, x, y):
        self._failsafe()
        self.p.moveTo(int(x), int(y))

    def click(self, x=None, y=None, button="left"):
        self._failsafe()
        if x is not None:
            self.move(x, y)
            time.sleep(0.08)
        self.p.mouseDown(button=button)
        time.sleep(0.04)
        self.p.mouseUp(button=button)

    def key(self, k, hold=0.05):
        refuse_escape(k)
        self._failsafe()
        down = self.p.keyDown(k)
        time.sleep(hold)
        up = self.p.keyUp(k)
        return bool(down and up)


# ------------------------------------------------------------------------------------ anchors
class Anchor:
    """A small reference picture that should appear (almost) where it was recorded."""

    def __init__(self, name, rect, template, threshold=0.8, pad=14):
        self.name, self.rect, self.template, self.threshold, self.pad = name, tuple(rect), template, threshold, pad

    def score(self, frame):
        x, y, w, h = self.rect
        H, W = frame.shape[:2]
        x0, y0 = max(0, x - self.pad), max(0, y - self.pad)
        x1, y1 = min(W, x + w + self.pad), min(H, y + h + self.pad)
        win = frame[y0:y1, x0:x1]
        th, tw = self.template.shape[:2]
        if win.shape[0] < th or win.shape[1] < tw:
            return 0.0
        res = cv2.matchTemplate(win, self.template, cv2.TM_CCOEFF_NORMED)
        return float(np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0).max())

    def matches(self, frame):
        return self.score(frame) >= self.threshold


def load_anchors(cfg, calib_dir):
    out = {}
    for name, spec in cfg.get("anchors", {}).items():
        path = os.path.join(calib_dir, spec["file"])
        img = cv2.imread(path)
        if img is None:
            log.warning("anchor '%s': template image %s missing - re-run calibrate.py", name, path)
            continue
        out[name] = Anchor(name, spec["rect"], img, spec.get("threshold", 0.8), spec.get("pad", 14))
    return out


# ------------------------------------------------------------------------------------ OCR
class OCR:
    def __init__(self, ocfg):
        self.threshold = ocfg.get("threshold", 190)
        self.scale = ocfg.get("scale", 3)
        self.backend = None
        want = ocfg.get("backend", "auto")
        errors = []
        if want in ("auto", "rapidocr"):
            try:
                from rapidocr_onnxruntime import RapidOCR
                self.engine = RapidOCR()
                self.backend = "rapidocr"
            except Exception as e:
                errors.append(f"rapidocr: {e}")
        if self.backend is None and want in ("auto", "tesseract"):
            try:
                import pytesseract
                pytesseract.get_tesseract_version()
                self.pt = pytesseract
                self.backend = "tesseract"
            except Exception as e:
                errors.append(f"tesseract: {e}")
        if self.backend is None:
            raise RuntimeError("No OCR backend available. Run: pip install rapidocr-onnxruntime   (" + "; ".join(errors) + ")")

    def variants(self, img):
        """Two binarisations of a HUD crop (fixed threshold for bright outlined text, and Otsu)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        _, t1 = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY_INV)      # bright text -> black on white
        _, t2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return [cv2.copyMakeBorder(v, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255) for v in (t1, t2)]

    def text(self, img):
        if self.backend == "rapidocr":
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            try:
                # the crop is already a single line of text, so skip the (slow, edge-clipping) detector
                res, _ = self.engine.text_recognizer([bgr])
                return str(res[0][0]) if res else ""
            except Exception:  # other rapidocr versions: use the full pipeline
                res, _ = self.engine(bgr)
                return " ".join(r[1] for r in res) if res else ""
        return self.pt.image_to_string(img, config="--psm 7 -c tessedit_char_whitelist=0123456789/$,")


# ------------------------------------------------------------------------------------ the game
def interpret_targeting(texts):
    """Pick a targeting word out of OCR lines. None when none of the known words is there."""
    blob = " ".join(str(t or "") for t in texts).upper()
    blob = blob.replace("GIRST", "FIRST").replace("FlRST", "FIRST").replace("1AST", "LAST")
    # LAST often loses its L on the sniper panel: the crop reads 'AST'.
    if "LAST" not in blob:
        blob = blob.replace("AST", "LAST")
    blob = blob.replace("FURST", "FIRST").replace("GARST", "FIRST")
    # CLOSE is the word this OCR misses most often: the O comes back as 0, and the C as G or O.
    for bad, good in (("C0SE", "CLOSE"), ("CL0SE", "CLOSE"), ("CLO5E", "CLOSE"), ("GLOSE", "CLOSE"),
                      ("CLO5F", "CLOSE"), ("C1OSE", "CLOSE")):
        blob = blob.replace(bad, good)
    # A tight crop still drops the I: 'FRST', 'GRST'. Only then, so FIRST already in the blob is left alone.
    if "FIRST" not in blob:
        blob = blob.replace("FRST", "FIRST").replace("GRST", "FIRST").replace("ERST", "FIRST")
    found = [word for word in Game._TARGET_WORDS if word in blob]
    if not found:
        return None
    found.sort(key=len, reverse=True)
    return found[0].title()


def _pip_kind(patch):
    """'G' for an owned green pip, 'B' for an empty brown pip, else None."""
    if patch is None or patch.size == 0 or patch.ndim != 3:
        return None
    b = patch[..., 0].astype(np.int16)
    g = patch[..., 1].astype(np.int16)
    r = patch[..., 2].astype(np.int16)
    green = float(((g >= 180) & (b <= 50) & (g > r + 15)).mean())
    brown = float(((r >= 90) & (r <= 150) & (g >= 50) & (g <= 100) & (b <= 70) & (r > g + 15)).mean())
    if green >= 0.22:
        return "G"
    if brown >= 0.22:
        return "B"
    return None


def tiers_from_frame(frame, cfg, side=None):
    """Owned upgrade tiers from one panel frame: [path0, path1, path2], each 0-5, or None.

    The five pips sit in a column on the left of the upgrade panel and fill from the bottom.
    Geometry is measured on a 1920x1080 panel and scaled with the live frame.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    h, w = frame.shape[:2]
    pc = (cfg or {}).get("pops") or {}
    uc = (cfg or {}).get("upgrade_prices") or {}
    rows = list(uc.get("rows") or [537, 687, 836])
    if len(rows) < 3:
        return None
    if side not in ("left", "right"):
        side = None
        y0b = int(pc.get("bar_y", 56))
        y1b = y0b + int(pc.get("bar_h", 44))
        best, chosen = 0.0, None
        tan = np.array((94, 153, 192), dtype=int)
        for name in ("left", "right"):
            cx = int(pc.get(name + "_cx", 0) or 0)
            if cx <= 0:
                continue
            half = max(8, int(round(140 * w / 1920.0)))
            patch = frame[max(0, y0b): min(h, y1b), max(0, cx - half): min(w, cx + half)]
            if patch.size == 0:
                continue
            b, g, r = patch[..., 0].astype(int), patch[..., 1].astype(int), patch[..., 2].astype(int)
            purple = float(((b - g > 35) & (r - g > 20)).mean())
            tan_frac = float((np.abs(patch.astype(int) - tan).max(axis=2) <= 18).mean())
            frac = max(purple, 0.6 * tan_frac)
            if frac > best:
                best, chosen = frac, name
        if chosen is None or best < 0.15:
            return None
        side = chosen
    cx = int(pc.get(side + "_cx", 0) or 0)
    if cx <= 0:
        return None
    sx, sy = w / 1920.0, h / 1080.0
    guess = int(round(cx - 166 * sx))
    half = max(3, int(round(6 * (sx + sy) / 2.0)))
    spacing = 24.5 * sy
    bottom_off = 3.0 * sy
    span = max(4, int(round(14 * sx)))

    def read_at(px):
        tiers, known = [], 0
        for py in rows[:3]:
            kinds = []
            bottom = float(py) + bottom_off
            for i in range(5):
                cy = int(round(bottom - i * spacing))
                patch = frame[max(0, cy - half): min(h, cy + half + 1),
                              max(0, px - half): min(w, px + half + 1)]
                kinds.append(_pip_kind(patch))
            if any(k is None for k in kinds):
                return None, 0
            known += 5
            # Pips fill from the bottom. A green pip above a brown one is a misread.
            tier = 0
            for k in kinds:
                if k == "G":
                    tier += 1
                else:
                    break
            if any(k == "G" for k in kinds[tier:]):
                return None, 0
            tiers.append(tier)
        return tiers, known

    best, best_score = None, -1
    for px in range(max(half, guess - span), min(w - half, guess + span) + 1):
        got, score = read_at(px)
        if got is not None and score > best_score:
            best, best_score = got, score
    return best


def targeting_from_frame(frame, cfg, ocr):
    """Read the targeting word from a full-screen frame. The panel may sit on the left or the right.

    The word sits under the tower portrait. On a 2880x1800 capture it is about 34% to 39% of the
    way down the screen, centered on the panel (pops.left_cx / right_cx).
    """
    if frame is None or ocr is None:
        return None
    pc = (cfg or {}).get("pops") or {}
    # Reuse the panel-side test without constructing a Game: purple or tan title bar.
    y0b, y1b = int(pc.get("bar_y", 56)), int(pc.get("bar_y", 56)) + int(pc.get("bar_h", 44))
    best, side = 0.0, None
    tan = np.array((94, 153, 192), dtype=int)
    H, W = frame.shape[:2]
    for name in ("left", "right"):
        cx = int(pc.get(name + "_cx", 0))
        if cx <= 0:
            continue
        half = _live_px(cfg, 140, "x")
        patch = frame[max(0, y0b): min(H, y1b), max(0, cx - half): min(W, cx + half)]
        if patch.size == 0:
            continue
        b, g, r = patch[..., 0].astype(int), patch[..., 1].astype(int), patch[..., 2].astype(int)
        purple = float(((b - g > 35) & (r - g > 20)).mean())
        tan_frac = float((np.abs(patch.astype(int) - tan).max(axis=2) <= 18).mean())
        frac = max(purple, 0.6 * tan_frac)
        if frac > best:
            best, side = frac, name
    if side is None or best < 0.15:
        return None
    cx = int(pc[side + "_cx"])
    spec = pc.get("targeting") or {}
    half = int(spec.get("half_w", max(110, int(W * 0.05))))
    # The word sits just under the portrait. A tall crop also takes in the portrait feet and the first
    # upgrade button: CLOSE then reads as 'c0se', and a Sniper's FIRST reads as 'h?' or 'ARST'.
    # The tight band is the word itself. The taller bands stay as a fallback for a panel that sits a little high.
    bands = (
        (0.344, 0.378),
        (float(spec.get("y0_frac", 0.33)), float(spec.get("y1_frac", 0.40))),
        (0.328, 0.368),
        (0.334, 0.372),
        (0.340, 0.390),
    )
    texts = []
    for y0f, y1f in bands:
        y0, y1 = int(H * y0f), int(H * y1f)
        crop = frame[max(0, y0): min(H, y1), max(0, cx - half): min(W, cx + half)]
        if crop.size == 0:
            continue
        for variant in ocr.variants(crop):
            texts.append(ocr.text(variant))
        got = interpret_targeting(texts)
        if got:
            return got
    return None


def ability_hide_at(frame):
    """Center of the blue down-arrow that hides the ability bar, or None.

    The button sits at the bottom left and only appears once an ability is ready.
    An up-arrow means the bar is already hidden and must be left alone.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    h, w = frame.shape[:2]
    if h < 32 or w < 32:
        return None
    y0, y1 = int(h * 0.82), h
    x0, x1 = 0, max(32, int(w * 0.14))
    win = frame[y0:y1, x0:x1]
    if win.size == 0:
        return None
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (85, 80, 80), (115, 255, 255))
    best = None
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 16 or bh < 16 or bw > 90 or bh > 90:
            continue
        if abs(bw - bh) > 0.45 * max(bw, bh):
            continue
        if cv2.contourArea(contour) < 0.35 * bw * bh:
            continue
        patch = win[y:y + bh, x:x + bw]
        if patch.size == 0:
            continue
        white = patch.min(axis=2) >= 200
        if int(white.sum()) < 8:
            continue
        mid = max(1, bh // 2)
        top_white = int(white[:mid].sum())
        bot_white = int(white[mid:].sum())
        # A down arrow is wide at the top and pointed at the bottom, so more white sits in the upper half.
        if top_white <= bot_white:
            continue
        area = bw * bh
        if best is None or area > best[0]:
            best = (area, int(x0 + x + bw / 2), int(y0 + y + bh / 2))
    if best is None:
        return None
    return best[1], best[2]


# The title bar is about 670 px wide on this screen. A 150 px half-crop cuts the ends off
# names such as DART MONKEY and SNIPER MONKEY.
PANEL_NAME_HALF = 330


def panel_name_texts_from_frame(frame, cfg, ocr, side=None):
    """Each OCR pass of the open panel title. Empty when the panel or the title cannot be read."""
    if frame is None or ocr is None:
        return []
    pc = (cfg or {}).get("pops") or {}
    if side not in ("left", "right"):
        side = None
        y0b = int(pc.get("bar_y", 56))
        y1b = y0b + int(pc.get("bar_h", 44))
        best, chosen = 0.0, None
        tan = np.array((94, 153, 192), dtype=int)
        H, W = frame.shape[:2]
        for name in ("left", "right"):
            cx = int(pc.get(name + "_cx", 0) or 0)
            if cx <= 0:
                continue
            half = _live_px(cfg, 140, "x")
            patch = frame[max(0, y0b): min(H, y1b), max(0, cx - half): min(W, cx + half)]
            if patch.size == 0:
                continue
            b, g, r = patch[..., 0].astype(int), patch[..., 1].astype(int), patch[..., 2].astype(int)
            purple = float(((b - g > 35) & (r - g > 20)).mean())
            tan_frac = float((np.abs(patch.astype(int) - tan).max(axis=2) <= 18).mean())
            frac = max(purple, 0.6 * tan_frac)
            if frac > best:
                best, chosen = frac, name
        if chosen is None or best < 0.15:
            return []
        side = chosen
    cx = int(pc.get(side + "_cx", 0) or 0)
    if cx <= 0:
        return []
    H, W = frame.shape[:2]
    half = _live_px(cfg, PANEL_NAME_HALF, "x")
    y0 = int(pc.get("bar_y", 56))
    y1 = y0 + int(pc.get("bar_h", 44)) + _live_px(cfg, 8, "y")
    crop = frame[max(0, y0): min(H, y1), max(0, cx - half): min(W, cx + half)]
    if crop.size == 0:
        return []
    texts = []
    for variant in ocr.variants(crop):
        text = (ocr.text(variant) or "").strip()
        if text:
            texts.append(text)
    return texts


def panel_name_from_frame(frame, cfg, ocr, side=None):
    """Tower name printed on the open info panel, or None. Each OCR pass stays separate."""
    texts = panel_name_texts_from_frame(frame, cfg, ocr, side=side)
    if not texts:
        return None
    return max(texts, key=lambda text: len(re.sub(r"[^A-Za-z]", "", text)))


def tower_name_matches(seen, want):
    """True when an OCR panel title names the tower the server asked for."""
    def norm(text):
        return re.sub(r"[^a-z]", "", str(text or "").lower())
    need = norm(want)
    if not need:
        return False
    reads = seen if isinstance(seen, (list, tuple)) else [seen]
    for item in reads:
        got = norm(item)
        if not got:
            continue
        # A one-letter scrap such as "e" is inside almost every tower name.
        if len(got) < 4 and got != need:
            continue
        if need in got or got == need:
            return True
        # The crop can still drop a letter at either end. The read has to be most of the name.
        if len(got) >= max(4, len(need) - 2) and got in need:
            return True
        stem = need.replace("monkey", "")
        if len(stem) >= 4 and stem in got:
            return True
    return False


class Game:
    def __init__(self, cfg, calib_dir="calibration", stop_check=None):
        self.cfg = cfg
        self.tm = cfg["timing"]
        self.stop_check = stop_check or (lambda: False)
        self.command_pump = None
        self.hold_check = None
        self.screen = Screen()
        adapt_cfg_to_screen(cfg, self.screen.w, self.screen.h)
        self.io = Inputs()
        self.ocr = OCR(cfg["ocr"])
        self.anchors = load_anchors(cfg, calib_dir)
        self._fit_anchors()
        self._defeat_restart = cv2.imread(os.path.join(calib_dir, "defeat_restart.png"))
        self.max_round = cfg["game"]["max_round"]
        self._check_setup()
        self.safe_pts = compute_safe_points(cfg)
        self._safe_known = placeable_cells(cfg) is not None or bool(cfg.get("slots"))    # else: no map data to pick them from
        self._obstacle_click = clickoff_spot(cfg, self.screen.w, self.screen.h)
        log.info("click-off spot: %s", self._obstacle_click)
        self.money_ocr = "ok"
        self.cash_unreadable = False
        self.cash_recovery_failed = False
        self.cash_crop_adjusted = False
        self.cash_tried = ""
        self.panel_covered_cash = False
        self.last_cash = None
        self._money_crop_orig = list((self.cfg.get("regions") or {}).get("money") or [])
        self._pop_crop_orig = dict(self.cfg.get("pops") or {})
        self._load_runtime_crops()

    def _check_setup(self):
        problems = []
        if "money" not in self.cfg["regions"]:
            problems.append("HUD region 'money' not calibrated")
        if "play_idle" not in self.anchors:
            problems.append("anchor 'play_idle' (the Play button) not calibrated")
        if not self.cfg["slots"]:
            problems.append("no tower slots recorded")
        if not self.cfg["safe_click"]:
            problems.append("no safe_click spot recorded")
        if self.screen.w <= 0 or self.screen.h <= 0:
            problems.append("the screen size could not be read")
        if problems:
            raise GameStateError("Setup incomplete: " + "; ".join(problems) + ". Run calibrate.py.")
        if "defeat" not in self.anchors and self._defeat_restart is None:
            log.warning("anchor 'defeat' not calibrated - the bot can't see that screen (strongly recommended)")

    # ---- timing / control ---------------------------------------------------------------
    def sleep(self, secs):
        end = time.time() + secs
        while True:
            if self.stop_check():
                raise UserStop()
            if self.command_pump is not None:
                self.command_pump()
            if self.hold_check is not None and self.hold_check():
                from .envbase import AutomationHeld
                raise AutomationHeld()
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(0.1, left))

    def key(self, k):
        refuse_escape(k)
        sent = self.io.key(k, self.tm["key_hold"])
        label = "pressed " + actions.key_label(k)
        actions.note(label, label)
        if sent is False:
            log.warning("key %r was not sent", k)

    def _in_never_click(self, x, y):
        for rx, ry, rw, rh in self.cfg.get("never_click") or []:
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return True
        return False

    def _fit_anchors(self):
        """Anchor pictures were captured on the calibration screen. Shrink or grow them with the live screen."""
        sx, sy = screen_scale(self.cfg)
        if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
            return
        interp = cv2.INTER_AREA if sx < 1.0 or sy < 1.0 else cv2.INTER_LINEAR
        for anchor in self.anchors.values():
            th, tw = anchor.template.shape[:2]
            nw, nh = max(1, int(round(tw * sx))), max(1, int(round(th * sy)))
            if (nw, nh) != (tw, th):
                anchor.template = cv2.resize(anchor.template, (nw, nh), interpolation=interp)
            anchor.pad = max(4, int(round(anchor.pad * (sx + sy) / 2.0)))

    def click(self, x=None, y=None, button="left"):
        # Safety net for every click: while the Defeat screen is up, nothing may touch its 'Retry Last Round' button.
        if x is not None and self._in_never_click(x, y) and self.state() == "defeat":
            raise GameStateError("refusing to click (%s, %s): that is the Defeat screen's Retry Last Round button" % (x, y))
        self.io.click(x, y, button)
        if x is not None:
            self._act_at = (int(x), int(y))
        at = getattr(self, "_act_at", None)
        kind = "right click" if button == "right" else "click"
        actions.note(kind, "click" if at is None else "(%d, %d)" % at)

    def move(self, x, y):
        self.io.move(x, y)
        self._act_at = (int(x), int(y))
        actions.note("move", "move (%d, %d)" % self._act_at)

    # ---- seeing -------------------------------------------------------------------------
    def frame(self):
        return self.screen.grab()

    def defeat_restart_at(self, frame=None):
        """Center of the yellow Restart button on the Defeat screen, or None.

        Retry Last Round adds a fourth button and slides Restart to the left, so a saved picture of the
        three-button layout does not match. The button is the square yellow one in that row. The pause
        menu's Restart is blue, and Retry Last Round is green, so neither is taken for it."""
        f = self.frame() if frame is None else frame
        H, W = f.shape[:2]
        y0, y1 = int(H * 0.60), int(H * 0.88)
        x0, x1 = int(W * 0.20), int(W * 0.78)
        win = f[y0:y1, x0:x1]
        hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (8, 90, 120), (40, 255, 255))
        min_side = int(W * 0.045)
        max_side = int(W * 0.12)
        best = None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_side or h < min_side or w > max_side or h > max_side:
                continue
            # The real button is a solid square in the bottom row. A patch of grass on a bright map
            # (Monkey Meadow) is the same yellow and nearly the same size, but it is taller than it
            # is wide, its outline is ragged, and it sits above the button row.
            if abs(w - h) > 0.12 * max(w, h):
                continue
            if cv2.contourArea(c) < 0.88 * w * h:
                continue
            cx, cy = x0 + x + w // 2, y0 + y + h // 2
            if cy < H * 0.70 or cy > H * 0.84:
                continue
            if self._in_never_click(cx, cy):
                continue
            area = w * h
            if best is None or area > best[0]:
                best = (area, int(cx), int(cy))
        if best is None:
            return None
        return best[1], best[2]

    def restart_confirm_at(self, frame=None):
        """Center of the green RESTART on 'Are you sure you wish to restart?'.

        That dialog is a yellow Cancel beside a green Restart. The pause menu's green Continue has no
        yellow button beside it, so it is not treated as this dialog."""
        f = self.frame() if frame is None else frame
        H, W = f.shape[:2]
        y0, y1 = int(H * 0.55), int(H * 0.78)
        x0, x1 = int(W * 0.25), int(W * 0.75)
        win = f[y0:y1, x0:x1]
        hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (40, 90, 90), (95, 255, 255))
        yellow = cv2.inRange(hsv, (10, 120, 140), (35, 255, 255))
        scale = screen_scale(self.cfg)[0]
        def wide_button(w, h):
            # The dialog's Cancel and Restart are wide and short. The round Restart icon on the
            # Defeat row is square, so it must not count as Cancel.
            return w >= 280 * scale and 50 * scale <= h <= 180 * scale and w > h * 1.6

        greens, yellows = [], []
        for c in cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if wide_button(w, h):
                greens.append((x, y, w, h))
        for c in cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if wide_button(w, h):
                yellows.append((x, y, w, h))
        for gx, gy, gw, gh in greens:
            gcy = gy + gh / 2.0
            for yx, yy, yw, yh in yellows:
                if yx + yw < gx + 40 * scale and abs((yy + yh / 2.0) - gcy) < 80 * scale:
                    pt = (int(x0 + gx + gw / 2), int(y0 + gy + gh / 2))
                    if not self._in_never_click(pt[0], pt[1]):
                        return pt
        return None

    def state(self, frame=None):
        f = self.frame() if frame is None else frame
        # Defeat is checked before the Play button. The greyed Play button can still sit in the corner
        # of the Defeat screen, and Retry Last Round moves the yellow Restart off its old spot.
        # The pause menu leaves the Play button on screen, and a bright map's grass can look like
        # the yellow Restart button, so the menu is recognised before either of those.
        if self.pause_restart_at(f) is not None:
            return "paused"
        if self.defeat_restart_at(f) is not None or self.restart_confirm_at(f) is not None:
            return "defeat"
        for name, label in (("defeat", "defeat"), ("victory", "victory"), ("play_idle", "idle")):
            a = self.anchors.get(name)
            if a is not None and a.matches(f):
                return label
        if is_reward_splash(f):
            return "reward"
        return "other"

    def dismiss_reward(self):
        """Full-screen reward splash (Insta Monkey!, Level up!, medal ...): any click moves on to the next screen."""
        if not getattr(self, "_reward_logged", False):
            self._reward_logged = True
            log.info("a reward splash is on screen (Insta Monkey / Level up / ...) - clicking through it")
        with actions.doing("dismiss reward"):
            self.click(self.screen.w // 2, self.screen.h // 2)
        self.sleep(1.2)

    def placing_calibrated(self):
        return "placing" in self.anchors

    def placing_visible(self, frame=None):
        """True while a tower is glued to the cursor (the red cancel-X shows above the shop)."""
        a = self.anchors.get("placing")
        if a is None:
            return None
        return a.matches(self.frame() if frame is None else frame)

    def wait_state(self, accept, timeout, poll=0.5):
        end = time.time() + timeout
        st = "other"
        while True:
            st = self.state()
            if st in accept or time.time() > end:
                return st
            if st == "reward":
                self.dismiss_reward()
                continue
            self.sleep(poll)

    MONEY_LEFT_EXT = 24      # px the money strip is moved left in the last-resort read (see _read_number)

    def _runtime_crop_path(self, name):
        return os.path.join("debug", name)

    def _load_runtime_crops(self):
        """Drop saved cash and pop crops from a previous recovery.

        A wider cash box gives the '$' more room, and OCR then reads that '$' as a leading digit.
        A recovered pop crop is used for one read only.
        """
        money_path = self._runtime_crop_path("cash_crop.json")
        try:
            if os.path.isfile(money_path):
                os.remove(money_path)
        except OSError:
            pass
        self.cash_crop_adjusted = False
        orig = getattr(self, "_money_crop_orig", None)
        if orig:
            self.cfg.setdefault("regions", {})["money"] = list(orig)
        pop_path = self._runtime_crop_path("pop_crop.json")
        try:
            if os.path.isfile(pop_path):
                os.remove(pop_path)
        except OSError:
            pass

    def _save_runtime_crop(self, name, payload):
        try:
            os.makedirs("debug", exist_ok=True)
            path = self._runtime_crop_path(name)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp, path)
        except OSError:
            pass

    def _restore_money_crop(self):
        orig = getattr(self, "_money_crop_orig", None)
        if orig:
            self.cfg.setdefault("regions", {})["money"] = list(orig)
        self.cash_crop_adjusted = False

    def _restore_pop_crop(self):
        if self._pop_crop_orig:
            pops = self.cfg.setdefault("pops", {})
            for key in ("y", "h", "half_w", "left_cx", "right_cx"):
                if key in self._pop_crop_orig:
                    pops[key] = self._pop_crop_orig[key]

    def _money_fallback_rect(self):
        """The calibrated cash box, including the '$'. Used when the digits-only crop reads nothing."""
        orig = getattr(self, "_money_crop_orig", None)
        if orig and len(orig) == 4:
            return [int(v) for v in orig]
        rect = (self.cfg.get("regions") or {}).get("money")
        if rect and len(rect) == 4:
            return [int(v) for v in rect]
        return None

    def _money_screen_size(self):
        screen = getattr(self, "screen", None)
        sw = int(getattr(screen, "w", 0) or 0)
        sh = int(getattr(screen, "h", 0) or 0)
        if sw <= 0 or sh <= 0:
            pair = (getattr(self, "cfg", {}) or {}).get("screen") or {}
            sw = int(pair.get("w") or sw or 0)
            sh = int(pair.get("h") or sh or 0)
        return sw, sh

    def _money_digits_rect(self):
        """Cash box that starts just after the '$'. y, width and height stay as calibrated."""
        fallback = self._money_fallback_rect()
        if not fallback:
            return None
        x, y, w, h = fallback
        sw, sh = self._money_screen_size()
        digits_x = x
        if sw > 0 and sh > 0:
            ref = _MONEY_DIGITS_X.get(aspect_bucket(sw, sh))
            if ref:
                digits_x = int(round(ref[1] * sw / float(ref[0])))
        # A left edge before the calibrated box would give the '$' more room, not less.
        if digits_x < x:
            digits_x = x
        if w > 8 and digits_x >= x + w - 8:
            digits_x = x
        return [digits_x, y, w, h]

    def _read_number(self, region_name, parser, tries=4, need=2, ceiling=None, votes=None, rect=None,
                     left_ext=True):
        """OCR a HUD number. Each screen capture is read through several image variants; the value
        wins once at least `need` readings agree and it leads the runner-up. None if it never settles."""
        if rect is None:
            rect = self.cfg["regions"].get(region_name)
        if rect is None:
            return None
        if region_name == "money" and rect is not None and not getattr(self, "_money_crop_pass", False):
            digits = self._money_digits_rect()
            fallback = self._money_fallback_rect()
            # Default cash reads start after the '$'. An explicit recovery rect is left as the caller set it.
            caller_rect = rect
            default = (self.cfg.get("regions") or {}).get("money")
            is_default = default is not None and list(caller_rect) == list(default)
            if is_default and digits and fallback and list(digits) != list(fallback):
                self._money_crop_pass = True
                try:
                    value = self._read_number(region_name, parser, tries=tries, need=need, ceiling=ceiling,
                                              votes=votes, rect=digits, left_ext=False)
                    if value is not None:
                        return value
                    return self._read_number(region_name, parser, tries=tries, need=need, ceiling=ceiling,
                                             votes=votes, rect=fallback, left_ext=True)
                finally:
                    self._money_crop_pass = False
        if region_name == "money":      # digits only (no $ sign); widen so 4-5 digit amounts aren't clipped
            rect = [rect[0], rect[1], min(rect[2] + _live_px(self.cfg, 120, "x"), self.screen.w - rect[0]), rect[3]]
        elif region_name == "round":
            # The counter is right-aligned: '6/100' (Impoppable, CHIMPS) or '12/60' is a character or two wider than the
            # '3/80' the box was calibrated on and its left end falls outside it (seen live: the box held only '/100').
            extra = _live_px(self.cfg, 70, "x")
            rect = [max(0, rect[0] - extra), rect[1], rect[2] + extra, rect[3]]
        seen = Counter()
        over = Counter()        # votes that were thrown away for being above the ceiling (read_money may still accept them)
        self.last_over = None
        first = Counter()       # the same votes, from the fixed-threshold variant alone (it suits the bright outlined digits)
        # Money: first the text-trimmed strip; if the readings never settle (a lone '$5' trims to a 27px sliver
        # that one binarisation reads as '3'), fall back to the untrimmed strip, which gives more context.
        # Lives: the HUD leaf just to the right of the number is inside the box, and the wide crop reads it as an
        # extra digit (186 -> 1861), which is over the ceiling so the look is thrown away. The trimmed strip stops
        # at the digits. The wide crop is not used as a fallback, because that leaf is what it would read.
        # Money, last resort (only reached when nothing above settled): the same trimmed strip, but starting MONEY_LEFT_EXT px
        # further left so the whole '$' is in the crop. A lone thin '1' ('$1') next to a sliver of the '$' trims to a 20 px
        # strip that neither OCR reads (live, round 21 of Skull Tweak: $921 - a $920 Dartling = $1, 'could not read the money
        # counter' six times and the trainer quit); with the whole '$' it reads '1' on the fixed-threshold look and '0' on Otsu,
        # and the dead-heat rule below settles it for the fixed-threshold '1'.
        if region_name == "money":
            # The left extension puts the whole '$' back in the crop. That is the fallback for a lone '$1',
            # not the digits-only read.
            extra = _live_px(self.cfg, self.MONEY_LEFT_EXT, "x") if left_ext else 0
            plan = [(True, tries, 0), (False, 2, 0)]
            if extra:
                plan.append((True, 3, extra))
        elif region_name == "lives":
            plan = [(True, tries, 0)]
        else:
            plan = [(False, tries, 0)]
        base_rect = rect
        for trim, n_tries, left_ext in plan:
            rect = base_rect
            if left_ext:
                ext = min(left_ext, int(base_rect[0]))
                rect = [base_rect[0] - ext, base_rect[1], base_rect[2] + ext, base_rect[3]]
            for _ in range(n_tries):
                img = self.screen.grab(rect)
                if trim and region_name == "money":
                    trimmed = trim_money(img, scale=cash_scale(img, self.cfg))
                    if trimmed is not None and getattr(trimmed, "shape", [0, 0])[1] >= 16:
                        img = trimmed
                elif trim and region_name == "lives":
                    img = trim_to_text(img)
                for vi, v in enumerate(self.ocr.variants(img)):
                    txt = self.ocr.text(v)
                    if votes is not None:
                        cands = votes(txt)
                    else:
                        val = parser(txt)
                        cands = [] if val is None else [(val, 1)]
                    for val, wt in cands:
                        if ceiling is not None and val > ceiling:
                            over[val] += wt
                            self._note_rejected(region_name, img, txt, val, ceiling)
                            continue
                        seen[val] += wt
                        if vi == 0:
                            first[val] += wt
                top = seen.most_common(2)
                if top and top[0][1] >= need and (len(top) == 1 or top[0][1] > top[1][1]):
                    return top[0][0]
                self.sleep(0.1)
        # A dead heat. Seen live on a clean '$45' over the sand of Middle Of The Road: the fixed-threshold variant read
        # '45' every time while Otsu read '05' / '5', so the vote tied for ever, the stage lost track of the game and
        # gave up. Settle it for the value only the fixed-threshold variant produced.
        top = seen.most_common(2)
        if len(top) == 2 and top[0][1] == top[1][1] and top[0][1] >= need:
            (a, _), (b, _) = top
            if first[a] > 0 and first[b] == 0:
                return a
            if first[b] > 0 and first[a] == 0:
                return b
        if over:
            # Nothing under the ceiling settled, but one over-ceiling value was read again and again: remember it, the
            # caller can decide whether it is real (late-game income arrives in thousands within a couple of seconds).
            val, cnt = over.most_common(1)[0]
            self.last_over = (val, cnt)
        return None

    def _note_rejected(self, name, img, txt, val, ceiling):
        """A HUD reading far above what is possible right now (e.g. a stray glyph next to the digits):
        ignore it, but keep a few crops so the cause can be inspected."""
        n = getattr(self, "_rejected", 0)
        self._rejected = n + 1
        if n < 4:
            log.warning("ignored %s reading %r -> %s (ceiling %s)", name, txt, val, ceiling)
            save_debug_image("%s_rejected_%d.png" % (name, n), img, keep_prefix="%s_rejected_" % name, keep=4)

    # ---- tower pop counter ------------------------------------------------------------------
    # Colour of the panel's title bar when it is tan (BGR). Most panels have a purple bar, but some towers' panels have a tan
    # one - and with only the purple test those towers could never be selected as far as the bot could tell: a Desperado, a
    # Dart Monkey and a Monkey Sub each ate 9-23 'did not select a tower' misses in one game, with the tower on screen selected.
    TAN_BAR = (94, 153, 192)

    def _panel_side(self, frame):
        """The tower info panel opens on the left or right of the map (opposite the tower). Find it by its title bar - purple,
        or tan for some towers. Returns 'left', 'right' or None (no panel open)."""
        pc = self.cfg["pops"]
        y0, y1 = pc["bar_y"], pc["bar_y"] + pc["bar_h"]
        best, side = 0.0, None
        tan = np.array(self.TAN_BAR, dtype=int)
        for name in ("left", "right"):
            cx = pc[name + "_cx"]
            half = _live_px(self.cfg, 140, "x")
            patch = frame[y0:y1, max(0, cx - half): cx + half].astype(int)
            if patch.size == 0:
                continue
            b, g, r = patch[..., 0], patch[..., 1], patch[..., 2]
            purple = float(((b - g > 35) & (r - g > 20)).mean())
            tan_frac = float((np.abs(patch - tan).max(axis=2) <= 18).mean())      # (bare ground is never this uniform)
            frac = max(purple, 0.6 * tan_frac)                                    # tan needs a quarter of the strip
            if frac > best:
                best, side = frac, name
        return side if best >= 0.15 else None

    @staticmethod
    def _blank_pop_icon(crop):
        """The red pop icon (plus its spiky white burst) sits left of the number. Find the red fist and paint out
        its whole column band, so only the digits stay white."""
        b, g, r = crop[..., 0].astype(int), crop[..., 1].astype(int), crop[..., 2].astype(int)
        red = (r > 170) & (g < 90) & (b < 90) & (r - g > 100)
        band = ((r > 200) & (g > 150) & (b < 130)) | ((b - g > 35) & (r - g > 20))     # gold / purple title-bar edge
        if band.any():
            band = cv2.dilate(band.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            crop = crop.copy()
            crop[band] = 0
        per_col = red.sum(axis=0)
        cols = np.where(per_col >= 2)[0]
        if cols.size == 0:
            return crop
        runs, start, prev = [], cols[0], cols[0]
        for c in cols[1:]:
            if c - prev > 3:
                runs.append((start, prev))
                start = c
            prev = c
        runs.append((start, prev))
        lo, hi = max(runs, key=lambda ab: per_col[ab[0]: ab[1] + 1].sum())     # the biggest red blob = the icon
        out = crop.copy()
        # The burst reaches past the red fist. A fixed 16 px ate the first digit on this screen: '72' became ':72'
        # and the counter never settled. Stop before a tall digit if one starts inside that margin.
        # Laptop pop digits are taller than the 1080p ones. Scale the icon margin with the crop, and keep the
        # digit test at the original 18 white pixels so a lone 0 is still recognised as a digit.
        scale = max(1.0, crop.shape[0] / 48.0)
        reach = max(16, int(round(16 * scale)))
        white = crop.min(axis=2) >= 200
        run = 0
        digit_at = None
        for c in range(hi + 1, crop.shape[1]):
            if int(white[:, c].sum()) >= 18:
                run += 1
                if run >= 4:
                    digit_at = c - 3
                    break
            else:
                run = 0
        end = hi + reach
        if digit_at is not None:
            end = min(end, max(hi + 8, digit_at - 2))
        out[:, max(0, lo - 6): min(crop.shape[1], end)] = 0
        return out

    def _pop_dx(self, tower):
        """Some panels, Bloonscrapper among them, print the pop count a little right of the usual centre."""
        if not tower:
            return 0
        pc = self.cfg.get("pops") or {}
        table = pc.get("tower_dx") or {}
        if tower in table:
            return int(table[tower])
        for spec in self.cfg.get("towers") or []:
            if spec.get("name") == tower:
                return int(spec.get("pop_dx") or 0)
        return 0

    def read_pops(self, tries=3, debug_dir=None, tower=None):
        """Pop count of the tower whose info panel is open. None if there is no panel or the digits never settle.
        A counter that reads 0 is a real reading: the icon's leftover speck used to be cropped instead of the digit,
        and the wide picture does not read as a number, so those towers were left with no pop count."""
        pc = self.cfg["pops"]
        frame = None
        side = None
        for _ in range(3):                                  # the panel slides in; give it a moment
            frame = self.frame()
            side = self._panel_side(frame)
            if side:
                break
            self.sleep(0.25)
        if side is None:
            return None
        cx = int(pc[side + "_cx"]) + self._pop_dx(tower)
        seen = Counter()
        for trim, n_tries in ((True, tries), (False, 2)):
            for i in range(n_tries):
                if i or not trim:
                    frame = self.frame()
                crop = frame[pc["y"]: pc["y"] + pc["h"], max(0, cx - pc["half_w"]): cx + pc["half_w"]]
                masked = self._blank_pop_icon(crop)
                # trim_to_text stops at the first white run. After the icon is blanked that run is often a leftover
                # speck, and the real digits sit past the gap: Silas's '101' trimmed to an 11 px sliver and read as ''.
                # The digit crop skips that speck. The raw strip is kept as well, because one binarisation of '101'
                # comes back as '0' while the other reads the number.
                pictures = []
                if trim:
                    trimmed = trim_to_text(masked)
                    if trimmed is not None and trimmed.shape[1] >= 24:
                        pictures.append(trimmed)
                    digits = pop_digit_crop(masked)
                    if digits is not None:
                        pictures.append(digits)
                else:
                    pictures.append(masked)
                    pictures.append(crop)
                if debug_dir:
                    tag = ("trim" if trim else "full") + str(i)
                    save_debug_image("pops_%s_crop.png" % tag, crop, keep_prefix="pops_", keep=4)
                    save_debug_image("pops_%s_in.png" % tag, pictures[0] if pictures else masked, keep_prefix="pops_", keep=4)
                for img in pictures:
                    for v in self.ocr.variants(img):
                        txt = self.ocr.text(v)
                        if debug_dir:
                            log.info("pops OCR (%s%d): %r", "trim" if trim else "full", i, txt)
                        for val, wt in money_votes(txt):
                            seen[val] += wt
                        # '$101' and ':101' are the same count. money_votes already keeps the digits.
                        n = parse_int(txt)
                        if n is not None and not any(val == n for val, _wt in money_votes(txt)):
                            seen[n] += 1
                top = seen.most_common(2)
                if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
                    return top[0][0]
                if not trim and lone_pop_zero(self.ocr, masked):
                    return 0
                self.sleep(0.1)
        recovered = self._recover_pop_crop(tower=tower, debug_dir=debug_dir)
        if recovered is not None:
            return recovered
        return None

    def _recover_pop_crop(self, tower=None, debug_dir=None):
        """A slightly shifted and wider pop crop. Keep it only when the count is stable."""
        pc = self.cfg.get("pops") or {}
        orig = dict(self._pop_crop_orig or pc)
        frame = self.frame()
        side = self._panel_side(frame)
        if side is None:
            return None
        dx = _live_px(self.cfg, 8, "x")
        dy = _live_px(self.cfg, 4, "y")
        wide = _live_px(self.cfg, 20, "x")
        trials = (
            {"half_w": int(orig.get("half_w") or pc.get("half_w") or 0) + wide},
            {"y": max(0, int(orig.get("y") or 0) - dy)},
            {"y": int(orig.get("y") or 0) + dy},
            {side + "_cx": int(orig.get(side + "_cx") or pc.get(side + "_cx") or 0) - dx},
            {side + "_cx": int(orig.get(side + "_cx") or pc.get(side + "_cx") or 0) + dx},
        )
        for change in trials:
            pops = self.cfg.setdefault("pops", {})
            pops.update(change)
            got = self._read_pops_once(tower=tower, debug_dir=debug_dir)
            if got is not None:
                # The recovered crop is for this one read. Saving it made later games keep a shifted box.
                self._restore_pop_crop()
                log.info("pop count recovered with an adjusted crop: %s", got)
                return got
            self._restore_pop_crop()
        self._restore_pop_crop()
        return None

    def _read_pops_once(self, tower=None, debug_dir=None):
        pc = self.cfg["pops"]
        frame = self.frame()
        side = self._panel_side(frame)
        if side is None:
            return None
        cx = int(pc[side + "_cx"]) + self._pop_dx(tower)
        crop = frame[pc["y"]: pc["y"] + pc["h"], max(0, cx - pc["half_w"]): cx + pc["half_w"]]
        masked = self._blank_pop_icon(crop)
        seen = Counter()
        pictures = [masked, crop]
        digits = pop_digit_crop(masked)
        if digits is not None:
            pictures.append(digits)
        if debug_dir:
            save_debug_image("pops_recover_crop.png", crop, keep_prefix="pops_", keep=4)
        for img in pictures:
            for v in self.ocr.variants(img):
                txt = self.ocr.text(v)
                for val, wt in money_votes(txt):
                    seen[val] += wt
                n = parse_int(txt)
                if n is not None and not any(val == n for val, _wt in money_votes(txt)):
                    seen[n] += 1
        top = seen.most_common(2)
        if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
            return top[0][0]
        return None

    # Words the targeting button can show. The four ordinary ones are what Tab cycles.
    # The others are read so a Pursuit / Locked tower is not mistaken for a failed read.
    _TARGET_WORDS = ("FIRST", "LAST", "CLOSE", "STRONG", "PURSUIT", "LOCKED", "FOLLOW", "PATROL", "ELITE", "CAMO")

    def read_targeting(self):
        """The targeting word on the open tower panel, or None when it cannot be read."""
        frame = self.frame()
        return targeting_from_frame(frame, self.cfg, self.ocr)

    def read_panel_name(self):
        """OCR passes of the tower name on the open info panel, or None."""
        frame = self.frame()
        side = self._panel_side(frame)
        if side is None:
            return None
        texts = panel_name_texts_from_frame(frame, self.cfg, self.ocr, side=side)
        return texts or None

    def ability_hide_button(self, frame=None):
        """Click point of the blue down-arrow that hides abilities, or None."""
        try:
            shot = self.frame() if frame is None else frame
        except Exception:
            return None
        return ability_hide_at(shot)

    def read_upgrade_prices(self, want=None, tries=3):
        """Prices printed on the three upgrade buttons of the open tower panel: {path index: price}. A path with no price on
        it (locked, closed, needs water, maxed) is simply missing. A price counts once two looks agree and none disagrees.
        `want` = the paths that matter (stops early once they are settled, the others are read on the way)."""
        uc = self.cfg.get("upgrade_prices") or {}
        rows = uc.get("rows", [537, 687, 836])
        dx, hw, hh = uc.get("dx", 108), uc.get("half_w", 64), uc.get("half_h", 20)
        pc = self.cfg["pops"]
        seen = [Counter() for _ in rows]

        def settled(i):
            top = seen[i].most_common(2)
            return bool(top) and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1])

        for n in range(tries):
            frame = self.frame()
            side = self._panel_side(frame)
            if side is None:
                self.sleep(0.2)
                continue
            cx = pc[side + "_cx"] + dx
            for i, py in enumerate(rows):
                crop = frame[max(0, py - hh): py + hh, max(0, cx - hw): cx + hw]
                for img in price_digits_images(crop):
                    v = price_from_text(self.ocr.text(img))
                    if v:
                        seen[i][v] += 1
            targets = [i for i in range(len(rows)) if want is None or i in want]
            if n >= 1 and all(settled(i) for i in targets) and (n >= 2 or all(settled(i) or not seen[i] for i in range(len(rows)))):
                break
            self.sleep(0.12)
        return {i: seen[i].most_common(1)[0][0] for i in range(len(rows)) if settled(i)}

    def read_upgrade_tiers(self, tries=3):
        """Owned tiers [path0, path1, path2] from the five pips on the open tower panel, or None.

        Each path fills from the bottom: a green pip is owned, a brown pip is not. Two looks must agree."""
        seen = []
        for n in range(tries):
            frame = self.frame()
            side = self._panel_side(frame)
            got = tiers_from_frame(frame, self.cfg, side) if side else None
            if got is not None:
                seen.append(tuple(got))
                if seen.count(tuple(got)) >= 2:
                    return list(got)
            if n + 1 < tries:
                self.sleep(0.12)
        if not seen:
            return None
        top = Counter(seen).most_common(1)[0]
        return list(top[0]) if top[1] >= 2 or len(seen) == 1 else None

    def dump_money(self, tag, limit=40):
        """Debug aid: log the money strip for the first few actions. One picture is kept and overwritten."""
        n = getattr(self, "_dumped", 0)
        rect = self.cfg["regions"].get("money")
        if n >= limit or not rect:
            return
        self._dumped = n + 1
        rect = [rect[0], rect[1], min(rect[2] + _live_px(self.cfg, 120, "x"), self.screen.w - rect[0]), rect[3]]
        img = self.screen.grab(rect)
        texts = [self.ocr.text(v) for v in self.ocr.variants(trim_money(img, scale=cash_scale(img, self.cfg)))]
        if n == 0:
            save_debug_image("money_strip.png", img)
            save_debug_image("money_strip.png", img, keep_prefix="after_", keep=0)
        log.info("money strip %s -> %s", tag, texts)

    def _money_agrees(self, value, recent=None):
        if value is None:
            return False
        try:
            value = int(value)
        except (TypeError, ValueError):
            return False
        if value < 0 or value > 500000:
            return False
        if recent is None:
            recent = getattr(self, "last_cash", None)
        if recent is None:
            return True
        try:
            recent = int(recent)
        except (TypeError, ValueError):
            return True
        # A clipped crop can turn $512 into $5. A purchase can also leave $1-$9, which is a real balance
        # when the cleaned crop holds one digit.
        if recent >= 100 and 0 < value < 10 and str(int(recent)).startswith(str(int(value))):
            crop = getattr(self, "_last_cash_crop", None)
            if crop is None or not cash_crop_has_one_digit(crop, scale=cash_scale(crop, self.cfg)):
                return False
        if recent > 0 and value > max(recent * 8, recent + LARGE_CASH_RISE):
            return False
        return True

    def _adjusted_money_rects(self):
        orig = list(getattr(self, "_money_crop_orig", None) or (self.cfg.get("regions") or {}).get("money") or [])
        if len(orig) != 4:
            return []
        screen = getattr(self, "screen", None)
        sw = int(getattr(screen, "w", 0) or 0)
        sh = int(getattr(screen, "h", 0) or 0)
        if sw <= 0 or sh <= 0:
            return []
        dx = _live_px(self.cfg, 6, "x")
        dy = _live_px(self.cfg, 4, "y")
        wide = _live_px(self.cfg, 16, "x")
        tall = _live_px(self.cfg, 8, "y")
        x, y, w, h = [int(v) for v in orig]
        shifts = ((-dx, 0), (dx, 0), (0, -dy), (0, dy), (-dx, -dy), (dx, dy), (0, 0))
        out = []
        for sx, sy in shifts:
            nx = max(0, x + sx - wide // 2)
            ny = max(0, y + sy - tall // 2)
            nw = min(sw - nx, w + wide)
            nh = min(sh - ny, h + tall)
            if nw > 8 and nh > 8:
                out.append([nx, ny, nw, nh])
        return out

    def _close_panel_for_cash(self):
        covered = False
        try:
            covered = self.panel_open() is not None
        except Exception:
            covered = False
        if covered:
            self.panel_covered_cash = True
            try:
                self.ensure_closed()
            except Exception:
                pass
        try:
            still = self.panel_open() is not None
        except Exception:
            still = False
        return not still

    def _cash_scale(self):
        return cash_scale(cfg=self.cfg)

    def _read_money_clean(self, ceiling=None, rect=None, tries=3):
        """Read cash from the crop with the banana painted out. This is the first look."""
        if rect is None:
            rect = (self.cfg.get("regions") or {}).get("money")
        if rect is None:
            return None
        seen = Counter()
        scale = self._cash_scale()
        for _ in range(tries):
            img = self.screen.grab(rect)
            self._last_cash_crop = img
            raw_texts = [self.ocr.text(v) for v in self.ocr.variants(img)]
            cut = cash_without_banana(img, scale=scale)
            cut_texts = [self.ocr.text(v) for v in self.ocr.variants(cut)]
            raw_votes = cash_votes_from_texts(raw_texts)
            cut_votes = cash_votes_from_texts(cut_texts)
            raw_top = Counter(v for v, _wt in raw_votes).most_common(1)
            cut_top = Counter(v for v, _wt in cut_votes).most_common(1)
            chosen = cut_votes
            if cut_top and raw_top:
                cut_val, raw_val = int(cut_top[0][0]), int(raw_top[0][0])
                # The banana shine is an extra digit on the raw crop. Keep the cut reading then.
                if not (len(str(raw_val)) == len(str(cut_val)) + 1 and str(raw_val).startswith(str(cut_val))):
                    if len(cut_votes) < 2 and len(raw_votes) >= 2:
                        chosen = raw_votes
            elif not cut_top and raw_top:
                chosen = raw_votes
            for val, wt in chosen:
                if ceiling is not None and val > ceiling:
                    continue
                seen[val] += wt
            top = seen.most_common(2)
            if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
                return top[0][0]
            self.sleep(0.1)
        return None

    def _read_money_plain(self, ceiling=None, rect=None, tries=4):
        kept_over = getattr(self, "last_over", None)
        value = self._read_money_clean(ceiling=ceiling, rect=rect, tries=max(2, tries - 1))
        if value is None:
            value = self._read_number("money", parse_int, tries=tries, ceiling=ceiling, votes=money_votes, rect=rect)
        if value is None and getattr(self, "last_over", None) is None and kept_over is not None:
            self.last_over = kept_over
        return value

    def read_cash_digits(self, tries=3, ceiling=None):
        """A fresh cash read from the digits-only crop. Used to confirm a suspect jump."""
        rect = self._money_digits_rect()
        if rect is None:
            return None
        return self._read_number("money", parse_int, tries=tries, need=2, ceiling=ceiling,
                                 votes=money_votes, rect=rect, left_ext=False)

    def _stable_over_ceiling(self):
        over = getattr(self, "last_over", None)
        return bool(over and over[0] is not None and int(over[1] or 0) >= 2)

    def _accept_cash(self, value, recovered=False, tried=""):
        trusted = self._confirm_cash_value(value)
        if trusted is None:
            trusted = value
        if int(trusted) != int(value):
            recovered = False
            tried = ""
        self.money_ocr = "recovered" if recovered else "ok"
        self.cash_unreadable = False
        self.cash_recovery_failed = False
        self.last_cash = int(trusted)
        self.cash_tried = tried if recovered else ""
        self._pause_cash_used = False
        return int(trusted)

    def _try_cash_crops(self, ceiling=None, recent=None, keep_adjusted=True):
        """Close the panel, read the normal crop, then try a wider crop. Restore the original if the wider crop fails."""
        closed = self._close_panel_for_cash()
        if not closed:
            log.warning("upgrade panel still open before the cash read")
        value = self._read_money_plain(ceiling=ceiling)
        if value is not None and self._money_agrees(value, recent):
            return int(value), False
        if self._stable_over_ceiling():
            # The digits were read. They are only above this caller's ceiling, so the HUD is not covered.
            return None, False
        kept = None
        for rect in self._adjusted_money_rects():
            got = self._read_money_plain(ceiling=ceiling, rect=rect, tries=2)
            if got is not None and self._money_agrees(got, recent):
                kept = (rect, int(got))
                break
            if self._stable_over_ceiling():
                break
        if kept is not None:
            rect, got = kept
            # A wider crop can recover one failed read. It is not kept: the extra left edge gives the '$'
            # more room, and a saved box would be reused on every later start.
            self._restore_money_crop()
            log.info("cash recovered with an adjusted crop: $%d", got)
            return got, True
        self._restore_money_crop()
        return None, False

    def _pause_cash_allowed(self):
        """Settings is a last resort. One open is enough until a cash read succeeds again."""
        return not bool(getattr(self, "_pause_cash_used", False))

    def recover_cash(self, required=True, ceiling=None, recent=None, allow_pause=True):
        """One cash-recovery path. A covered HUD is a temporary screen problem, not a lost game."""
        tried = []
        self.cash_tried = ""
        if not hasattr(self, "money_ocr"):
            self.money_ocr = "ok"
        if not hasattr(self, "cash_unreadable"):
            self.cash_unreadable = False
        if not hasattr(self, "cash_recovery_failed"):
            self.cash_recovery_failed = False
        if not hasattr(self, "cash_crop_adjusted"):
            self.cash_crop_adjusted = False
        if not hasattr(self, "last_cash"):
            self.last_cash = None
        if not hasattr(self, "_money_crop_orig"):
            self._money_crop_orig = list((self.cfg.get("regions") or {}).get("money") or [])
        tried.append("closing the upgrade panel")
        tried.append("widening the crop")
        value, adjusted = self._try_cash_crops(ceiling=ceiling, recent=recent)
        if value is not None:
            return self._accept_cash(value, recovered=adjusted, tried=", ".join(tried) if adjusted else "")
        if self._stable_over_ceiling():
            self.cash_tried = ""
            return None
        if required and allow_pause and self._pause_cash_allowed():
            tried.append("opening and closing the pause menu")
            self._pause_cash_used = True
            self._pause_cash_at = time.time()
            try:
                self._cash_via_pause(ceiling=ceiling, recent=recent)
            except Exception as exc:
                log.warning("pause-menu cash recovery failed (%s)", exc)
            tried.append("retrying the panel close and cash crops")
            value, adjusted = self._try_cash_crops(ceiling=ceiling, recent=recent)
            if value is not None:
                return self._accept_cash(value, recovered=True, tried=", ".join(tried))
            if self._stable_over_ceiling():
                self.cash_tried = ", ".join(tried)
                return None
        elif required:
            tried.append("retrying the panel close and cash crops")
            value, adjusted = self._try_cash_crops(ceiling=ceiling, recent=recent)
            if value is not None:
                return self._accept_cash(value, recovered=True, tried=", ".join(tried))
            if self._stable_over_ceiling():
                self.cash_tried = ", ".join(tried)
                return None
        self.cash_tried = ", ".join(tried)
        if required:
            self.money_ocr = "unreadable"
            self.cash_unreadable = True
            self.cash_recovery_failed = True
            self._write_cash_debug()
        return None

    def _cash_via_pause(self, ceiling=None, recent=None):
        before = None
        try:
            before = self.state()
        except Exception:
            before = None
        opened = False
        try:
            opened = self.open_pause()
        except Exception as exc:
            log.warning("could not open the pause menu for a cash recovery (%s)", exc)
            opened = False
        if not opened:
            log.warning("pause menu did not open during cash recovery (state was %r)", before)
        try:
            paused = self.state() == "paused"
        except Exception:
            paused = False
        if opened and not paused:
            log.warning("settings click did not leave the game on the pause menu")
        if not paused:
            return None
        closed = False
        try:
            closed = bool(self.dismiss_pause())
        except Exception as exc:
            log.warning("could not close the pause menu after cash recovery (%s)", exc)
            closed = False
        if not closed:
            try:
                closed = bool(self.dismiss_pause())
            except Exception:
                closed = False
        try:
            after = self.state()
        except Exception:
            after = None
        if after == "paused":
            log.warning("Continue did not return to the playing field")
            return None
        if after not in ("idle", "other", "defeat", "victory", None):
            log.warning("after Continue the game state is %r, not the playing field", after)
        return True

    def _write_cash_debug(self):
        n = getattr(self, "_failed", 0)
        self._failed = n + 1
        if n >= 4:
            return
        try:
            rect = self.cfg["regions"]["money"]
            rect = [rect[0], rect[1], min(rect[2] + _live_px(self.cfg, 120, "x"), self.screen.w - rect[0]), rect[3]]
            save_debug_image("money_unreadable_%d.png" % n, self.screen.grab(rect), keep_prefix="money_unreadable_", keep=4)
            save_debug_image("money_unreadable_%d_full.png" % n, self.frame(), keep_prefix="money_unreadable_", keep=4)
        except Exception:
            pass

    def read_money(self, ceiling=None, allow_pause=True):
        v = self.recover_cash(required=True, ceiling=ceiling, recent=getattr(self, "last_cash", None),
                              allow_pause=allow_pause)
        if v is None:
            err = GameStateError("could not read the money counter (check the 'money' region with diagnose.py)")
            err.over = getattr(self, "last_over", None)      # (value, votes) of a stable reading above the ceiling, if any
            raise err
        return v

    def read_lives(self, default=None):
        # No mode has more than ~225 lives. A glowing heart (the '+25' bonus-lives badge, seen on Deflation) bleeds into the
        # left edge of the box and one binarisation then reads '1200' for '200': the two readings tied and the read failed.
        v = self._read_number("lives", parse_int, tries=4, ceiling=500)
        return default if v is None else v

    def read_round(self, tries=4):
        return self._read_number("round", lambda t: parse_round(t, self.max_round), tries=tries)

    def read_round_range(self):
        """The HUD round counter reads 'first/last' at the start of a game ('3/80', '6/100', '31/40'): (3, 80) etc."""
        def parse(t):
            m = re.search(r"(\d+)\s*[/\\]\s*(\d+)", t or "")
            return (int(m.group(1)), int(m.group(2))) if m else None
        return self._read_number("round", parse, tries=4)

    def _cash_needs_confirm(self, value, recent=None):
        if recent is None:
            recent = getattr(self, "last_cash", None)
        if recent is None or value is None:
            return False
        return cash_jump_suspect(recent, value)

    def _confirm_cash_value(self, value, recent=None):
        """Keep `value` only when a new digits-only screenshot agrees. Otherwise keep the last trusted cash."""
        if recent is None:
            recent = getattr(self, "last_cash", None)
        if not self._cash_needs_confirm(value, recent):
            return value
        confirm = None
        try:
            confirm = self.read_cash_digits()
        except Exception:
            confirm = None
        if confirm is not None and cash_reads_agree(confirm, value):
            return int(value)
        log.info("cash look $%s was not confirmed by a digits-only read (%s) - keeping $%s",
                 value, confirm, recent)
        return None if recent is None else int(recent)

    def peek_money(self):
        """A quick look at the cash counter. None if two readings do not agree. Nothing is written to disk."""
        # Two looks must agree. One look of '$186' beside the banana came back as 1867, and that single
        # vote became the bank the next upgrade was judged against.
        closed = self._close_panel_for_cash()
        if not closed:
            log.warning("upgrade panel still open before the cash peek")
        value = self._read_number("money", parse_int, tries=3, need=2, votes=money_votes)
        if value is not None:
            trusted = self._confirm_cash_value(value)
            if trusted is None:
                return None
            # A rejected jump keeps the last trusted figure. Do not store the unconfirmed look.
            if int(trusted) != int(value):
                return int(trusted)
            self.last_cash = int(trusted)
            if getattr(self, "money_ocr", "ok") == "unreadable":
                self.money_ocr = "ok"
            return int(trusted)
        # A miss stays a miss. The round loop peeks about once a second, and a full crop recovery there
        # stalls the field read for several seconds.
        return None

    def peek_hud(self):
        """One quick look at cash, lives and the round. A miss is None; nothing is written to disk."""
        return {
            "money": self.peek_money(),
            "lives": self._read_number("lives", parse_int, tries=2, need=1, ceiling=500),
            "round": self._read_number("round", lambda t: parse_round(t, max(self.max_round, 140)), tries=2, need=1),
        }

    def review_continue_at(self, frame=None):
        """Center of the blue Continue button on the Review Map screen.

        The word under the magnifying glass is part of the picture but not the button, so the click goes
        on the blue icon itself."""
        f = self.frame() if frame is None else frame
        H, W = f.shape[:2]
        y0, x0 = int(H * 0.75), int(W * 0.78)
        win = f[y0:, x0:]
        hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (90, 180, 160), (120, 255, 255))
        best = None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w < 50 or h < 50 or w > 260 or h > 260:
                continue
            if abs(w - h) > 0.45 * max(w, h):
                continue
            if cv2.contourArea(c) < 0.35 * w * h:
                continue
            area = w * h
            if best is None or area > best[0]:
                best = (area, int(x0 + x + w / 2), int(y0 + y + h / 2))
        if best is None:
            return None
        return best[1], best[2]

    # ---- acting -------------------------------------------------------------------------
    def press_start(self):
        with actions.doing("start round"):
            self.key(self.cfg["keys"]["start"])

    def ensure_fast_forward(self):
        a = self.anchors.get("ff_on")
        if a is None:
            return
        for _ in range(3):
            f = self.frame()
            if a.matches(f):
                return
            if self.state(f) != "other":
                return  # round already over - don't press space and start another
            with actions.doing("fast forward"):
                self.key(self.cfg["keys"]["start"])
            self.sleep(0.6)

    def panel_open(self):
        """'left' / 'right' while a tower's info panel is showing, else None."""
        return self._panel_side(self.frame())

    def wait_panel(self, timeout=1.0):
        """Wait for a tower's info panel to slide in (i.e. the click really selected a tower)."""
        end = time.time() + timeout
        while True:
            side = self.panel_open()
            if side or time.time() >= end:
                return side
            self.sleep(0.15)

    def panel_dismiss_at(self):
        """The spot clicked to close a tower's panel.

        The spot is an obstacle cell from the map sweep, inside the center band between the upgrade
        panels and the tower shop. The search tries 8x, then 7x, then 6x, then 5x, then 4x, then 3x
        the normal tower radius from every slot, tower body, and placeable cell. When 3x finds no cell,
        the click goes to the bottom center of the game area. The spot is recomputed so a later
        published layout is included."""
        w = int(getattr(getattr(self, "screen", None), "w", 0) or (self.cfg.get("screen") or {}).get("w") or 2880)
        h = int(getattr(getattr(self, "screen", None), "h", 0) or (self.cfg.get("screen") or {}).get("h") or 1800)
        pt = clickoff_spot(self.cfg, w, h)
        self._obstacle_click = pt
        return pt

    def deselect(self):
        """Click a clear obstacle near the map center so the upgrade panel closes without buying anything."""
        x, y = self.panel_dismiss_at()
        for _ in range(2):
            with actions.doing("close panel"):
                self.click(x, y)
            self.sleep(0.25)
            if self.panel_open() is None:
                return True
            self.sleep(0.25)
            if self.panel_open() is None:
                return True
        log.warning("a tower panel is still open after clicking off at (%s, %s)", x, y)
        return False

    def ensure_closed(self):
        """Close any tower panel left open before clicking a slot (it can sit right on top of the slot)."""
        if self.panel_open() is not None:
            self.deselect()

    def focus(self):
        """Click an empty patch of ground so BTD6 (not the console window the bot was started from)
        owns keyboard focus. Harmless on the map and on the Defeat/Victory screens."""
        from btd6ai import winutil
        ok = winutil.focus_window()
        if ok is False and not getattr(self, "_focus_warned", False):
            self._focus_warned = True
            log.warning("could not bring the BTD6 window to the front (title not found?) - clicking it instead")
        elif ok:
            self.sleep(0.2)
        x, y = self.safe_pts[0]
        with actions.doing("focus"):
            self.click(x, y)
        self.sleep(0.3)

    def bring_to_front(self):
        """Raise the BTD6 window (and restore it if minimized) WITHOUT clicking anything - on a menu screen a click could
        press a button. The campaign starts from a console window or File Explorer sitting on top of the game; without
        this its Escape key and clicks went to that window instead of the game."""
        from btd6ai import winutil
        ok = winutil.focus_window()
        if ok is False and not getattr(self, "_front_warned", False):
            self._front_warned = True
            log.warning("could not bring the BTD6 window to the front: %s", winutil.LAST_WHY or "unknown")
        elif ok:
            self.sleep(0.3)
        return ok

    @staticmethod
    def find_merge_button(frame, side):
        """The Beast Handler's purple 'Merge' button. It floats just outside the info panel (left of it when the panel is
        on the right, right of it when the panel is on the left), level with the path row that can merge. It only
        exists while the game knows a handler to merge into. Returns (x, y) in frame pixels, or None."""
        h, w = frame.shape[:2]
        s = w / 1456.0                                    # the layout below was measured on a 1456-wide frame
        x0, x1 = (820, 960) if side == "right" else (300, 440)
        y0, y1 = 300, 700
        hsv = cv2.cvtColor(frame[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)], cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 0] >= 125) & (hsv[..., 0] <= 150) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 120)).astype(np.uint8)
        n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
        best = None
        for i in range(1, n):
            bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
            if area < 1500 * s * s or not (40 * s <= bw <= 95 * s and 40 * s <= bh <= 95 * s):
                continue                                  # a purple bloon or a speck, not a ~65 px square button
            if best is None or area > best[0]:
                best = (area, cent[i][0] + x0 * s, cent[i][1] + y0 * s)
        return None if best is None else (int(round(best[1])), int(round(best[2])))

    def cancel_placement(self):
        """Drop a tower that is stuck to the cursor: right-click, and if the red cancel-X above the shop is
        still there, click that X. (A banana farm once stayed glued to the cursor after a plain right-click.)"""
        for _ in range(3):
            if self.placing_calibrated():
                # Seen live: a right-click does NOT cancel a ghost tower in this game, the red X does.
                x, y, w, h = self.anchors["placing"].rect
                with actions.doing("cancel placement"):
                    self.click(x + w // 2, y + h // 2)
                self.sleep(0.25)
                if self.placing_visible() is not True:
                    return
            with actions.doing("cancel placement"):
                self.click(button="right")
            self.sleep(0.2)
            if self.placing_visible() is not True:
                return
        log.warning("could not get rid of the tower attached to the cursor")

    def clear_placement(self):
        """Call before any action: if a ghost tower is still attached from an earlier failure, drop it."""
        if self.placing_visible() is True:
            log.warning("a tower was still attached to the cursor - cancelling it")
            self.cancel_placement()

    def click_checked(self, x, y):
        """Click that refuses to touch a never-click area. The CHIMPS Defeat screen has a 'Retry Last Round' button;
        using it would void the black medal, so no scripted menu click may ever land on it."""
        if self._in_never_click(x, y):
            raise GameStateError("refusing to click (%s, %s): inside a never-click area (Retry Last Round)" % (x, y))
        self.click(x, y)

    def run_sequence(self, steps):
        from contextlib import nullcontext
        for st in steps:
            name = st.get("what")
            with actions.doing(name) if name else nullcontext():
                if st.get("type") == "key":
                    self.key(st["key"])
                else:
                    self.click_checked(st["x"], st["y"])
            self.sleep(st.get("wait", 2.0))

    def end_screen_reset(self, kind):
        if kind == "defeat":
            self._leave_defeat()
            return
        seq = self.cfg["reset"].get(kind) or []
        if not seq:
            raise GameStateError(f"game is on the {kind} screen but no '{kind}' reset sequence was recorded "
                                 f"(python calibrate.py --only reset_{kind})")
        self.sleep(self.tm["after_end_wait"])
        # reset.<kind>_alt = further sequences to try when the first one left us on the same screen (a click that
        # landed between two buttons does nothing, so a wrong guess is harmless).
        seqs = [seq] + list(self.cfg["reset"].get(kind + "_alt") or [])
        with actions.doing(kind):
            for i, s in enumerate(seqs):
                self.run_sequence(s)
                if i == len(seqs) - 1 or self.state() != kind:
                    break
                log.info("still on the %s screen - trying the alternative button layout", kind)
        self._wait_fresh_game()

    def _leave_defeat(self):
        """Click the yellow Restart, then the green confirm. The button moves when Retry Last Round is shown,
        so the click follows the button instead of a fixed spot."""
        self.focus()
        self.sleep(self.tm["after_end_wait"])
        confirm = self.restart_confirm_at()
        if confirm is None:
            found = self.defeat_restart_at()
            if found is not None:
                pt = found
            else:
                seq = (self.cfg["reset"].get("defeat") or [{}])[0]
                pt = (int(seq.get("x", 0)), int(seq.get("y", 0)))
            log.info("defeat screen: clicking Restart at (%s, %s)", pt[0], pt[1])
            with actions.doing("defeat restart"):
                self.click(pt[0], pt[1])
            self.sleep(1.2)
            if self.state() == "idle":
                self._wait_fresh_game()
                return
            confirm = self.restart_confirm_at()
        if confirm is None:
            seq = self.cfg["reset"].get("defeat") or []
            if len(seq) > 1:
                confirm = (int(seq[1]["x"]), int(seq[1]["y"]))
        if confirm is not None:
            log.info("defeat screen: confirming restart at (%s, %s)", confirm[0], confirm[1])
            with actions.doing("confirm restart"):
                self.click(confirm[0], confirm[1])
        try:
            still = self.state()
        except Exception:
            still = None
        if still == "defeat":
            self._restart_again()
        self._wait_fresh_game()

    def _restart_again(self):
        """The first Restart click on the Defeat screen sometimes misses. Click it once more."""
        found = None
        try:
            found = self.defeat_restart_at()
        except Exception:
            found = None
        if found is None:
            seq = (self.cfg.get("reset") or {}).get("defeat") or [{}]
            found = (int(seq[0].get("x", 0)), int(seq[0].get("y", 0)))
        log.info("defeat screen: Restart click did not leave the screen - clicking again at (%s, %s)", found[0], found[1])
        with actions.doing("defeat restart again"):
            self.click(found[0], found[1])
        self.sleep(1.2)
        confirm = None
        try:
            confirm = self.restart_confirm_at()
        except Exception:
            confirm = None
        if confirm is None:
            seq = (self.cfg.get("reset") or {}).get("defeat") or []
            if len(seq) > 1:
                confirm = (int(seq[1]["x"]), int(seq[1]["y"]))
        if confirm is not None:
            log.info("defeat screen: confirming restart again at (%s, %s)", confirm[0], confirm[1])
            with actions.doing("confirm restart again"):
                self.click(confirm[0], confirm[1])
            self.sleep(1.2)

    def _colored_squares(self, frame, lo, hi, y0f, y1f, min_frac, max_frac):
        """Centers of roughly square saturated buttons in a horizontal band of `frame`."""
        H, W = frame.shape[:2]
        y0, y1 = int(H * y0f), int(H * y1f)
        if y1 <= y0:
            return []
        hsv = cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lo, hi)
        out = []
        min_side, max_side = int(W * min_frac), int(W * max_frac)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_side or h < min_side or w > max_side or h > max_side:
                continue
            if abs(w - h) > 0.35 * max(w, h):
                continue
            if cv2.contourArea(c) < 0.45 * w * h:
                continue
            out.append((int(x + w // 2), int(y0 + y + h // 2), int(w), int(h)))
        return out

    def settings_at(self, frame=None):
        """Center of the bright blue settings gear, or None. It sits by the round counter and slides left
        while a tower's panel is open, so a saved point is only a fallback."""
        f = self.frame() if frame is None else frame
        found = self._colored_squares(f, (85, 150, 180), (115, 255, 255), 0.0, 0.16, 0.02, 0.06)
        if not found:
            return None
        return max(found, key=lambda b: b[0])[:2]

    def pause_restart_at(self, frame=None):
        """Center of the pause menu's blue RESTART: the cyan square just left of the green Continue.
        None when that menu is not open. The Defeat screen's Restart is yellow, so it is not this button."""
        f = self.frame() if frame is None else frame
        greens = self._colored_squares(f, (40, 120, 140), (85, 255, 255), 0.62, 0.92, 0.04, 0.12)
        cyans = self._colored_squares(f, (85, 150, 180), (115, 255, 255), 0.62, 0.92, 0.04, 0.12)
        if not greens or not cyans:
            return None
        gx, gy = max(greens, key=lambda b: b[2] * b[3])[:2]
        gap_x = _live_px(self.cfg, 30, "x")
        gap_y = _live_px(self.cfg, 50, "y")
        left = [b for b in cyans if b[0] < gx - gap_x and abs(b[1] - gy) < gap_y]
        if not left:
            return None
        # RESTART is the cyan square just left of Continue, and HOME sits one gap further left.
        # The Defeat screen's Review Map is also a blue square left of a green button, but the
        # button beside that is yellow, so the gap to the next blue square is twice as wide.
        restart = max(left, key=lambda b: b[0])
        gap = gx - restart[0]
        if not any(abs((restart[0] - b[0]) - gap) < _live_px(self.cfg, 80, "x") and abs(b[1] - gy) < _live_px(self.cfg, 40, "y") for b in left if b is not restart):
            return None
        return restart[:2]

    def pause_continue_at(self, frame=None):
        """Center of the pause menu's green Continue, or None when that menu is not open."""
        f = self.frame() if frame is None else frame
        if self.pause_restart_at(f) is None:
            return None
        greens = self._colored_squares(f, (40, 120, 140), (85, 255, 255), 0.62, 0.92, 0.04, 0.12)
        if not greens:
            return None
        return max(greens, key=lambda b: b[2] * b[3])[:2]

    def dismiss_pause(self):
        """Close the pause menu with Continue. Restart is the other button, and clicking it asks to start over."""
        pt = self.pause_continue_at()
        if pt is None:
            return False
        log.info("pause menu: clicking Continue at (%s, %s)", pt[0], pt[1])
        with actions.doing("continue"):
            self.click(pt[0], pt[1])
        self.sleep(0.8)
        return True

    def open_pause(self):
        """Open the pause menu with the settings gear. Does not click Restart."""
        try:
            if self.state() == "paused":
                return True
        except Exception:
            pass
        self.clear_placement()
        self.ensure_closed()
        seq = (self.cfg.get("reset") or {}).get("restart") or []
        saved_gear = (int(seq[0]["x"]), int(seq[0]["y"])) if seq else None
        seen = self.settings_at()
        gear = seen or saved_gear
        if gear is None:
            log.warning("settings gear not seen and no saved gear click is recorded")
            return False
        if seen is None:
            log.info("settings gear not seen - clicking the saved point (%s, %s)", gear[0], gear[1])
        else:
            log.info("settings gear at (%s, %s)", gear[0], gear[1])
        with actions.doing("settings"):
            self.click(gear[0], gear[1])
        self.sleep(1.0)
        deadline = time.time() + 2.5
        while time.time() < deadline:
            try:
                if self.state() == "paused":
                    return True
            except Exception:
                pass
            self.sleep(0.25)
        return False

    def restart_game(self):
        """Open the pause menu with the settings gear, then Restart, then the green confirm.

        The gear is a toggle: clicking it while the menu is already open closes the menu, and the
        following Restart click then lands on the map. So the gear is only pressed when the menu
        is not already showing, and the click follows the gear the screen actually has."""
        seq = self.cfg["reset"].get("restart") or []
        if len(seq) < 3:
            raise GameStateError("need to restart the game but no 'restart' sequence was recorded "
                                 "(python calibrate.py --only reset_restart)")
        self.clear_placement()
        self.ensure_closed()
        saved_gear = (int(seq[0]["x"]), int(seq[0]["y"]))
        saved_confirm = (int(seq[2]["x"]), int(seq[2]["y"]))
        restart = self.pause_restart_at()
        if restart is None:
            seen = self.settings_at()
            gear = seen or saved_gear
            if seen is None:
                log.info("settings gear not seen - clicking the saved point (%s, %s)", gear[0], gear[1])
            else:
                log.info("settings gear at (%s, %s)", gear[0], gear[1])
            with actions.doing("settings"):
                self.click(gear[0], gear[1])
            self.sleep(seq[0].get("wait", 1.2))
            deadline = time.time() + 2.5
            while restart is None and time.time() < deadline:
                restart = self.pause_restart_at()
                if restart is None:
                    self.sleep(0.25)
            if restart is None:
                raise GameStateError("the settings click at (%s, %s) did not open the pause menu" % (gear[0], gear[1]))
        else:
            log.info("pause menu is already open - not pressing the settings gear again")
        log.info("pause menu: clicking Restart at (%s, %s)", restart[0], restart[1])
        with actions.doing("restart"):
            self.click(restart[0], restart[1])
        self.sleep(seq[1].get("wait", 1.2))
        confirm = None
        deadline = time.time() + 2.5
        while confirm is None and time.time() < deadline:
            confirm = self.restart_confirm_at()
            if confirm is None:
                self.sleep(0.25)
        if confirm is None:
            confirm = saved_confirm
            log.info("restart confirm not seen - clicking the saved point (%s, %s)", confirm[0], confirm[1])
        else:
            log.info("confirming restart at (%s, %s)", confirm[0], confirm[1])
        with actions.doing("confirm restart"):
            self.click(confirm[0], confirm[1])
        self._wait_fresh_game()

    def menu_reset(self):
        """From the main menu: Play -> map -> difficulty -> mode (recorded as reset.from_menu)."""
        seq = self.cfg["reset"].get("from_menu") or []
        if not seq:
            raise GameStateError("no 'from_menu' sequence configured")
        with actions.doing("menu"):
            self.run_sequence(seq)
        self._wait_fresh_game()

    def _wait_fresh_game(self):
        st = self.wait_state(("idle", "paused"), self.tm["reset_idle_timeout"])
        if st == "paused":
            self.dismiss_pause()
            st = self.wait_state(("idle",), 20)
        if st != "idle" and self.try_recover():
            st = self.wait_state(("idle",), 30)
        if st != "idle":
            raise GameStateError("after the reset sequence the Play button never appeared")
        self.sleep(1.0)
        self.dismiss_popup()

    def dismiss_popup(self):
        """Some modes open an info popup at the start of every game (Half Cash: 'HALF CASH ... OK'). It blocks all
        input, so click its OK button (reset.popup_ok = [x, y]); harmless on the plain map if it isn't there."""
        spot = self.cfg["reset"].get("popup_ok")
        if not spot:
            return
        for _ in range(2):
            with actions.doing("dismiss popup"):
                self.click(spot[0], spot[1])
            self.sleep(1.2)

    def try_recover(self):
        """Click through popups (level-ups, rewards, ...) using the spots recorded in calibration."""
        spots = self.cfg["reset"].get("recover") or []
        for st in spots:
            with actions.doing("dismiss popup"):
                self.run_sequence([st])
            if self.state() in ("idle", "defeat", "victory"):
                return True
        return False

    # ---- debugging ----------------------------------------------------------------------
    def dump_debug(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, "full.png"), self.frame())
        for name in ("money", "lives", "round"):
            rect = self.cfg["regions"].get(name)
            if rect is None:
                continue
            img = self.screen.grab(rect)
            cv2.imwrite(os.path.join(out_dir, f"{name}_raw.png"), img)
            for i, v in enumerate(self.ocr.variants(img)):
                cv2.imwrite(os.path.join(out_dir, f"{name}_v{i}.png"), v)
