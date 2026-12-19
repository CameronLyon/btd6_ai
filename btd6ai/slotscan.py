"""Automatic tower-spot discovery for a map the bot has never seen.

How: attach a tower to the cursor (hotkey), sweep the cursor over a grid, and look at the ghost. BTD6 draws the ghost
with a bright RED OUTLINE and a red range circle wherever the tower cannot be placed, and plain grey where it can.
A red arc in one direction is not a refusal: the range turns red where it crosses a wall even when the tower itself
can be placed (a boat in the pool under the skull). A spot is refused only when the new red surrounds the cursor.
Land spots are found with a Mortar Monkey. Water spots are found with a Monkey Buccaneer (the boat). Nothing is ever
bought - the ghost is cancelled at the end. A tower with red on its own sprite (the Super Monkey's cape) is still
placeable on open ground: that red sits on one side of the ghost, not in a ring around the cursor.

Then the spots are ranked by how much "track" is near them. The track itself is guessed from the invalid cells: the
track and its margin make a thin band of invalid cells, lakes/forests make fat blobs, so (invalid minus its own
morphological opening) is the track. Imperfect, but the bot's own pop-counter learning (slot_eff) corrects the order.
"""
import json
import logging
import os
import threading
import time

import cv2
import numpy as np

from . import actions

log = logging.getLogger("slotscan")

# Measured on a 1920x1080 screen. fit_screen() scales them to the monitor the game is actually on.
_BASE_FIELD = (40, 70, 1600, 1040)
_BASE_HUD = [(0, 0, 440, 95), (1430, 0, 1660, 105)]
_BASE_STEP = 44
_BASE_WIN = 44
_BASE_RED_R = 30
_BASE_RANGE_R = 100
_BASE_COVER = 175
_BASE_SPACING = 88
_BASE_BIG_COVER = 300
_BASE_BIG_SPACING = 150
_BASE_BIG_CLEAR = 66
FIELD = _BASE_FIELD                                  # x0, y0, x1, y1 of the part of the screen that is map
HUD_BOXES = list(_BASE_HUD)                          # lives/money, round + settings gear
STEP = _BASE_STEP                                    # grid spacing in px (the tower footprint is ~50px)
STEP_X = _BASE_STEP                                  # sideways jump between checks
STEP_Y = _BASE_STEP                                  # jump down to the next row
WIN = 44                                             # half-size of the window around the cursor that is inspected
RED_R = 30                                           # kept for the screen scale; the refusal test no longer uses a pixel count this close
RANGE_R = 100                                        # how far from the cursor the red range circle is looked for
SETTLE = 0.04                                        # seconds the ghost needs to follow the cursor and repaint
RED_DELTA = 80                                       # extra strict-red pixels around the cursor => invalid spot
COVER_BINS = 24                                      # directions around the cursor the red is sorted into
COVER_BLOCK = 0.55                                   # this much of the visible circle being red means the spot is refused
ARC_BIN_MIN = 4                                      # red pixels in one direction before that direction counts
BLOCKED_RED = 100000                                 # recorded when the range is red all the way around (above any threshold)
COVER_R = 175                                        # a tower 'covers' track cells within this distance
MIN_SPACING = 88                                     # px between chosen slots
MAX_LAND = 22
MAX_WATER = 4
WATER_MIN_CELLS = 5                                  # a real pond/lake has at least this many connected valid cells (grid points)
OPEN_CELLS = 4                                       # structuring element (grid cells) that removes thin bands
NEIGHBOURS = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]   # the 8 grid cells around a slot
# Big towers (Heli Pilot, Monkey Ace, Super Monkey: they reach far, and need ~60 px of free ground) get spots of their own:
# the ordinary slots hug the track, so most have a tree or the track edge within a cell and a big footprint is refused there
# (seen live: Logs had no slot with full clearance, Scrapyard none, Skull Tweak six - big towers were hardly ever bought).
BIG_COVER_R = 300                                    # a big tower 'covers' track cells within this distance (it reaches further)
BIG_SPACING = 150                                    # px between two big spots (a big footprint plus its neighbours)
BIG_CLEAR = 66                                       # px a big spot keeps from every ordinary slot (a big tower there would block it)
MAX_BIG = 6


def _red_mask(win):
    """Strict-red pixels (the ghost's outline and a refused range): R high, G and B low. BGR image."""
    b, g, r = win[..., 0].astype(np.int16), win[..., 1].astype(np.int16), win[..., 2].astype(np.int16)
    return (r >= 190) & (g <= 80) & (b <= 80)


def red_count(win):
    """How many strict-red pixels `win` holds."""
    return int(_red_mask(win).sum())


def _range_blocked(new_red, cx, cy):
    """True when the red the ghost added surrounds the cursor.

    A spot the tower cannot stand on turns the range red all the way around. A spot that can be used, next to a
    wall, turns red in only one direction — the range crossing that wall — and that includes a boat under the skull.
    Directions the window does not reach (the cursor is against the edge of the picture, so half the circle was
    never seen) are left out, or a clipped ring would look like a short arc and the map border would count as water.
    """
    h, w = new_red.shape
    reach = max(8, RANGE_R - 6)
    step = 2.0 * np.pi / COVER_BINS
    seen = np.zeros(COVER_BINS, dtype=bool)
    for i in range(COVER_BINS):
        ang = (i + 0.5) * step - np.pi
        px = cx + reach * np.cos(ang)
        py = cy + reach * np.sin(ang)
        if 0 <= px < w and 0 <= py < h:
            seen[i] = True
    if int(seen.sum()) < 8:
        return False
    ys, xs = np.nonzero(new_red)
    if xs.size == 0:
        return False
    dx = xs.astype(np.float32) - float(cx)
    dy = ys.astype(np.float32) - float(cy)
    dist = np.hypot(dx, dy)
    keep = dist > 6.0
    if int(keep.sum()) < ARC_BIN_MIN:
        return False
    bins = ((np.arctan2(dy[keep], dx[keep]) + np.pi) / (2.0 * np.pi) * COVER_BINS).astype(np.int32)
    bins = np.clip(bins, 0, COVER_BINS - 1)
    counts = np.bincount(bins, minlength=COVER_BINS)
    lit = counts >= ARC_BIN_MIN
    return float((lit & seen).sum()) / float(seen.sum()) >= COVER_BLOCK


def placement_delta(before, live, cx, cy):
    """A huge count when the ghost's new red surrounds the cursor, else 0.

    Red in only one direction is the range crossing a wall, not a refusal, so it does not add to the count.
    """
    if before.size == 0 or live.size == 0 or before.shape[:2] != live.shape[:2]:
        return 0
    new_red = _red_mask(live) & ~_red_mask(before)
    if _range_blocked(new_red, cx, cy):
        return BLOCKED_RED
    return 0


def _hop(game, x, y):
    """Move the cursor straight to a spot. The sweep stops on hundreds of cells, so the usual pause after each move is skipped."""
    io = getattr(game, "io", None)
    p = getattr(io, "p", None) if io is not None else None
    if p is not None:
        io._failsafe()
        p.moveTo(int(x), int(y), _pause=False)
        actions.note(actions.current() or "map sweep", "move (%d, %d)" % (int(x), int(y)))
    else:
        game.move(x, y)


def _delta_at(game, base, x, y):
    """Whether the ghost at (x, y) is a refusal. Only the window around the cursor is captured."""
    h, w = base.shape[:2]
    x0, x1 = max(0, x - RANGE_R), min(w, x + RANGE_R)
    y0, y1 = max(0, y - RANGE_R), min(h, y + RANGE_R)
    bw, bh = x1 - x0, y1 - y0
    screen = getattr(game, "screen", None)
    if screen is not None and bw > 0 and bh > 0:
        live = screen.grab((x0, y0, bw, bh))
    else:
        live = game.frame()[y0:y1, x0:x1]
    return placement_delta(base[y0:y1, x0:x1], live, x - x0, y - y0)


def spot_delta(base, frame, x, y):
    """The refusal score at (x, y): a huge count when new red surrounds the cursor, else 0."""
    h, w = frame.shape[:2]
    x, y = int(x), int(y)
    x0, x1 = max(0, x - RANGE_R), min(w, x + RANGE_R)
    y0, y1 = max(0, y - RANGE_R), min(h, y + RANGE_R)
    return placement_delta(base[y0:y1, x0:x1], frame[y0:y1, x0:x1], x - x0, y - y0)


def spot_is_invalid(base, frame, x, y):
    """True if the ghost at (x, y) is drawn as 'cannot place here'. `base` = frame without any ghost."""
    return spot_delta(base, frame, x, y) >= RED_DELTA


def red_threshold(deltas, default=RED_DELTA):
    """The red count that tells 'cannot place' from 'can' for ONE ghost. Normally the plain RED_DELTA. But a tower with red on
    its own sprite (the Super Monkey's cape) shows that red on every spot, so every cell looked refused (Skull Tweak: the Super
    Monkey 'fitted' on 0 of 828 cells). When the lowest group of readings - the spots with no extra red outline - itself sits above
    RED_DELTA and a clear gap separates it from the readings above, the threshold goes into that gap."""
    d = np.sort(np.asarray(list(deltas), dtype=float))
    n = d.size
    if n < 12:
        return default
    gaps = np.diff(d)
    wide = np.nonzero(gaps >= np.maximum(120.0, 0.35 * d[1:]))[0]
    if wide.size == 0:
        return default
    k = int(wide[0])
    low = d[: k + 1]
    if low.size < max(3, 0.02 * n) or float(np.median(low)) < default:
        return default
    return float((d[k] + d[k + 1]) / 2.0)


def fit_screen(w, h):
    """Scale the 1920x1080 sweep to the game's real resolution. A second call does not stack."""
    global FIELD, HUD_BOXES, STEP, STEP_X, STEP_Y, WIN, RED_R, RANGE_R, COVER_R, MIN_SPACING, BIG_COVER_R, BIG_SPACING, BIG_CLEAR
    sx, sy = float(w) / 1920.0, float(h) / 1080.0
    s = (sx + sy) / 2.0

    def box(b):
        x0, y0, x1, y1 = b
        return (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    FIELD = box(_BASE_FIELD)
    HUD_BOXES = [box(b) for b in _BASE_HUD]
    STEP = max(20, int(round(_BASE_STEP * s)))
    STEP_X = STEP
    STEP_Y = STEP
    WIN = max(20, int(round(_BASE_WIN * s)))
    RED_R = max(18, int(round(_BASE_RED_R * s)))
    RANGE_R = max(48, int(round(_BASE_RANGE_R * s)))
    COVER_R = max(40, int(round(_BASE_COVER * s)))
    MIN_SPACING = max(40, int(round(_BASE_SPACING * s)))
    BIG_COVER_R = max(80, int(round(_BASE_BIG_COVER * s)))
    BIG_SPACING = max(60, int(round(_BASE_BIG_SPACING * s)))
    BIG_CLEAR = max(20, int(round(_BASE_BIG_CLEAR * s)))


def grid_points():
    xs = list(range(FIELD[0], FIELD[2] + 1, STEP_X))
    ys = list(range(FIELD[1], FIELD[3] + 1, STEP_Y))
    return xs, ys


def in_hud(x, y):
    return any(a <= x <= c and b <= y <= d for a, b, c, d in HUD_BOXES)


@actions.labeled("map sweep")
def sweep(game, hotkey, base, stop_check=None, probe_pts=None, probe_out=None, info_out=None, shot=None):
    """Move the cursor over the grid with the tower of `hotkey` attached. Returns (valid[ny, nx] bool, ok) where ok is
    False if no ghost ever showed up (hotkey missing / tower not unlocked / not enough money).
    `probe_pts` = exact spots (x, y) to test with the same ghost once the grid is done (the bot's own slots); the answers
    (True = the ghost is not red there) are appended to `probe_out` in the same order.
    `info_out` (a dict) gets the red threshold used; `shot` = a path to keep a picture of the ghost on the middle of the map."""
    xs, ys = grid_points()
    valid = np.zeros((len(ys), len(xs)), dtype=bool)
    deltas = np.full((len(ys), len(xs)), np.nan)
    game.clear_placement()
    game.key(hotkey)
    game.sleep(0.35)
    game.move(xs[len(xs) // 2], ys[len(ys) // 2])
    game.sleep(0.25)
    if game.placing_calibrated() and game.placing_visible() is not True:
        game.move(960, 540)
        game.sleep(0.4)
        if game.placing_visible() is not True:
            return valid, False
    if shot:
        try:
            cv2.imwrite(shot, cv2.resize(game.frame(), (960, 540)))
        except Exception:
            pass
    for j, y in enumerate(ys):
        order = range(len(xs)) if j % 2 == 0 else range(len(xs) - 1, -1, -1)       # snake: short cursor trips
        for i in order:
            x = xs[i]
            if in_hud(x, y):
                continue
            _hop(game, x, y)
            game.sleep(SETTLE)
            deltas[j, i] = _delta_at(game, base, x, y)
    pdel = []
    if probe_pts is not None and probe_out is not None:
        for (x, y) in probe_pts:
            x, y = int(x), int(y)
            if in_hud(x, y) or not (FIELD[0] <= x <= FIELD[2] and FIELD[1] <= y <= FIELD[3]):
                pdel.append(None)
                continue
            _hop(game, x, y)
            game.sleep(SETTLE)
            pdel.append(_delta_at(game, base, x, y))
    game.cancel_placement()
    thr = red_threshold(deltas[~np.isnan(deltas)])
    if thr != RED_DELTA:
        log.info("slot scan: this tower has red on itself, so a spot counts as blocked only above %d red pixels", int(thr))
    valid = deltas < thr                    # (a cell that was not looked at is nan: neither valid nor invalid)
    seen_invalid = int((deltas >= thr).sum())
    if info_out is not None:
        info_out["threshold"] = thr
    for v in pdel:
        probe_out.append(False if v is None else bool(v < thr))
    if seen_invalid == 0:
        return valid, False        # nothing was ever invalid: the ghost was not there
    return valid, True


def _path_mask(valid_any, usable):
    """invalid cells that form thin bands (= the track and its margin)."""
    inval = (~valid_any) & usable
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (OPEN_CELLS, OPEN_CELLS))
    blobs = cv2.morphologyEx(inval.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    return inval & ~blobs


def _choose(valid, path, n_max, spacing, xs, ys, cover_r=None):
    if cover_r is None:
        cover_r = COVER_R
    pts, scores = [], []
    ny, nx = valid.shape
    pj, pi = np.nonzero(path)
    px = np.array([xs[i] for i in pi], dtype=np.float32)
    py = np.array([ys[j] for j in pj], dtype=np.float32)
    for j in range(ny):
        for i in range(nx):
            if not valid[j, i]:
                continue
            if px.size:
                d = np.hypot(px - xs[i], py - ys[j])
                sc = float(np.clip(1.0 - d / cover_r, 0.0, 1.0).sum())
            else:
                sc = 0.0
            pts.append((xs[i], ys[j]))
            scores.append(sc)
    order = np.argsort([-s for s in scores], kind="stable")
    chosen = []
    for k in order:
        x, y = pts[k]
        if all(np.hypot(x - cx, y - cy) >= spacing for cx, cy in chosen):
            chosen.append((x, y))
            if len(chosen) >= n_max:
                break
    return chosen


def real_water(valid_water, min_cells=WATER_MIN_CELLS):
    """Keep only the connected blobs of 'water' cells that are big enough to be a pond. The Sub's ghost shows a few stray
    'valid' cells on roads and signs (seen live: two bogus water slots on Scrapyard, which has no water at all, and one on
    the road at the entrance of Middle Of The Road, next to the real pond); every water tower failed on them.
    A blob that never leaves the outer row of the grid is the map border (the last sweep painted the whole bottom edge
    blue), not a pond, so it is dropped even when it is long."""
    n, lab = cv2.connectedComponents(valid_water.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(valid_water, dtype=bool)
    h, w = valid_water.shape
    for k in range(1, n):
        blob = lab == k
        if int(blob.sum()) < min_cells:
            continue
        if h >= 4 and w >= 4:
            core = blob[1:-1, 1:-1]
            if not core.any():
                continue
        keep |= blob
    return keep


def room_around(valid, slots, kinds, xs, ys):
    """How much free ground each LAND slot has: how many of the 8 grid cells around it (44 px away) a tower can also stand
    on, 0-8. Slots are chosen to hug the track, so many sit on an edge; a big tower (Heli Pilot 27x27, Banana Farm 30x30,
    Monkey Ace 18x28, Super Monkey r11) needs all 8 (seen live: Heli Pilot failed 12 of 12 placements, Banana Farm 3 of 4,
    while Dart/Wizard failed 6 of ~210). Water slots get 0: land towers never go there."""
    ny, nx = valid.shape
    out = []
    for (sx, sy), kind in zip(slots, kinds):
        if kind != "land":
            out.append(0)
            continue
        i = int(round((sx - xs[0]) / (xs[1] - xs[0] if len(xs) > 1 else STEP_X)))
        j = int(round((sy - ys[0]) / (ys[1] - ys[0] if len(ys) > 1 else STEP_Y)))
        n = 0
        for di, dj in NEIGHBOURS:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and bool(valid[b, a]):
                n += 1
        out.append(n)
    return out


@actions.labeled("map sweep")
def probe_room(game, hotkey, slots, kinds):
    """room_around for a map that was cached before clearance was recorded: attach a cheap land tower's ghost and look at the
    8 cells around every land slot (about 200 cursor stops). None if the ghost never showed up. Round 1, nothing placed."""
    xs, ys = grid_points()
    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    base = game.frame()
    game.key(hotkey)
    game.sleep(0.35)
    game.move(xs[len(xs) // 2], ys[len(ys) // 2])
    game.sleep(0.25)
    if game.placing_calibrated() and game.placing_visible() is not True:
        game.move(960, 540)
        game.sleep(0.4)
        if game.placing_visible() is not True:
            game.cancel_placement()
            return None
    seen = {}
    invalid_seen = 0
    room = []
    for (sx, sy), kind in zip(slots, kinds):
        if kind != "land":
            room.append(0)
            continue
        n = 0
        for di, dj in NEIGHBOURS:
            x, y = int(sx + di * STEP_X), int(sy + dj * STEP_Y)
            if (x, y) not in seen:
                if x < FIELD[0] or x > FIELD[2] or y < FIELD[1] or y > FIELD[3] or in_hud(x, y):
                    seen[(x, y)] = False
                else:
                    _hop(game, x, y)
                    game.sleep(SETTLE)
                    seen[(x, y)] = _delta_at(game, base, x, y) < RED_DELTA
                if not seen[(x, y)]:
                    invalid_seen += 1
            n += 1 if seen[(x, y)] else 0
        room.append(n)
    game.cancel_placement()
    if invalid_seen == 0:
        return None            # not one cell was invalid: the ghost was probably not there
    return room


def add_room(game, info, land_key, out_dir):
    """Record the clearance of every slot of a cached map (maps/<slug>.json) that has none yet. Never raises into the caller's
    flow beyond what the game does: if the probe fails the map is returned unchanged and is probed again next time."""
    room = probe_room(game, land_key, info["slots"], info["slot_kinds"])
    if room is None:
        log.warning("slot clearance probe of %s: no ghost / nothing invalid - skipped", info.get("slug"))
        return info
    info = dict(info)
    info["room"] = room
    with open(os.path.join(out_dir, info["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    log.info("slot clearance of %s: %s (big towers need %s)", info["slug"], room, "8")
    return info


def grid_to_rows(valid):
    """A validity grid as a list of '0'/'1' strings (kept in maps/<slug>.json so later questions need no new sweep)."""
    return ["".join("1" if v else "0" for v in row) for row in valid]


def grid_from_rows(rows):
    return np.array([[c == "1" for c in r] for r in rows], dtype=bool)


def fully_free(valid_land, xs, ys):
    """Grid cells that are valid land AND have all 8 cells around them valid land too (a big tower fits there), outside the
    HUD. The edge of the grid never counts: it has no cells beyond it to vouch for the room."""
    v = valid_land.astype(np.uint8)
    ny, nx = v.shape
    ok = np.zeros((ny, nx), dtype=bool)
    if ny >= 3 and nx >= 3:
        s = np.zeros((ny - 2, nx - 2), dtype=np.uint8)
        for dj in (0, 1, 2):
            for di in (0, 1, 2):
                s += v[dj:ny - 2 + dj, di:nx - 2 + di]
        ok[1:-1, 1:-1] = s == 9
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if in_hud(x, y):
                ok[j, i] = False
    return ok


def choose_big_slots(valid_land, xs, ys, slots, kinds, n_max=MAX_BIG):
    """Pure function (unit-tested): the spots for big towers. Cells with a fully free neighbourhood, best first by how much
    guessed track lies within BIG_COVER_R, at least BIG_SPACING apart and (if the map allows) BIG_CLEAR from every ordinary
    land slot. Returns {"big_slots": [[x, y]...], "big_aim": [[x, y]...]}; empty lists if nowhere has the room."""
    usable = np.ones_like(valid_land, dtype=bool)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if in_hud(x, y):
                usable[j, i] = False
    path = _path_mask(valid_land, usable)
    ok = fully_free(valid_land, xs, ys)
    land_slots = [tuple(p) for p, k in zip(slots, kinds) if k == "land"]
    chosen = []
    for clear in (BIG_CLEAR, 1):                     # first keep clear of the ordinary slots; if that leaves too few, any other cell
        keep = ok.copy()
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                if keep[j, i] and any(np.hypot(x - sx, y - sy) < clear for sx, sy in land_slots):
                    keep[j, i] = False
        chosen = _choose(keep, path, n_max, BIG_SPACING, xs, ys, cover_r=BIG_COVER_R) if keep.any() else []
        if len(chosen) >= min(3, n_max):
            break
    return {"big_slots": [[int(x), int(y)] for x, y in chosen], "big_aim": _aim_at_path(chosen, path, xs, ys)}


def _aim_at_path(chosen, path, xs, ys):
    """For each chosen spot, the nearest guessed track cell (where a big tower that needs a target looks first)."""
    pj, pi = np.nonzero(path)
    pxy = np.array([(xs[i], ys[j]) for j, i in zip(pj, pi)], dtype=np.float32).reshape(-1, 2)
    aim = []
    for sx, sy in chosen:
        if len(pxy):
            k = int(np.argmin(np.hypot(pxy[:, 0] - sx, pxy[:, 1] - sy)))
            aim.append([int(pxy[k, 0]), int(pxy[k, 1])])
        else:
            aim.append([int(sx), int(sy)])
    return aim


def cross_valid(valid):
    """Valid cells whose four axis neighbours are valid as well (a spot that survives a pixel or two of drift). The edge of
    the grid never counts."""
    v = valid.astype(bool)
    out = np.zeros_like(v)
    if v.shape[0] >= 3 and v.shape[1] >= 3:
        out[1:-1, 1:-1] = v[1:-1, 1:-1] & v[:-2, 1:-1] & v[2:, 1:-1] & v[1:-1, :-2] & v[1:-1, 2:]
    return out


def choose_big_slots_real(valid_big, valid_land, xs, ys, slots, kinds, n_max=MAX_BIG):
    """Pure function (unit-tested): the spots for big towers, from the grid the REAL big towers' ghosts drew (a cell is valid
    only if every big tower's ghost is grey there). Best first by guessed track within BIG_COVER_R, BIG_SPACING apart and,
    if the map allows, BIG_CLEAR from every ordinary land slot. A cell needs its four neighbours valid too; if that leaves
    nothing, any valid cell will do. `valid_land` (a small tower's grid) only serves to guess where the track is."""
    usable = np.ones_like(valid_big, dtype=bool)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if in_hud(x, y):
                usable[j, i] = False
    path = _path_mask(valid_land, usable)
    land_slots = [tuple(p) for p, k in zip(slots, kinds) if k == "land"]
    chosen = []
    for base in (cross_valid(valid_big) & usable, valid_big.astype(bool) & usable):
        for clear in (BIG_CLEAR, 1):
            keep = base.copy()
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    if keep[j, i] and any(np.hypot(x - sx, y - sy) < clear for sx, sy in land_slots):
                        keep[j, i] = False
            chosen = _choose(keep, path, n_max, BIG_SPACING, xs, ys, cover_r=BIG_COVER_R) if keep.any() else []
            if len(chosen) >= min(3, n_max):
                break
        if chosen:
            break
    return {"big_slots": [[int(x), int(y)] for x, y in chosen], "big_aim": _aim_at_path(chosen, path, xs, ys)}


def room_from_big_ghost(old_room, slot_ok, kinds, need=8):
    """The clearance numbers of the ordinary slots after the real big ghosts have had their say: where all of them fit the
    slot gets `need` (the bar for big towers), where one did not it gets at most need-1 (small towers are not affected -
    only big ones read it), and water slots stay 0."""
    out = []
    for r, ok, kind in zip(list(old_room) + [0] * len(kinds), slot_ok, kinds):
        if kind != "land":
            out.append(0)
        elif ok:
            out.append(max(int(r), need))
        else:
            out.append(min(int(r), need - 1))
    return out


def overlay_big(frame, valid_land, big, xs, ys, out_path):
    """Picture for humans: ground where a big tower fits (green), the chosen big spots (magenta rings)."""
    img = frame.copy()
    ok = fully_free(valid_land, xs, ys)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            cv2.circle(img, (x, y), 4 if ok[j, i] else 2, (0, 255, 0) if ok[j, i] else (0, 0, 255), -1)
    for n, (x, y) in enumerate(big["big_slots"]):
        cv2.circle(img, (x, y), 30, (255, 0, 255), 4)
        cv2.putText(img, "B%d" % n, (x - 16, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.imwrite(out_path, cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))


def add_big(game, info, land_key, out_dir):
    """Find the big-tower spots of a map that was cached without them (maps/<slug>.json): one sweep of a cheap land tower's
    ghost over the whole field (about 80 s, round 1, nothing placed), kept in the file as 'land_grid' too. Also fills in the
    slot clearance ('room') if it is missing, from the same sweep. If the ghost never shows up the map is returned unchanged
    and tried again next time."""
    xs, ys = grid_points()
    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    base = game.frame()
    t0 = time.time()
    valid_land, ok = sweep(game, land_key, base)
    if not ok:
        log.warning("big-tower scan of %s: no ghost / nothing invalid - skipped", info.get("slug"))
        return info
    info = dict(info)
    info["land_grid"] = grid_to_rows(valid_land)
    info.update(choose_big_slots(valid_land, xs, ys, info["slots"], info["slot_kinds"]))
    if "room" not in info:
        info["room"] = room_around(valid_land, info["slots"], info["slot_kinds"], xs, ys)
    with open(os.path.join(out_dir, info["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    try:
        overlay_big(base, valid_land, info, xs, ys, os.path.join(out_dir, info["slug"] + "_big.png"))
    except Exception as e:
        log.warning("could not write the big-tower overlay: %s", e)
    log.info("big-tower scan of %s: %d spots %s in %ds", info["slug"], len(info["big_slots"]), info["big_slots"],
             round(time.time() - t0))
    return info


def overlay_big_real(frame, valid_big, big, slot_ok, slots, xs, ys, out_path):
    """Picture for humans: cells where every big tower's ghost was grey (green), the chosen big spots (magenta rings), and
    each ordinary slot (green ring = the big ghosts fit on it, red ring = one of them did not)."""
    img = frame.copy()
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            cv2.circle(img, (x, y), 4 if valid_big[j, i] else 2, (0, 255, 0) if valid_big[j, i] else (0, 0, 255), -1)
    for (x, y), ok in zip(slots, slot_ok):
        cv2.circle(img, (int(x), int(y)), 18, (0, 200, 0) if ok else (0, 0, 220), 3)
    for n, (x, y) in enumerate(big["big_slots"]):
        cv2.circle(img, (x, y), 30, (255, 0, 255), 4)
        cv2.putText(img, "B%d" % n, (x - 16, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.imwrite(out_path, cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))


def add_big_real(game, info, probes, out_dir, land_key=None):
    """The big-tower spots of a map, found with the REAL big towers: run in a Sandbox game of the map (every tower unlocked,
    unlimited money, nothing is bought), attach each of `probes` = [(name, hotkey), ...] in turn - Super Monkey, Monkey Ace,
    Heli Pilot - sweep its ghost over the field and also put it on every ordinary land slot. A cell (or slot) is good for big
    towers only where ALL the ghosts that showed up were grey. The old spots came from a Dart Monkey's ghost plus a guess
    about free ground, and the bot's Monkey Ace was refused on every one of them (Skull Tweak, 4 of 4).
    Stores big_slots / big_aim / room / big_ok / big_grids and big_real=True in maps/<slug>.json and returns the new info.
    Raises RuntimeError if no big ghost showed up at all (the caller counts a try and keeps the old spots)."""
    xs, ys = grid_points()
    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    t0 = time.time()
    slots, kinds = info["slots"], info["slot_kinds"]
    land_idx = [k for k, kd in enumerate(kinds) if kd == "land"]
    land_pts = [tuple(slots[k]) for k in land_idx]
    grids, slot_ok, scanned = {}, [True] * len(slots), []
    for k in range(len(slots)):
        if kinds[k] != "land":
            slot_ok[k] = False

    def fresh_base():
        game.clear_placement()
        game.sleep(0.2)
        return game.frame()

    n_cells = sum(1 for y in ys for x in xs if not in_hud(x, y))
    for name, key in probes:
        out, meta = [], {}
        shot = os.path.join(out_dir, "%s_ghost_%s.png" % (info["slug"], name))
        valid, ok = sweep(game, key, fresh_base(), probe_pts=land_pts, probe_out=out, info_out=meta, shot=shot)
        if not ok:
            log.warning("big-tower scan: no ghost for %s (hotkey %r) - left out", name, key)
            continue
        thr = meta.get("threshold", RED_DELTA)
        note = "" if thr == RED_DELTA else " (the tower has red on itself: red threshold %d instead of %d)" % (thr, RED_DELTA)
        log.info("big-tower scan: %s fits on %d of %d grid cells and %d of %d slots%s", name, int(valid.sum()), n_cells,
                 sum(1 for good in out if good), len(out), note)
        if int(valid.sum()) < max(3, 0.01 * n_cells):
            log.warning("big-tower scan: the %s ghost looks refused on (nearly) every cell - the red test cannot be trusted for it, "
                        "so it is left out of the spots (a picture of the ghost: %s)", name, shot)
            continue
        grids[name] = valid
        scanned.append(name)
        for k, good in zip(land_idx, out):
            slot_ok[k] = slot_ok[k] and bool(good)
    if not grids:
        raise RuntimeError("big-tower scan: none of %s gave a usable ghost" % [n for n, _ in probes])
    if not any(n != "heli_pilot" for n in grids):
        raise RuntimeError("big-tower scan: only the Heli (it flies, it fits nearly anywhere) gave a usable ghost - no ground spots")
    valid_big = np.logical_and.reduce(list(grids.values()))
    if info.get("land_grid"):
        valid_land = grid_from_rows(info["land_grid"])
    elif land_key:
        valid_land, okl = sweep(game, land_key, fresh_base())
        if not okl:
            valid_land = valid_big
    else:
        valid_land = valid_big
    base = fresh_base()
    new = dict(info)
    new.update(choose_big_slots_real(valid_big, valid_land, xs, ys, slots, kinds))
    new["room"] = room_from_big_ghost(info.get("room") or [0] * len(slots), slot_ok, kinds)
    new["big_ok"] = [bool(b) for b in slot_ok]
    new["big_grids"] = {n: grid_to_rows(g) for n, g in grids.items()}
    new["big_towers_scanned"] = scanned
    new["big_real"] = True
    new["big_scanned"] = time.strftime("%Y-%m-%d %H:%M:%S")
    new.pop("big_real_tries", None)
    with open(os.path.join(out_dir, info["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1)
    try:
        overlay_big_real(base, valid_big, new, slot_ok, slots, xs, ys, os.path.join(out_dir, info["slug"] + "_big.png"))
    except Exception as e:
        log.warning("could not write the big-tower overlay: %s", e)
    log.info("big-tower scan of %s with %s: %d spots %s, the big ghosts fit on %d of %d land slots, in %ds", info["slug"],
             "+".join(scanned), len(new["big_slots"]), new["big_slots"], sum(slot_ok), len(land_idx), round(time.time() - t0))
    return new


@actions.labeled("map sweep")
def probe_tower(game, hotkey, pts, base):
    """Attach the tower of `hotkey` and put its ghost on each exact spot of `pts`: a list of bools (True = the ghost is not
    red there, so the tower can be placed). None if the ghost never showed up (key unbound / tower not owned) - a tower that
    fits everywhere looks the same as no ghost, so where the game can tell (the red cancel-X above the shop) that is used."""
    game.clear_placement()
    game.key(hotkey)
    game.sleep(0.35)
    game.move(960, 540)
    game.sleep(0.25)
    if game.placing_calibrated() and game.placing_visible() is not True:
        game.move(900, 500)
        game.sleep(0.4)
        if game.placing_visible() is not True:
            game.cancel_placement()
            return None
    dels = []
    for (x, y) in pts:
        x, y = int(x), int(y)
        if in_hud(x, y) or not (FIELD[0] <= x <= FIELD[2] and FIELD[1] <= y <= FIELD[3]):
            dels.append(None)
            continue
        _hop(game, x, y)
        game.sleep(SETTLE)
        dels.append(_delta_at(game, base, x, y))
    game.cancel_placement()
    seen = [v for v in dels if v is not None]
    thr = red_threshold(seen)
    out = [False if v is None else bool(v < thr) for v in dels]
    if len(seen) >= 8 and not any(out):
        log.warning("tower scan: the ghost looks refused on every one of %d spots - the red test cannot be trusted for this tower, "
                    "so nothing is learnt from it", len(seen))
        return None
    return out


def slot_points(info):
    """Every spot the bot places towers on, in the stage's slot order: the ordinary slots, then the big-tower spots."""
    return [tuple(p) for p in info["slots"]] + [tuple(p) for p in (info.get("big_slots") or [])]


def add_tower_fits(game, info, towers, out_dir):
    """Tower-specific scan: for each (name, hotkey) in `towers`, run in a Sandbox game of the map, put that tower's real ghost
    on every slot (and big spot) and keep where it fitted: info["tower_fit"][name] = [[x, y, 1|0], ...]. A tower whose ghost
    never showed up gets a try counted in info["tower_scan_tries"] (two tries and it is left alone). Saves maps/<slug>.json
    and returns the new info."""
    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    pts = slot_points(info)
    new = dict(info)
    fits = dict(new.get("tower_fit") or {})
    tries = dict(new.get("tower_scan_tries") or {})
    for name, key in towers:
        game.clear_placement()
        game.sleep(0.2)
        base = game.frame()
        res = probe_tower(game, key, pts, base)
        if res is None:
            tries[name] = int(tries.get(name, 0)) + 1
            log.warning("tower scan: no ghost for %s (hotkey %r) - try %d", name, key, tries[name])
            continue
        fits[name] = [[int(x), int(y), 1 if ok else 0] for (x, y), ok in zip(pts, res)]
        log.info("tower scan of %s: %s fits on %d of %d spots (%s)", info["slug"], name, sum(res), len(res),
                 "none" if not any(res) else "all" if all(res) else "slots " + ",".join(str(i) for i, ok in enumerate(res) if ok))
    new["tower_fit"] = fits
    new["tower_scan_tries"] = tries
    new["towers_scanned"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out_dir, info["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1)
    return new


def fit_allow(info, slots):
    """{tower name: [slot numbers where its ghost fitted]} for a stage whose slot list is `slots` (positions, in order). A slot
    the scan never tested (the map's spots changed since) counts as fitting: unknown is not a reason to forbid."""
    allow = {}
    for name, rows in (info.get("tower_fit") or {}).items():
        seen = {(int(x), int(y)): bool(ok) for x, y, ok in rows}
        allow[name] = [i for i, (x, y) in enumerate(slots) if seen.get((int(x), int(y)), True)]
    return allow


def choose_slots(valid_land, valid_water, xs, ys, valid_any=None, keep_water=None):
    """Pure function (unit-tested): turn the validity grids into slots + kinds + a safe click spot. `valid_any` = where an
    amphibious tower (Mermonkey / Ice Monkey) fits: land or water. Whatever it cannot stand on is track, trees or rock.
    `keep_water` cells stay water even when the pond filter would drop them (a circle checked one pixel at a time)."""
    usable = np.ones_like(valid_land, dtype=bool)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if in_hud(x, y):
                usable[j, i] = False
    valid_any = (valid_land | valid_water) if valid_any is None else (valid_any | valid_land | valid_water)
    path = _path_mask(valid_any, usable)
    land = _choose(valid_land & ~valid_water, path, MAX_LAND, MIN_SPACING, xs, ys) if valid_land.any() else []
    valid_pond = real_water(valid_water)
    if keep_water is not None:
        valid_pond = valid_pond | keep_water
    water = _choose(valid_pond, path, MAX_WATER, MIN_SPACING, xs, ys) if valid_pond.any() else []
    slots = [list(map(int, p)) for p in land] + [list(map(int, p)) for p in water]
    kinds = ["land"] * len(land) + ["water"] * len(water)
    # safe click: a valid land cell as far as possible from every slot (clicking it only deselects)
    safe = [1437, 527]
    best = -1.0
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if not valid_land[j, i] or x > 1500:
                continue
            d = min([np.hypot(x - s[0], y - s[1]) for s in slots] or [1e9])
            if d > best:
                best, safe = d, [int(x), int(y)]
    # where a tower that has to be aimed by hand (Dartling) should point: the nearest guessed track cell
    pj, pi = np.nonzero(path)
    pxy = np.array([(xs[i], ys[j]) for j, i in zip(pj, pi)], dtype=np.float32).reshape(-1, 2)
    aim = []
    for sx, sy in slots:
        if len(pxy):
            k = int(np.argmin(np.hypot(pxy[:, 0] - sx, pxy[:, 1] - sy)))
            aim.append([int(pxy[k, 0]), int(pxy[k, 1])])
        else:
            aim.append([int(sx), int(sy)])
    return {"slots": slots, "slot_kinds": kinds, "safe_click": safe, "path_cells": int(path.sum()), "aim": aim,
            "room": room_around(valid_land & ~valid_water, slots, kinds, xs, ys)}


def default_spacing(width, height):
    """(step x, step y, spot gap) in pixels for a screen of this size. Step x is the sideways jump. Step y is the
    jump down to the next row. Spot gap is how far apart the kept tower spots are."""
    sx, sy = float(width) / 1920.0, float(height) / 1080.0
    s = (sx + sy) / 2.0
    step = max(20, int(round(_BASE_STEP * s)))
    return step, step, max(40, int(round(_BASE_SPACING * s)))


def use_spacing(step_x=None, step_y=None, slot_gap=None):
    """Override the sideways jump, the row jump, and the gap between chosen spots for the sweep about to run."""
    global STEP, STEP_X, STEP_Y, MIN_SPACING
    if step_x is not None:
        STEP_X = max(5, int(step_x))
        STEP = STEP_X
    if step_y is not None:
        STEP_Y = max(5, int(step_y))
    elif step_x is not None:
        STEP_Y = STEP_X
    if slot_gap is not None:
        MIN_SPACING = max(40, int(slot_gap))


def _scaled_grid(width, height, step_x=None, step_y=None):
    """The sweep grid for a screen of this size, without touching the globals a live sweep is using.
    `step_x` / `step_y` are the pixel jumps saved with a scan. None uses the usual spacing for this screen.
    A missing `step_y` follows `step_x`, so an older scan that stored one step still lines up."""
    sx, sy = float(width) / 1920.0, float(height) / 1080.0
    s = (sx + sy) / 2.0

    def box(b):
        x0, y0, x1, y1 = b
        return (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    field = box(_BASE_FIELD)
    hud = [box(b) for b in _BASE_HUD]
    usual = max(20, int(round(_BASE_STEP * s)))
    if step_x is None:
        step_x = usual
    else:
        step_x = max(5, int(step_x))
    if step_y is None:
        step_y = step_x
    else:
        step_y = max(5, int(step_y))
    xs = list(range(field[0], field[2] + 1, step_x))
    ys = list(range(field[1], field[3] + 1, step_y))
    return xs, ys, hud, step_x, step_y


def _grid_matches(rows, xs, ys):
    return bool(rows) and len(rows) == len(ys) and all(len(r) == len(xs) for r in rows)


def _hud_hit(x, y, hud):
    return any(a <= x <= c and b <= y <= d for a, b, c, d in hud)


def zone_arrays(info, width, height):
    """Land, water and the grid for a saved scan. None when the scan does not match this screen."""
    saved_x = info.get("step_x", info.get("step"))
    saved_y = info.get("step_y", info.get("step_x", info.get("step")))
    xs, ys, hud, step_x, step_y = _scaled_grid(width, height, saved_x, saved_y)
    rows = info.get("land_grid") or []
    if not _grid_matches(rows, xs, ys) and (saved_x is not None or saved_y is not None):
        xs, ys, hud, step_x, step_y = _scaled_grid(width, height, None, None)
    if not _grid_matches(rows, xs, ys):
        return None
    land = grid_from_rows(rows)
    water_rows = info.get("water_grid")
    if water_rows and len(water_rows) == len(ys) and all(len(r) == len(xs) for r in water_rows):
        water = grid_from_rows(water_rows)
    else:
        water = np.zeros_like(land)
        kinds = info.get("slot_kinds") or []
        for (sx, sy), kind in zip(info.get("slots") or [], kinds):
            if kind != "water":
                continue
            i = int(np.argmin(np.abs(np.asarray(xs) - int(sx))))
            j = int(np.argmin(np.abs(np.asarray(ys) - int(sy))))
            water[j, i] = True
    water = water & ~land
    return land, water, xs, ys, hud, step_x, step_y


def _paint_details(tint, info):
    """One-pixel results from detailed sweeps, drawn on top of the coarse grid."""
    h, w = tint.shape[:2]
    colors = {"L": (70, 170, 55), "W": (220, 150, 40), ".": (45, 45, 180)}
    for det in info.get("details") or []:
        if not isinstance(det, dict):
            continue
        try:
            cx, cy, radius = int(det["cx"]), int(det["cy"]), int(det["r"])
        except (KeyError, TypeError, ValueError):
            continue
        for i, row in enumerate(det.get("rows") or []):
            y = cy - radius + i
            if y < 0 or y >= h or not isinstance(row, str):
                continue
            for k, ch in enumerate(row):
                color = colors.get(ch)
                if color is None:
                    continue
                x = cx - radius + k
                if 0 <= x < w:
                    tint[y, x] = color


def paint_zones(frame, info):
    """The map picture with a tint on top: green land, blue water, red where nothing can be placed.
    None when this scan has no grid for the picture's size."""
    h, w = frame.shape[:2]
    got = zone_arrays(info, w, h)
    if got is None:
        return None
    land, water, xs, ys, hud, step_x, step_y = got
    half_x = max(3, step_x // 2)
    half_y = max(3, step_y // 2)
    tint = frame.copy()
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if _hud_hit(x, y, hud):
                continue
            if water[j, i]:
                color = (220, 150, 40)
            elif land[j, i]:
                color = (70, 170, 55)
            else:
                color = (45, 45, 180)
            cv2.rectangle(tint, (x - half_x, y - half_y), (x + half_x - 1, y + half_y - 1), color, -1)
    _paint_details(tint, info)
    out = cv2.addWeighted(tint, 0.45, frame, 0.55, 0)
    cv2.rectangle(out, (16, 16), (430, 118), (20, 22, 28), -1)
    for n, (label, color) in enumerate((("Land", (70, 170, 55)), ("Water", (220, 150, 40)), ("Obstacle", (45, 45, 180)))):
        y = 44 + n * 28
        cv2.rectangle(out, (28, y - 14), (52, y + 6), color, -1)
        cv2.putText(out, label, (64, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 226, 214), 1, cv2.LINE_AA)
    return out


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_scan(slug):
    path = os.path.join(project_root(), "maps", slug + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _need_scan_path(runs):
    return os.path.join(runs, "_ui", "need_scan.json")


def request_zone_scan(runs, slug, reason):
    """Ask the trainer to sweep this map. Repeated asks do not count as failed sweeps."""
    path = _need_scan_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prev = {}
    try:
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
    except (OSError, ValueError):
        prev = {}
    tries = int(prev.get("tries") or 0) if isinstance(prev, dict) and prev.get("slug") == slug else 0
    payload = {"slug": slug, "reason": reason, "tries": tries, "ts": time.time()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def zone_still_path(slug):
    """The saved tinted picture of a map: green land, blue water, red obstacles, on one screenshot."""
    return os.path.join(project_root(), "maps", slug + "_zones.png")


def write_zone_still(slug, frame, info):
    """Paint the zones onto `frame` and save that still. Returns the path, or None when the grid does not fit."""
    painted = paint_zones(frame, info)
    if painted is None:
        return None
    path = zone_still_path(slug)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.png"
    if not cv2.imwrite(tmp, painted):
        return None
    os.replace(tmp, path)
    return path


_STILL_LOCK = threading.Lock()
_STILL_TRIED = {}


def ensure_zone_still(slug, grab=True):
    """The still for this map. A saved one is reused. The screen is captured once only when no still exists yet."""
    if not slug:
        return None
    info = load_scan(slug)
    if not info or not info.get("land_grid"):
        return None
    path = zone_still_path(slug)
    scan_path = os.path.join(project_root(), "maps", slug + ".json")
    try:
        scan_m = os.path.getmtime(scan_path)
    except OSError:
        scan_m = 0
    try:
        if os.path.isfile(path) and os.path.getmtime(path) >= scan_m - 1:
            return path
    except OSError:
        pass
    if _STILL_TRIED.get(slug) == scan_m:
        return path if os.path.isfile(path) else None
    with _STILL_LOCK:
        try:
            if os.path.isfile(path) and os.path.getmtime(path) >= scan_m - 1:
                return path
        except OSError:
            pass
        frame = None
        if grab:
            try:
                from .game_io import Screen
                screen = Screen()
                try:
                    frame = screen.grab()
                finally:
                    screen.close()
            except Exception as exc:
                log.warning("could not take the map picture: %s", exc)
                frame = None
        painted_path = write_zone_still(slug, frame, info) if frame is not None else None
        if painted_path is None:
            for w, h in ((2880, 1800), (1920, 1080)):
                blank = np.full((h, w, 3), 32, np.uint8)
                painted_path = write_zone_still(slug, blank, info)
                if painted_path:
                    break
        _STILL_TRIED[slug] = scan_m
        return painted_path


def zone_stamp(slug):
    """Modification time of the still, or '' when there is no picture yet."""
    if not slug:
        return ""
    try:
        return "%.3f" % os.path.getmtime(zone_still_path(slug))
    except OSError:
        return ""


def compose_zones(runs, frame, cfg=None):
    """Tint land, water and obstacles on `frame`. A plain backdrop is used when there is no picture.
    Returns (image, ready). ready is false when the saved scan cannot be drawn and a sweep was requested."""
    from .mapswitch import current
    if cfg is None:
        try:
            with open(os.path.join(project_root(), "config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            cfg = {}
    slug, _mode = current(cfg)
    if frame is None:
        screen = (cfg or {}).get("screen") or {}
        w = int(screen.get("w") or 1920)
        h = int(screen.get("h") or 1080)
        frame = np.full((h, w, 3), 32, np.uint8)
    if not slug:
        return None, False
    info = load_scan(slug)
    if not info or not info.get("land_grid"):
        request_zone_scan(runs, slug, "no saved scan")
        return None, False
    painted = paint_zones(frame, info)
    if painted is None:
        request_zone_scan(runs, slug, "saved scan does not match this screen")
        return None, False
    return painted, True


def ensure_zone_scan(env, stop):
    """Before a game: if this map has no zone picture, sweep it while the map is still empty."""
    from .campaign import MODE_BY_ID, extras_count, roster_for, scan_probe_keys
    from .mapswitch import current
    slug, mode_id = current(getattr(env, "cfg", None) or {})
    game = getattr(env, "game", None)
    if not slug or game is None:
        return
    info = load_scan(slug)
    if info and zone_arrays(info, game.screen.w, game.screen.h):
        return
    runs = getattr(getattr(env, "feed", None), "runs", None) or os.path.join(project_root(), "runs")
    path = _need_scan_path(runs)
    prev = {}
    try:
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
    except (OSError, ValueError):
        prev = {}
    tries = int(prev.get("tries") or 0) if isinstance(prev, dict) and prev.get("slug") == slug else 0
    if tries >= 2:
        log.warning("map zones for %s are still missing after %d sweeps", slug, tries)
        return
    if stop is not None and stop.is_set():
        return
    log.info("map zones for %s are missing - sweeping the empty map before this game", slug)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"slug": slug, "reason": "sweeping", "tries": tries + 1, "ts": time.time()}, f)
    mode = MODE_BY_ID.get(mode_id)
    roster = list((getattr(env, "cfg", None) or {}).get("allowed_towers") or [])
    if not roster and mode is not None:
        roster = roster_for(mode, extras_count(0))
    land_key, water_key = scan_probe_keys(roster)
    scan_map(game, land_key, water_key, os.path.join(project_root(), "maps"), slug, amph_keys=())


def overlay(frame, valid_land, valid_water, result, xs, ys, out_path):
    img = frame.copy()
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if valid_water[j, i]:
                cv2.circle(img, (x, y), 4, (255, 128, 0), -1)
            elif valid_land[j, i]:
                cv2.circle(img, (x, y), 4, (0, 255, 0), -1)
            else:
                cv2.circle(img, (x, y), 2, (0, 0, 255), -1)
    for n, ((x, y), kind) in enumerate(zip(result["slots"], result["slot_kinds"])):
        col = (255, 200, 0) if kind == "water" else (255, 255, 255)
        cv2.circle(img, (x, y), 22, col, 3)
        cv2.putText(img, str(n), (x - 10, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    sx, sy = result["safe_click"]
    cv2.drawMarker(img, (sx, sy), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
    cv2.imwrite(out_path, cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))


def circle_rows(cx, cy, radius, step=1):
    """Rows of a filled circle: (y, x0, x1) with x0 and x1 included.

    step is the jump between checks. 1 visits every pixel. A larger step still includes the
    center and every point that many pixels away from it, and skips the ones in between.
    """
    step = max(1, int(step))
    r = max(0, int(radius))
    cx, cy = int(cx), int(cy)
    rows = []
    y_reach = (r // step) * step
    for y in range(cy - y_reach, cy + y_reach + 1, step):
        span = int(np.sqrt(r * r - (y - cy) * (y - cy)))
        x_reach = (span // step) * step
        rows.append((y, cx - x_reach, cx + x_reach))
    return rows


def circle_point_count(radius, step=1):
    """How many points a detailed sweep visits inside a circle of this radius at this jump."""
    step = max(1, int(step))
    return sum((x1 - x0) // step + 1 for _y, x0, x1 in circle_rows(0, 0, radius, step))


def sweep_rows(game, hotkey, base, rows, on_progress=None, label="", step=1, stop_check=None):
    """Walk `rows` with one ghost attached, jumping `step` pixels along each row.

    Returns ({(x, y): can_place}, ok). ok is False when the ghost never showed up. A circle that
    is entirely placeable still counts: the ghost was seen, so 'nothing looked refused' is a real
    result, not a missing tower.
    """
    step = max(1, int(step))
    total = sum((x1 - x0) // step + 1 for _y, x0, x1 in rows)
    game.clear_placement()
    game.key(hotkey)
    game.sleep(0.35)
    mid = rows[len(rows) // 2]
    game.move((mid[1] + mid[2]) // 2, mid[0])
    game.sleep(0.25)
    visible = game.placing_visible() is True if game.placing_calibrated() else None
    if game.placing_calibrated() and visible is not True:
        game.move(960, 540)
        game.sleep(0.4)
        visible = game.placing_visible() is True
        if not visible:
            game.cancel_placement()
            return {}, False
    deltas, coords = [], []
    done = 0
    for j, (y, x0, x1) in enumerate(rows):
        xs = range(x0, x1 + 1, step) if j % 2 == 0 else range(x1, x0 - 1, -step)
        for x in xs:
            done += 1
            if stop_check and stop_check():
                game.cancel_placement()
                return {}, False
            if on_progress and done % 250 == 0:
                on_progress("%s %d of %d checks." % (label, done, total))
            if in_hud(x, y) or not (FIELD[0] <= x <= FIELD[2] and FIELD[1] <= y <= FIELD[3]):
                continue
            _hop(game, x, y)
            game.sleep(SETTLE)
            deltas.append(_delta_at(game, base, x, y))
            coords.append((int(x), int(y)))
    game.cancel_placement()
    if not coords:
        return {}, False
    thr = red_threshold(deltas)
    if int(sum(d >= thr for d in deltas)) == 0 and visible is not True:
        return {}, False
    return {(x, y): bool(d < thr) for (x, y), d in zip(coords, deltas)}, True


def _pack_detail(cx, cy, radius, kinds, step=1):
    """The circle as text rows. W water, L land, . obstacle, space was not checked."""
    r = int(radius)
    rows = []
    for y in range(int(cy) - r, int(cy) + r + 1):
        chars = []
        for x in range(int(cx) - r, int(cx) + r + 1):
            chars.append(kinds.get((x, y), " "))
        rows.append("".join(chars))
    return {"cx": int(cx), "cy": int(cy), "r": r, "step": max(1, int(step)), "rows": rows}


def _vote_detail(land, water, xs, ys, step_x, step_y, kinds):
    """Each grid cell that the circle touched takes the colour most of its checked pixels had.

    Returns the cells that came out water. Those stay water even when the usual pond filter would
    drop a small blob: the circle was checked one pixel at a time.
    """
    voted_water = np.zeros_like(water)
    if not kinds or not len(xs) or not len(ys):
        return voted_water
    xs_a = np.asarray(xs)
    ys_a = np.asarray(ys)
    half_x = max(1, int(step_x) // 2)
    half_y = max(1, int(step_y) // 2)
    votes = {}
    for (x, y), ch in kinds.items():
        i = int(np.argmin(np.abs(xs_a - x)))
        j = int(np.argmin(np.abs(ys_a - y)))
        if abs(int(xs[i]) - x) > half_x or abs(int(ys[j]) - y) > half_y:
            continue
        box = votes.setdefault((j, i), [0, 0, 0])
        box[0 if ch == "L" else 1 if ch == "W" else 2] += 1
    for (j, i), (nl, nw, nb) in votes.items():
        if nw >= nl and nw >= nb and nw > 0:
            water[j, i] = True
            land[j, i] = False
            voted_water[j, i] = True
        elif nl >= nw and nl >= nb and nl > 0:
            land[j, i] = True
            water[j, i] = False
        else:
            land[j, i] = False
            water[j, i] = False
    return voted_water


def scan_circle(game, land_key, water_key, out_dir, slug, cx, cy, radius, on_progress=None, step=1):
    """Check the circle, fold that into the saved grid, and save a new still.

    step 1 checks every pixel. A larger step jumps that many pixels, still through the center.
    The coarse grid cells the circle covers take the majority colour of the points inside them, then the
    tower spots are chosen again. Raises RuntimeError when there is no earlier sweep or a ghost never shows.
    """
    info = load_scan(slug)
    if not info or not info.get("land_grid"):
        raise RuntimeError("Sweep the map first, so there is a grid to fill in.")
    if not land_key or not water_key:
        raise RuntimeError("This mode has no land tower or no water tower to sweep with.")
    radius = int(radius)
    step = max(1, int(step))
    cx, cy = int(cx), int(cy)
    frame = game.frame()
    fit_screen(frame.shape[1], frame.shape[0])
    got = zone_arrays(info, frame.shape[1], frame.shape[0])
    if got is None:
        raise RuntimeError("The saved grid does not match this screen. Sweep the whole map first.")
    land, water, xs, ys, _hud, step_x, step_y = got
    land = land.copy()
    water = water.copy()
    rows = circle_rows(cx, cy, radius, step)
    pace = "one pixel at a time" if step == 1 else "every %d pixels" % step

    def progress(message):
        if on_progress:
            on_progress(message)

    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    still = game.frame()
    progress("Checking land, %s." % pace)
    land_hit, ok = sweep_rows(game, land_key, still, rows, on_progress=progress, label="Land", step=step)
    if not ok:
        raise RuntimeError("No land-tower ghost appeared. Is the game focused, and is the hotkey right?")
    game.clear_placement()
    game.sleep(0.2)
    base = game.frame()
    progress("Checking water, %s." % pace)
    water_hit, ok = sweep_rows(game, water_key, base, rows, on_progress=progress, label="Water", step=step)
    if not ok:
        raise RuntimeError("No boat ghost appeared. Is the water tower unlocked?")
    game.clear_placement()
    game.sleep(0.2)
    still = game.frame()
    kinds = {}
    for (x, y), land_ok in land_hit.items():
        if water_hit.get((x, y)):
            kinds[(x, y)] = "W"
        elif land_ok:
            kinds[(x, y)] = "L"
        else:
            kinds[(x, y)] = "."
    detail = _pack_detail(cx, cy, radius, kinds, step)
    voted_water = _vote_detail(land, water, xs, ys, step_x, step_y, kinds)
    pond = real_water(water) | voted_water
    only_land = land & ~pond
    chosen = choose_slots(only_land, pond, xs, ys, keep_water=voted_water)
    new = dict(info)
    new.update(chosen)
    new["land_grid"] = grid_to_rows(only_land)
    new["water_grid"] = grid_to_rows(pond)
    new["valid_land_cells"] = int(only_land.sum())
    new["valid_water_cells"] = int(pond.sum())
    new["step"] = int(step_x)
    new["step_x"] = int(step_x)
    new["step_y"] = int(step_y)
    new["scanned"] = time.strftime("%Y-%m-%d %H:%M:%S")
    kept = [d for d in (info.get("details") or []) if isinstance(d, dict)]
    new["details"] = (kept + [detail])[-6:]
    if info.get("big_slots"):
        new["big_slots"] = info["big_slots"]
        new["big_aim"] = info.get("big_aim") or info["big_slots"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, slug + ".json"), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1)
    try:
        write_zone_still(slug, still, new)
    except Exception as exc:
        log.warning("could not write the zone picture: %s", exc)
    return new


def scan_map(game, land_key, water_key, out_dir, slug, existing=None, amph_keys=(), step=None, slot_gap=None, step_y=None):
    """Scan the map currently on screen (round 1, nothing placed, no panel open). Returns the result dict
    {slots, slot_kinds, safe_click, water_scanned, ...} and writes <out_dir>/<slug>.json + <slug>_scan.png.
    `existing` = an earlier result for this map: its land slots keep their numbers (the bot's per-slot knowledge is
    indexed by them) and only the water slots of this scan are appended.
    `amph_keys` = hotkeys of towers that fit on land AND water (Mermonkey, Ice Monkey), tried in this order. One of them
    shows everywhere a tower of any kind can stand; the Sub's ghost then says which of those spots are water, and the
    rest is land. Without one (not in this mode / locked / key unset / too poor) a land tower is swept instead."""
    os.makedirs(out_dir, exist_ok=True)
    frame = game.frame()
    fit_screen(frame.shape[1], frame.shape[0])
    use_spacing(step, step_y, slot_gap)
    xs, ys = grid_points()
    game.focus()
    game.clear_placement()
    game.sleep(0.3)
    base = game.frame()
    t0 = time.time()

    def fresh_base():
        game.clear_placement()
        game.sleep(0.2)
        return game.frame()

    valid_any, probe = None, None
    for ak in amph_keys or ():
        va, oka = sweep(game, ak, fresh_base())
        if oka:
            valid_any, probe = va, ak
            log.info("slot scan: the amphibious tower on hotkey %r shows where anything can be placed", ak)
            break
        log.info("slot scan: no ghost for the amphibious tower hotkey %r (not allowed here / locked / key unset)", ak)
    valid_water = np.zeros((len(ys), len(xs)), dtype=bool)
    water_tried = False
    water_ok = False
    if water_key:
        water_tried = True
        vw, water_ok = sweep(game, water_key, fresh_base())
        if water_ok:
            valid_water = vw           # the boat's validity grid says where WATER is
        else:
            log.info("slot scan: the water tower hotkey %r produced no ghost - no water spots on this map (or not unlocked)",
                     water_key)
    if valid_any is not None and water_ok:
        valid_land = valid_any & ~valid_water          # land = anywhere a tower fits that is not water
    else:
        valid_land, ok = sweep(game, land_key, fresh_base())
        if not ok:
            raise RuntimeError("slot scan: no tower ghost appeared for hotkey %r (is the game focused / the hotkey right?)"
                               % land_key)
    res = choose_slots(valid_land, valid_water, xs, ys, valid_any)
    if existing:
        old_aim = existing.get("aim") or [None] * len(existing["slots"])
        land_old = [(s, k, a) for s, k, a in zip(existing["slots"], existing["slot_kinds"], old_aim) if k == "land"]
        water_new = [(s, k, a) for s, k, a in zip(res["slots"], res["slot_kinds"], res["aim"]) if k == "water"]
        keep = land_old + water_new
        res["slots"] = [s for s, _, _ in keep]
        res["slot_kinds"] = [k for _, k, _ in keep]
        res["aim"] = [a if a else list(s) for s, _, a in keep]
        res["safe_click"] = existing.get("safe_click", res["safe_click"])
        res["room"] = room_around(valid_land & ~valid_water, res["slots"], res["slot_kinds"], xs, ys)
    only_land = valid_land & ~valid_water
    res["land_grid"] = grid_to_rows(only_land)
    res["water_grid"] = grid_to_rows(real_water(valid_water))
    if existing and existing.get("big_slots"):
        res["big_slots"], res["big_aim"] = existing["big_slots"], existing.get("big_aim") or existing["big_slots"]
    else:                                              # (an existing map keeps its big spots' numbers: knowledge is indexed by them)
        res.update(choose_big_slots(only_land, xs, ys, res["slots"], res["slot_kinds"]))
    res.update({"slug": slug, "scanned": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0),
                "valid_land_cells": int(valid_land.sum()), "valid_water_cells": int(valid_water.sum()),
                "probe": probe or land_key,
                "step": int(STEP_X),
                "step_x": int(STEP_X),
                "step_y": int(STEP_Y),
                "slot_gap": int(MIN_SPACING),
                "grid_cells": int(valid_land.size),
                "water_scanned": bool(water_tried or (existing or {}).get("water_scanned"))})
    with open(os.path.join(out_dir, slug + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    try:
        overlay(base, valid_land, valid_water, res, xs, ys, os.path.join(out_dir, slug + "_scan.png"))
        overlay_big(base, only_land, res, xs, ys, os.path.join(out_dir, slug + "_big.png"))
    except Exception as e:      # the picture is only for humans
        log.warning("could not write the scan overlay: %s", e)
    try:
        write_zone_still(slug, base, res)
    except Exception as e:
        log.warning("could not write the zone picture: %s", e)
    log.info("slot scan of %s: %d land + %d water slots + %d big-tower spots from %d/%d valid cells in %ds", slug,
             res["slot_kinds"].count("land"), res["slot_kinds"].count("water"), len(res["big_slots"]), res["valid_land_cells"],
             res["grid_cells"], res["seconds"])
    return res
