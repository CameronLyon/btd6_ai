"""Convert calibration-screen clicks to the screen the game is on now.

BTD6 does not keep one pixel layout. It picks a HUD arrangement from the window's
aspect ratio, then scales that arrangement with the window:

    width/height < 1.545   4:3     tower shop on the bottom
    width/height < 1.709   16:10   tower shop on the right
    otherwise              16:9    tower shop on the right

2880x1800 is 16:10. 1920x1280 is 1.50, so the game treats it as 4:3. A settings
click saved at x=2385 is off a 1920-wide screen, and a plain copy of the 16:10
picture is the wrong layout.

Inside one bucket the HUD keeps the same arrangement, so a calibration point is
the same fraction of the live screen. Map art is placed on its own; distributed
play still measures that placement from the empty map. When the bucket changes,
the converted points are the starting click, and the settings gear, Restart, and
confirm buttons are still taken from the picture when they are visible.

The file on disk stays in the calibration screen's pixels. Only the in-memory
config used to play is converted.
"""
import copy
import logging

log = logging.getLogger("hudmap")

# BTD6 Mod Helper AspectRatios.From: the game's own cutovers.
TALL_CUTOFF = 1.545
WIDE_CUTOFF = 1.709

_POINT_LISTS = ("slots", "slot_aim", "big_slots", "big_aim")
_RUNTIME = ("screen_calibrated", "_hud_live")


def aspect_bucket(w, h):
    """The layout BTD6 uses for this window: '4:3', '16:10', or '16:9'."""
    ratio = float(w) / float(h)
    if ratio < TALL_CUTOFF:
        return "4:3"
    if ratio < WIDE_CUTOFF:
        return "16:10"
    return "16:9"


def _pair(screen):
    screen = screen or {}
    return int(screen.get("w") or 0), int(screen.get("h") or 0)


def map_xy(x, y, sx, sy):
    return int(round(float(x) * sx)), int(round(float(y) * sy))


def map_rect(rect, sx, sy):
    x, y, w, h = [float(v) for v in rect]
    x1, y1 = map_xy(x, y, sx, sy)
    x2, y2 = map_xy(x + w, y + h, sx, sy)
    return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]


def _map_point(pt, sx, sy):
    if not pt or len(pt) < 2:
        return pt
    x, y = map_xy(pt[0], pt[1], sx, sy)
    return [x, y]


def _map_steps(steps, sx, sy):
    out = []
    for step in steps or []:
        item = dict(step)
        if item.get("type", "click") != "key" and "x" in item and "y" in item:
            item["x"], item["y"] = map_xy(item["x"], item["y"], sx, sy)
        out.append(item)
    return out


def _scale_pixels(cfg, sx, sy):
    """Rewrite every calibration pixel in `cfg` by (sx, sy). Distances use the same factors."""
    regions = cfg.get("regions")
    if isinstance(regions, dict):
        cfg["regions"] = {name: map_rect(rect, sx, sy) for name, rect in regions.items() if rect}

    anchors = cfg.get("anchors")
    if isinstance(anchors, dict):
        scaled = {}
        for name, spec in anchors.items():
            item = dict(spec)
            if item.get("rect"):
                item["rect"] = map_rect(item["rect"], sx, sy)
            if "pad" in item:
                item["pad"] = max(4, int(round(float(item["pad"]) * (sx + sy) / 2.0)))
            scaled[name] = item
        cfg["anchors"] = scaled

    for key in _POINT_LISTS:
        pts = cfg.get(key)
        if pts:
            cfg[key] = [_map_point(pt, sx, sy) for pt in pts]

    if cfg.get("safe_click"):
        cfg["safe_click"] = _map_point(cfg["safe_click"], sx, sy)

    if cfg.get("never_click"):
        cfg["never_click"] = [map_rect(rect, sx, sy) for rect in cfg["never_click"]]

    reset = cfg.get("reset")
    if isinstance(reset, dict):
        reset = dict(reset)
        for key, seq in list(reset.items()):
            if key.endswith("_alt") and isinstance(seq, list):
                reset[key] = [_map_steps(item, sx, sy) for item in seq]
            elif isinstance(seq, list) and seq and isinstance(seq[0], dict):
                reset[key] = _map_steps(seq, sx, sy)
            elif key == "popup_ok" and seq:
                reset[key] = _map_point(seq, sx, sy)
        cfg["reset"] = reset

    pops = cfg.get("pops")
    if isinstance(pops, dict):
        pops = copy.deepcopy(pops)
        for key, axis in (("y", sy), ("h", sy), ("bar_y", sy), ("bar_h", sy),
                          ("left_cx", sx), ("right_cx", sx), ("half_w", sx)):
            if key in pops:
                pops[key] = max(1, int(round(float(pops[key]) * axis)))
        if pops.get("safe_x"):
            pops["safe_x"] = [map_xy(pops["safe_x"][0], 0, sx, sy)[0], map_xy(pops["safe_x"][1], 0, sx, sy)[0]]
        if pops.get("safe_y"):
            pops["safe_y"] = [map_xy(0, pops["safe_y"][0], sx, sy)[1], map_xy(0, pops["safe_y"][1], sx, sy)[1]]
        if isinstance(pops.get("tower_dx"), dict):
            pops["tower_dx"] = {name: int(round(float(dx) * sx)) for name, dx in pops["tower_dx"].items()}
        review = pops.get("review")
        if isinstance(review, dict):
            review = dict(review)
            for key in ("open", "open_alt", "back"):
                if review.get(key):
                    review[key] = _map_point(review[key], sx, sy)
            pops["review"] = review
        cfg["pops"] = pops

    prices = cfg.get("upgrade_prices")
    if isinstance(prices, dict):
        prices = dict(prices)
        if prices.get("rows"):
            prices["rows"] = [map_xy(0, y, sx, sy)[1] for y in prices["rows"]]
        for key, axis in (("dx", sx), ("half_w", sx), ("half_h", sy)):
            if key in prices:
                prices[key] = max(1, int(round(float(prices[key]) * axis)))
        cfg["upgrade_prices"] = prices

    for tower in cfg.get("towers") or []:
        if tower.get("pop_dx"):
            tower["pop_dx"] = int(round(float(tower["pop_dx"]) * sx))

    episode = cfg.get("episode")
    if isinstance(episode, dict) and episode.get("neighbor_px"):
        episode = dict(episode)
        episode["neighbor_px"] = max(1, int(round(float(episode["neighbor_px"]) * (sx + sy) / 2.0)))
        cfg["episode"] = episode


def adapt_cfg_to_screen(cfg, live_w, live_h):
    """Convert `cfg` from its calibration screen to `live_w` x `live_h`.

    Safe to call more than once. Returns True when the pixels were converted.
    """
    live_w, live_h = int(live_w), int(live_h)
    if live_w <= 0 or live_h <= 0:
        return False
    if cfg.get("_hud_live") == [live_w, live_h]:
        return False
    cal_w, cal_h = _pair(cfg.get("screen_calibrated") or cfg.get("screen"))
    if cal_w <= 0 or cal_h <= 0:
        cfg["screen"] = {"w": live_w, "h": live_h}
        return False
    if (cal_w, cal_h) == (live_w, live_h) and not cfg.get("screen_calibrated"):
        return False
    if cfg.get("screen_calibrated") and _pair(cfg.get("screen")) == (live_w, live_h):
        cfg["_hud_live"] = [live_w, live_h]
        return False

    # A second live size starts from the calibration pixels, not from the previous conversion.
    if cfg.get("screen_calibrated"):
        restored = for_disk(cfg)
        cfg.clear()
        cfg.update(restored)
        cal_w, cal_h = _pair(cfg.get("screen"))

    sx, sy = live_w / float(cal_w), live_h / float(cal_h)
    _scale_pixels(cfg, sx, sy)
    cfg["screen_calibrated"] = {"w": cal_w, "h": cal_h}
    cfg["screen"] = {"w": live_w, "h": live_h}
    cfg["_hud_live"] = [live_w, live_h]
    cal_bucket = aspect_bucket(cal_w, cal_h)
    live_bucket = aspect_bucket(live_w, live_h)
    log.info("screen %dx%d -> %dx%d: clicks scaled by %.4f, %.4f (%s layout -> %s layout)",
             cal_w, cal_h, live_w, live_h, sx, sy, cal_bucket, live_bucket)
    if cal_bucket != live_bucket:
        log.warning("BTD6 uses the %s layout at %dx%d and the %s layout at %dx%d. "
                    "The tower shop moves between the side and the bottom, so map spots still need "
                    "the empty-map alignment on this screen.",
                    cal_bucket, cal_w, cal_h, live_bucket, live_w, live_h)
    return True


def for_disk(cfg):
    """The config in calibration-screen pixels, without the runtime conversion keys."""
    cal = cfg.get("screen_calibrated")
    live_w, live_h = _pair(cfg.get("screen"))
    if not cal or live_w <= 0 or live_h <= 0:
        out = cfg
        if any(k in cfg for k in _RUNTIME):
            out = copy.deepcopy(cfg)
            for key in _RUNTIME:
                out.pop(key, None)
        return out
    cal_w, cal_h = _pair(cal)
    out = copy.deepcopy(cfg)
    _scale_pixels(out, cal_w / float(live_w), cal_h / float(live_h))
    out["screen"] = {"w": cal_w, "h": cal_h}
    for key in _RUNTIME:
        out.pop(key, None)
    return out


def screen_scale(cfg):
    """(sx, sy) from the calibration screen to the live screen. (1, 1) when they match."""
    cal_w, cal_h = _pair(cfg.get("screen_calibrated") or cfg.get("screen"))
    live_w, live_h = _pair(cfg.get("screen"))
    if cal_w <= 0 or cal_h <= 0 or live_w <= 0 or live_h <= 0:
        return 1.0, 1.0
    return live_w / float(cal_w), live_h / float(cal_h)
