"""Troubleshooting snapshot for the desktop panel.

The training process writes runs/_ui/troubleshoot.json and a field PNG. The panel only reads those files.
"""
import json
import os
import time

from btd6ai import winutil
from btd6ai.hudmap import screen_scale


COLORS = {
    "cash": "yellow",
    "lives": "cyan",
    "round": "white",
    "pops": "orange",
    "panel": "magenta",
    "review": "lime",
    "failed": "red",
}


def ui_dir(runs):
    path = os.path.join(runs, "_ui")
    os.makedirs(path, exist_ok=True)
    return path


def snapshot_path(runs):
    return os.path.join(ui_dir(runs), "troubleshoot.json")


def picture_path(runs):
    return os.path.join(ui_dir(runs), "troubleshoot.png")


def _rect_on_screen(rect, width, height):
    if not rect or width <= 0 or height <= 0:
        return False
    x, y, w, h = [int(v) for v in rect]
    return w > 0 and h > 0 and x < width and y < height and x + w > 0 and y + h > 0


def _money_rect(cfg):
    rect = list((cfg.get("regions") or {}).get("money") or [])
    if len(rect) != 4:
        return None
    return rect


def _pop_rects(cfg):
    pc = cfg.get("pops") or {}
    y, h = int(pc.get("y") or 0), int(pc.get("h") or 0)
    half = int(pc.get("half_w") or 0)
    out = []
    for side in ("left", "right"):
        cx = pc.get(side + "_cx")
        if cx is None:
            continue
        out.append({
            "name": "pop counter %s" % side,
            "kind": "pops",
            "rect": [int(cx) - half, y, half * 2, h],
        })
    bar_y, bar_h = int(pc.get("bar_y") or 0), int(pc.get("bar_h") or 0)
    for side in ("left", "right"):
        cx = pc.get(side + "_cx")
        if cx is None:
            continue
        out.append({
            "name": "panel title %s" % side,
            "kind": "panel",
            "rect": [int(cx) - 140, bar_y, 280, bar_h],
        })
    review = pc.get("review") or {}
    for key, label in (("open", "Review Map"), ("open_alt", "Review Map alt"), ("back", "Continue / back")):
        pt = review.get(key)
        if not pt or len(pt) < 2:
            continue
        out.append({
            "name": label,
            "kind": "review",
            "rect": [int(pt[0]) - 40, int(pt[1]) - 40, 80, 80],
        })
    return out


def live_regions(cfg, values=None, failed=None):
    """Every live read rectangle after HUD scaling, with the latest value or unreadable."""
    values = values or {}
    failed = set(failed or [])
    regions = []
    labels = (("money", "cash", "cash"), ("lives", "lives", "lives"), ("round", "HUD round", "round"))
    for key, name, kind in labels:
        rect = (cfg.get("regions") or {}).get(key)
        if not rect:
            continue
        item = {
            "name": name,
            "kind": kind,
            "rect": [int(v) for v in rect],
            "value": values.get(key),
            "failed": key in failed or values.get(key) in (None, "unreadable"),
        }
        regions.append(item)
    for row in _pop_rects(cfg):
        row = dict(row)
        row["value"] = values.get(row["name"])
        row["failed"] = row["name"] in failed
        regions.append(row)
    return regions


def _debug_exists(prefixes):
    folder = "debug"
    if not os.path.isdir(folder):
        return False
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    for name in names:
        low = name.lower()
        if not low.endswith(".png"):
            continue
        if any(low.startswith(prefix) for prefix in prefixes):
            return True
    return False


def evaluate(state):
    """Warning lines for a person at this PC. A failed check stays until the next success clears it."""
    warnings = []
    width = int(state.get("screen_width") or 0)
    height = int(state.get("screen_height") or 0)
    sent_w = int(state.get("heartbeat_width") or width or 0)
    sent_h = int(state.get("heartbeat_height") or height or 0)
    window_found = bool(state.get("window_found"))
    if not window_found:
        warnings.append("Game window was not found. Open Bloons TD 6 on this PC and leave the play window visible.")
    elif sent_w and sent_h and (width != sent_w or height != sent_h):
        warnings.append(
            "Game window is %dx%d, but the heartbeat sent %dx%d. Check that the trainer is reading the live window after DPI awareness."
            % (width, height, sent_w, sent_h))
    dpi = state.get("dpi")
    hud_dpi = state.get("hud_dpi")
    if dpi and hud_dpi and int(dpi) != int(hud_dpi):
        warnings.append(
            "Display scale is %s DPI, but HUD boxes were converted with %s DPI. Restart the trainer after Windows scale is settled."
            % (dpi, hud_dpi))
    cfg_w = int(state.get("cfg_width") or 0)
    cfg_h = int(state.get("cfg_height") or 0)
    if window_found and cfg_w and cfg_h and (cfg_w != width or cfg_h != height):
        warnings.append(
            "HUD conversion used %dx%d while the live window is %dx%d. Check the screen size the trainer measured."
            % (cfg_w, cfg_h, width, height))
    money_rect = state.get("money_rect")
    if money_rect and not _rect_on_screen(money_rect, width or cfg_w, height or cfg_h):
        warnings.append("Cash crop is off the screen. Check that the money region still covers the cash digits.")
    if state.get("cash_required_failed"):
        tried = state.get("cash_tried") or "closing the panel, widening the crop, and opening and closing the pause menu"
        warnings.append(
            "Cash unreadable after %s. Check that the money region still covers the cash digits." % tried)
    lives_rect = state.get("lives_rect")
    round_rect = state.get("round_rect")
    screen_w, screen_h = width or cfg_w, height or cfg_h
    if lives_rect and not _rect_on_screen(lives_rect, screen_w, screen_h):
        warnings.append("Lives crop is off the screen. Check the lives region.")
    if round_rect and not _rect_on_screen(round_rect, screen_w, screen_h):
        warnings.append("Round crop is off the screen. Check the round region.")
    if state.get("panel_covers_cash"):
        warnings.append(
            "An upgrade panel covered the cash crop during a required cash read. The trainer tried to close the panel first.")
    if str(state.get("money_ocr") or "") == "unreadable":
        warnings.append(
            "Cash stayed unreadable. The trainer closed the panel, tried a wider crop, and opened and closed the pause menu.")
    opening = state.get("opening_cash")
    if state.get("game_started") and opening is not None:
        try:
            cash = int(opening)
        except (TypeError, ValueError):
            cash = None
        if cash is not None and 0 < cash < 100:
            warnings.append(
                "Opening cash was $%d, which is not a plausible Test balance. Test starts at $650. Check the cash crop."
                % cash)
    if state.get("distributed") and str(state.get("alignment_status") or "") != "verified":
        warnings.append(
            "Alignment is not verified (%s). Disabled slots: %s."
            % (state.get("alignment_status") or "waiting", state.get("disabled_slots")))
    elif state.get("distributed"):
        # Alignment is verified; the disabled-slot count is still reported on the tab.
        pass
    if state.get("pop_review") and state.get("pop_crop_off_screen"):
        warnings.append("Pop crop for the open panel side is off the screen during pop review.")
    expected = state.get("pops_expected")
    uploaded = state.get("pops_uploaded")
    if expected is not None and uploaded is not None and int(uploaded) < int(expected):
        warnings.append(
            "Last finished game uploaded %s pop rows for %s placed towers. Every placed tower needs a row, even when the count is unknown."
            % (uploaded, expected))
    if state.get("distributed"):
        age = state.get("heartbeat_age")
        if age is None or float(age) > 15:
            warnings.append("Server heartbeat is not fresh. Check the Server tab and the network link.")
        current = str(state.get("current_model_id") or "")
        active = str(state.get("active_model_id") or "")
        if current and active and current != active:
            warnings.append(
                "Trainer is on model %s, but the server published %s. Download the current model before the next game."
                % (active, current))
        if state.get("start_loop"):
            warnings.append(
                "/games/start is being retried in a loop. One start is sent per game, then the trainer waits for the upload.")
        if state.get("server_held"):
            warnings.append("The server has put this trainer on hold. A person has to unhold it before games continue.")
    if (state.get("cash_required_failed") or state.get("pop_required_failed")) and not state.get("debug_frames"):
        warnings.append(
            "Debug frames are missing for the latest unreadable cash or pop read. Check the debug folder after the next failed read.")
    return warnings


def tower_lines(rows):
    if not rows:
        return ["No game has finished since the panel started."]
    lines = []
    for row in rows:
        pops = row.get("pops")
        pops_text = "unknown" if pops is None else str(pops)
        targeting = row.get("targeting") or ""
        recovery = row.get("pop_recovery") or ("read" if row.get("pop_ok") else "unknown")
        unknown = []
        if pops is None:
            unknown.append("pops")
        if not targeting and row.get("targeting_unknown"):
            unknown.append("targeting")
        lines.append(
            "%s  slot %s  %s %s  kind %s  spent $%s  placed r%s  owned %s  tiers %s  target %s  pop %s  unknown %s"
            % (
                row.get("tower") or "?",
                row.get("slot"),
                row.get("counter_kind") or "pops",
                pops_text,
                row.get("counter_kind") or "pops",
                row.get("total_spent") if row.get("total_spent") is not None else "?",
                row.get("placed_round"),
                row.get("rounds_owned"),
                "".join(str(x) for x in (row.get("tiers") or [])),
                targeting or "—",
                recovery,
                ", ".join(unknown) if unknown else "none",
            )
        )
    return lines


def collect(runs, env=None, session=None, extra=None):
    """Build the snapshot the Troubleshooting tab reads."""
    extra = extra or {}
    game = getattr(env, "game", None) if env is not None else None
    cfg = getattr(env, "cfg", None) or getattr(game, "cfg", None) or extra.get("cfg") or {}
    window = winutil.game_client_size()
    screen = getattr(game, "screen", None)
    live_w = int(window[0]) if window else int(getattr(screen, "w", 0) or (cfg.get("screen") or {}).get("w") or 0)
    live_h = int(window[1]) if window else int(getattr(screen, "h", 0) or (cfg.get("screen") or {}).get("h") or 0)
    dpi = winutil.display_dpi()
    values = {
        "money": getattr(env, "hud_money", None) if env is not None else None,
        "lives": getattr(env, "hud_lives", None) if env is not None else None,
        "round": getattr(env, "hud_round", None) if env is not None else None,
    }
    failed = []
    money_ocr = str(getattr(game, "money_ocr", None) or getattr(env, "money_ocr", None) or extra.get("money_ocr") or "")
    if money_ocr == "unreadable":
        failed.append("money")
        values["money"] = "unreadable"
    regions = live_regions(cfg, values, failed)
    last_game = extra.get("last_game") or getattr(session, "last_game_towers", None) or getattr(env, "last_game_towers", None)
    heartbeat_age = None
    if session is not None and getattr(session, "last_heartbeat", ""):
        try:
            from btd6ai.dist.protocol import parse_time
            stamp = parse_time(session.last_heartbeat)
            if stamp is not None:
                heartbeat_age = max(0.0, time.time() - stamp.timestamp())
        except Exception:
            heartbeat_age = None
    start_loop = bool(getattr(session, "start_loop", False)) if session is not None else False
    state = {
        "screen_width": live_w,
        "screen_height": live_h,
        "heartbeat_width": live_w,
        "heartbeat_height": live_h,
        "window_found": bool(window) or bool(screen and getattr(screen, "w", 0)),
        "dpi": dpi,
        "hud_dpi": dpi,
        "cfg_width": int((cfg.get("screen") or {}).get("w") or 0),
        "cfg_height": int((cfg.get("screen") or {}).get("h") or 0),
        "money_rect": _money_rect(cfg),
        "lives_rect": list((cfg.get("regions") or {}).get("lives") or []) or None,
        "round_rect": list((cfg.get("regions") or {}).get("round") or []) or None,
        "cash_required_failed": bool(getattr(game, "cash_unreadable", False) or getattr(env, "cash_unreadable", False)),
        "cash_tried": getattr(game, "cash_tried", None) or getattr(env, "cash_tried", None),
        "panel_covers_cash": bool(getattr(game, "panel_covered_cash", False)),
        "money_ocr": money_ocr or "ok",
        "opening_cash": getattr(env, "opening_cash", None) if env is not None else extra.get("opening_cash"),
        "game_started": bool(getattr(session, "in_game", False) or extra.get("game_started")),
        "distributed": session is not None,
        "alignment_status": getattr(session, "alignment_status", "") if session is not None else extra.get("alignment_status"),
        "disabled_slots": len(getattr(session, "disabled_slots", []) or []) if session is not None else extra.get("disabled_slots"),
        "pop_review": bool(getattr(env, "_end_pops_read", False)),
        "pop_crop_off_screen": bool(getattr(env, "pop_crop_off_screen", False)),
        "pops_expected": getattr(env, "pops_expected", None) if env is not None else extra.get("pops_expected"),
        "pops_uploaded": getattr(session, "pops_uploaded", None) if session is not None else extra.get("pops_uploaded"),
        "heartbeat_age": heartbeat_age,
        "current_model_id": ((getattr(session, "active", None) or {}).get("model_id") if session is not None else ""),
        "active_model_id": ((getattr(session, "active", None) or {}).get("model_id") if session is not None else ""),
        "start_loop": start_loop,
        "server_held": bool(getattr(session, "server_held", False)) if session is not None else False,
        "pop_required_failed": bool(getattr(env, "pops_unknown", 0)),
        "debug_frames": _debug_exists(("money_unreadable_", "pops_", "review_miss_")),
        "scale": list(screen_scale(cfg) if cfg else (1.0, 1.0)),
    }
    warnings = evaluate(state)
    picture = picture_path(runs)
    frame = None
    if game is not None:
        try:
            frame = game.frame()
        except Exception:
            frame = None
    if frame is None:
        kept = getattr(env, "_field_frame", None) if env is not None else None
        frame = kept
    if frame is not None:
        try:
            import cv2
            cv2.imwrite(picture, frame)
        except Exception:
            picture = ""
    else:
        picture = picture if os.path.isfile(picture) else ""
    payload = {
        "ts": time.time(),
        "screenshot": picture,
        "screen_width": live_w,
        "screen_height": live_h,
        "dpi": dpi,
        "regions": regions,
        "values": values,
        "money_ocr": state["money_ocr"],
        "opening_cash": state["opening_cash"],
        "towers": list(last_game or []),
        "tower_lines": tower_lines(last_game),
        "warnings": warnings,
        "checks": state,
        "legend": [
            {"name": row["name"], "kind": row["kind"], "color": COLORS["failed"] if row.get("failed") else COLORS.get(row["kind"], "white"),
             "rect": row["rect"], "value": "unreadable" if row.get("failed") else row.get("value")}
            for row in regions
        ],
    }
    path = snapshot_path(runs)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)
    return payload


def read_snapshot(runs):
    path = snapshot_path(runs)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
