"""Troubleshooting snapshot for the desktop panel.

The training process writes runs/_ui/troubleshoot.json and a field PNG. The panel only reads those files.
Last-game towers and the warning log stay up after the trainer stops, and they clear when the next game finishes.
"""
import copy
import json
import os
import time

from btd6ai import winutil
from btd6ai.hudmap import adapt_cfg_to_screen, screen_scale


COLORS = {
    "cash": "yellow",
    "lives": "cyan",
    "round": "white",
    "pops": "orange",
    "panel": "magenta",
    "review": "lime",
    "failed": "red",
}

ERROR_MARKERS = (
    "unreadable",
    "not found",
    "on hold",
    "failed",
    "missing",
    "off the screen",
    "gave up",
)

_SCREEN = None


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
    expected = state.get("placed_towers")
    if expected is None:
        expected = state.get("pops_expected")
    uploaded = state.get("pops_uploaded")
    if expected is not None and uploaded is not None and int(expected) > 0 and int(uploaded) < int(expected):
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


def warning_level(text):
    low = str(text or "").lower()
    if any(marker in low for marker in ERROR_MARKERS):
        return "error"
    return "warning"


def format_warning_log(rows):
    lines = []
    for row in rows or []:
        if isinstance(row, str):
            lines.append(row)
            continue
        stamp = row.get("clock") or row.get("at") or ""
        level = row.get("level") or "warning"
        text = row.get("text") or ""
        lines.append("%s  %s  %s" % (stamp, level, text))
    return lines


def append_warning_log(log, active, texts, now=None):
    """Stack new warnings and errors. The same line is logged again only after it has cleared."""
    log = [dict(row) if isinstance(row, dict) else {"text": str(row), "level": "warning"} for row in (log or [])]
    seen = set(active or [])
    now = time.time() if now is None else float(now)
    clock = time.strftime("%H:%M:%S", time.localtime(now))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    current = []
    for text in texts or []:
        text = str(text)
        current.append(text)
        if text not in seen:
            log.append({
                "at": stamp,
                "clock": clock,
                "level": warning_level(text),
                "text": text,
            })
    return log, current


def tower_lines(rows, finished=False):
    if not rows:
        if finished:
            return ["No towers were placed last game."]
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


def towers_from_env(env):
    model = getattr(env, "model", None) if env is not None else None
    if model is None:
        return []
    rows = []
    recovery = getattr(env, "pop_recovery", None) or {}
    round_now = getattr(env, "rounds_done", getattr(model, "round_now", 0))
    for tw in getattr(model, "towers", []) or []:
        try:
            fact = model.tower_facts(tw, round_now)
        except Exception:
            continue
        targeting = ""
        try:
            targeting = model.target_name(tw)
        except Exception:
            targeting = ""
        seen = getattr(tw, "target_mismatch", None)
        if isinstance(seen, dict) and seen.get("seen"):
            targeting = str(seen.get("seen"))
        slot = fact.get("slot")
        try:
            step = recovery.get(int(slot), "read" if fact.get("pops_known") else "unknown")
        except (TypeError, ValueError):
            step = "read" if fact.get("pops_known") else "unknown"
        rows.append({
            "tower": fact.get("tower"),
            "slot": slot,
            "pops": fact.get("pops"),
            "counter_kind": fact.get("counter_kind") or "pops",
            "total_spent": fact.get("total_spent"),
            "placed_round": fact.get("placed_round"),
            "rounds_owned": fact.get("rounds_owned"),
            "tiers": fact.get("tiers") or [],
            "targeting": targeting,
            "pop_ok": bool(fact.get("pops_known") or fact.get("counter_kind") == "none"),
            "pop_recovery": step,
        })
    return rows


def _cfg_has_reads(cfg):
    regions = (cfg or {}).get("regions") or {}
    return bool(regions.get("money") or regions.get("lives") or regions.get("round") or (cfg or {}).get("pops"))


def _live_cfg(env, game, session, extra, live_w, live_h):
    cfg = getattr(env, "cfg", None) or getattr(game, "cfg", None) or extra.get("cfg") or getattr(session, "cfg", None) or {}
    if not cfg:
        return {}
    cfg = copy.deepcopy(cfg)
    if live_w and live_h:
        try:
            adapt_cfg_to_screen(cfg, live_w, live_h)
        except Exception:
            pass
    return cfg


def _grab_screen():
    global _SCREEN
    try:
        if _SCREEN is None:
            from btd6ai.game_io import Screen
            _SCREEN = Screen()
        return _SCREEN.grab()
    except Exception:
        _SCREEN = None
        return None


def _legend_for(regions):
    return [
        {"name": row["name"], "kind": row["kind"], "color": COLORS["failed"] if row.get("failed") else COLORS.get(row["kind"], "white"),
         "rect": row["rect"], "value": "unreadable" if row.get("failed") else row.get("value")}
        for row in regions
    ]


def collect(runs, env=None, session=None, extra=None):
    """Build the snapshot the Troubleshooting tab reads."""
    extra = extra or {}
    prev = read_snapshot(runs)
    finished = bool(extra.get("game_finished"))
    in_game = bool(
        getattr(session, "in_game", False)
        or extra.get("game_started")
        or extra.get("in_game")
    )
    game = getattr(env, "game", None) if env is not None else None
    window = winutil.game_client_size()
    screen = getattr(game, "screen", None)
    live_w = int(window[0]) if window else int(getattr(screen, "w", 0) or 0)
    live_h = int(window[1]) if window else int(getattr(screen, "h", 0) or 0)
    cfg = _live_cfg(env, game, session, extra, live_w, live_h)
    if not live_w:
        live_w = int((cfg.get("screen") or {}).get("w") or prev.get("screen_width") or 0)
    if not live_h:
        live_h = int((cfg.get("screen") or {}).get("h") or prev.get("screen_height") or 0)
    dpi = winutil.display_dpi()
    live_values = env is not None
    if live_values:
        values = {
            "money": getattr(env, "hud_money", None),
            "lives": getattr(env, "hud_lives", None),
            "round": getattr(env, "hud_round", None),
        }
    else:
        values = dict(prev.get("values") or {"money": None, "lives": None, "round": None})
        for key in extra.get("values") or {}:
            values[key] = extra["values"][key]
    failed = []
    money_ocr = str(getattr(game, "money_ocr", None) or getattr(env, "money_ocr", None) or extra.get("money_ocr") or prev.get("money_ocr") or "")
    if money_ocr == "unreadable":
        failed.append("money")
        values["money"] = "unreadable"
    if _cfg_has_reads(cfg):
        regions = live_regions(cfg, values, failed)
        if not live_values:
            kept = {row.get("name"): row for row in (prev.get("regions") or [])}
            for row in regions:
                old = kept.get(row.get("name"))
                if old is None:
                    continue
                if row.get("value") in (None, "") and old.get("value") not in (None, ""):
                    row["value"] = old.get("value")
                if old.get("failed") and row.get("value") in (None, "", "unreadable"):
                    row["failed"] = True
        legend = _legend_for(regions)
    else:
        regions = list(prev.get("regions") or [])
        legend = list(prev.get("legend") or [])
        if not values:
            values = dict(prev.get("values") or {})
    last_game = extra.get("last_game")
    if last_game is None:
        last_game = getattr(session, "last_game_towers", None) or getattr(env, "last_game_towers", None)
    if finished and not last_game:
        last_game = towers_from_env(env)
        if env is not None:
            try:
                env.last_game_towers = list(last_game or [])
            except Exception:
                pass
    if extra.get("kept_previous_game"):
        towers = list(prev.get("towers") or last_game or [])
        finished_game = bool(prev.get("finished_game") or towers)
    elif finished or extra.get("last_game") is not None:
        towers = list(last_game or [])
        finished_game = True
    elif last_game:
        towers = list(last_game)
        finished_game = True
    else:
        towers = list(prev.get("towers") or [])
        finished_game = bool(prev.get("finished_game"))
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
        "money_rect": _money_rect(cfg) if cfg else prev.get("checks", {}).get("money_rect"),
        "lives_rect": list((cfg.get("regions") or {}).get("lives") or []) or None,
        "round_rect": list((cfg.get("regions") or {}).get("round") or []) or None,
        "cash_required_failed": bool(getattr(game, "cash_unreadable", False) or getattr(env, "cash_unreadable", False)),
        "cash_tried": getattr(game, "cash_tried", None) or getattr(env, "cash_tried", None),
        "panel_covers_cash": bool(getattr(game, "panel_covered_cash", False)),
        "money_ocr": money_ocr or "ok",
        "opening_cash": getattr(env, "opening_cash", None) if env is not None else extra.get("opening_cash", prev.get("opening_cash")),
        "game_started": bool(in_game or finished),
        "distributed": session is not None,
        "alignment_status": getattr(session, "alignment_status", "") if session is not None else extra.get("alignment_status"),
        "disabled_slots": len(getattr(session, "disabled_slots", []) or []) if session is not None else extra.get("disabled_slots"),
        "pop_review": bool(getattr(env, "_end_pops_read", False)),
        "pop_crop_off_screen": bool(getattr(env, "pop_crop_off_screen", False)),
        "pops_expected": extra.get("pops_expected", getattr(env, "pops_expected", None) if env is not None else prev.get("checks", {}).get("pops_expected")),
        "pops_uploaded": (
            len(towers) if extra.get("kept_previous_game")
            else extra.get("pops_uploaded", getattr(session, "pops_uploaded", None) if session is not None else prev.get("checks", {}).get("pops_uploaded"))
        ),
        "placed_towers": len(towers),
        "heartbeat_age": heartbeat_age,
        "current_model_id": ((getattr(session, "active", None) or {}).get("model_id") if session is not None else ""),
        "active_model_id": ((getattr(session, "active", None) or {}).get("model_id") if session is not None else ""),
        "start_loop": start_loop,
        "server_held": bool(getattr(session, "server_held", False)) if session is not None else False,
        "pop_required_failed": bool(getattr(env, "pops_unknown", 0)),
        "debug_frames": _debug_exists(("money_unreadable_", "pops_", "review_miss_")),
        "scale": list(screen_scale(cfg) if cfg else (1.0, 1.0)),
    }
    current_log = list(prev.get("current_warning_log") or [])
    warning_active = list(prev.get("warning_active") or [])
    warning_log = list(prev.get("warning_log") or [])
    if in_game or finished:
        current_log, warning_active = append_warning_log(current_log, warning_active, evaluate(state))
    if finished:
        warning_log = current_log
        current_log = []
        warning_active = []
        displayed = warning_log
    elif warning_log or finished_game:
        displayed = warning_log
    else:
        displayed = current_log
    warning_lines = format_warning_log(displayed)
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
    if frame is None:
        frame = _grab_screen()
    if frame is not None:
        try:
            import cv2
            cv2.imwrite(picture, frame)
        except Exception:
            picture = prev.get("screenshot") or (picture if os.path.isfile(picture) else "")
    else:
        picture = prev.get("screenshot") or (picture if os.path.isfile(picture) else "")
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
        "towers": towers,
        "tower_lines": tower_lines(towers, finished=finished_game),
        "warnings": warning_lines,
        "warning_lines": warning_lines,
        "warning_log": warning_log,
        "current_warning_log": current_log,
        "warning_active": warning_active,
        "finished_game": finished_game,
        "checks": state,
        "legend": legend,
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
