"""Change the map and mode the single-map trainer will play.

The panel calls this with the mouse free. It looks at the screen first. A map that is
already open is left open. The home page is where Play, the map card and the mode are
clicked. When the map itself changed it sweeps where towers can stand. A saved brain
for the new map and mode is what the next Start loads. A map with no brain yet gets
one then, copied from the default algorithm.
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def catalog():
    from . import campaign as C
    maps = [{"slug": m["slug"], "name": m["name"]} for m in C.MAPS]
    modes = []
    for m in list(C.MODES) + [C.TEST_MODE]:
        if m.get("test"):
            label = "Test · play the game on screen"
        else:
            label = "%s · %s" % (m["diff"].title(), m["name"])
        modes.append({
            "id": m["id"],
            "name": label,
            "supported": m.get("supported", True) is not False,
        })
    return maps, modes


def load_config(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("config.json is not an object")
    return data


def save_config(path, cfg):
    from .hudmap import for_disk
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(for_disk(cfg), f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def current(cfg):
    """(map slug, mode id) from run_name, or (None, None) when it is not a campaign pair."""
    from . import campaign as C
    run = str((cfg or {}).get("run_name") or "")
    modes = list(C.MODES) + [C.TEST_MODE]
    for mode in sorted(modes, key=lambda m: len(m["id"]), reverse=True):
        suffix = "__" + mode["id"]
        if run.endswith(suffix):
            slug = run[: -len(suffix)]
            if slug in C.MAP_BY_SLUG:
                return slug, mode["id"]
    return None, None


def menu_clicks(m, mode, w, h):
    """Play -> map card -> difficulty -> mode, in real screen pixels."""
    from . import campaign as C
    clicks = []

    def add(pt, wait):
        x, y = C.px(pt[0], pt[1], w, h)
        clicks.append({"type": "click", "x": int(x), "y": int(y), "wait": wait})

    add(C.PLAY_BTN, 3.5)
    if m["page"] > 0:
        add((C.DOT0_X + C.DOT_DX * m["page"], C.DOT_Y), 1.6)
    add((C.CARD_X[m["col"]], C.CARD_Y[m["row"]]), 2.5)
    add(C.DIFF_BTN[mode["diff"]], 2.5)
    add(mode["node"], 4.0)
    return clicks


def apply_to_config(cfg, m, mode, hud, info, screen):
    """Point config at this map and mode. `info` is a slot-scan result, or None to keep the current spots."""
    from . import campaign as C
    money, lives, first, last = hud
    roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
    if info is not None:
        ov = C.stage_overrides(m, mode, hud, info, None, cfg, roster=roster)
        cfg["slots"] = ov["slots"]
        cfg["slot_kinds"] = ov["slot_kinds"]
        cfg["safe_click"] = ov["safe_click"]
        for key in ("slot_aim", "slot_room", "slot_gate", "slot_cat", "slot_big", "slot_allow"):
            if key in ov:
                cfg[key] = ov[key]
        cfg.pop("slot_off", None)
        label = ov["game"]["label"]
        played = ov["game"]["max_round"]
    else:
        played = int(last) - int(first) + 1
        if mode.get("test"):
            label = "%s - Test (rounds %d-%d, %d played, %d lives, $%d, as on screen)" % (
                m["name"], first, last, played, lives, money)
        else:
            label = "%s - %s - %s (rounds %d-%d, %d played, %d lives, $%d)" % (
                m["name"], mode["diff"].title(), mode["name"], first, last, played, lives, money)
    if mode.get("test"):
        played = int(last) - int(first) + 1
        label = "%s - Test (rounds %d-%d, %d played, %d lives, $%d, as on screen)" % (
            m["name"], first, last, played, lives, money)
    game = cfg.setdefault("game", {})
    game["max_round"] = int(played)
    game["start_lives"] = int(lives)
    game["start_money"] = int(money)
    game["cost_mult"] = mode["cost_mult"]
    game["first_round"] = int(first)
    game["last_round"] = int(last)
    game["label"] = label
    game["fresh_launch"] = True
    game["test"] = bool(mode.get("test"))
    if not game["test"]:
        game.pop("test", None)
    game["continuous"] = bool(mode.get("continuous"))
    from .rounds import set_for_mode
    game["mode_id"] = mode["id"]
    game["round_set"] = set_for_mode(mode["id"])
    game["round_alt"] = game["round_set"] == "alt"
    if mode["id"] == "easy_deflation":
        game["spend_all_first"] = True
    else:
        game.pop("spend_all_first", None)
    cfg["run_name"] = C.run_name(m["slug"], mode["id"])
    cfg["allowed_towers"] = roster
    hero = cfg.get("hero")
    if isinstance(hero, dict):
        hero["cost"] = C.hero_cost(mode["cost_mult"])
    screen = screen or cfg.get("screen") or {}
    w = int(screen.get("w") or 1920)
    h = int(screen.get("h") or 1080)
    click_mode = C.MODE_BY_ID["hard_standard"] if mode.get("test") else mode
    clicks = menu_clicks(m, click_mode, w, h)
    reset = cfg.setdefault("reset", {})
    reset["from_menu"] = clicks
    victory = list(reset.get("victory") or [])
    reset["victory"] = (victory[:2] if len(victory) >= 2 else []) + clicks
    return cfg["run_name"], label


def _backup_slots(cfg, maps_dir, slug):
    if not slug or not cfg.get("slots"):
        return
    os.makedirs(maps_dir, exist_ok=True)
    path = os.path.join(maps_dir, slug + "_kept.json")
    payload = {
        "slug": slug,
        "slots": cfg.get("slots"),
        "slot_kinds": cfg.get("slot_kinds"),
        "safe_click": cfg.get("safe_click"),
        "slot_aim": cfg.get("slot_aim"),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def _sweep(game, m, mode, maps_dir):
    from . import campaign as C
    from . import slotscan
    roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
    land_key, water_key = C.scan_probe_keys(roster)
    return slotscan.scan_map(game, land_key, water_key, maps_dir, m["slug"], existing=None, amph_keys=())


def screen_where(is_home, in_game, state):
    """'home', 'map', or 'other'.

    The home page is the main menu. A game that is already up — the settings cog, the round's
    Play button, or the pause menu — is 'map'. Defeat, victory and every other screen are
    'other', and those still go back to the home page.
    """
    if is_home:
        return "home"
    if state in ("defeat", "victory", "reward"):
        return "other"
    if in_game or state in ("idle", "paused"):
        return "map"
    return "other"


def _kept_opening(cfg, mode_id, old_mode):
    """Start money, lives and rounds already saved for this mode, or None."""
    if old_mode != mode_id:
        return None
    game = (cfg or {}).get("game") or {}
    try:
        return (int(game["start_money"]), int(game["start_lives"]), int(game["first_round"]), int(game["last_round"]))
    except (KeyError, TypeError, ValueError):
        return None


def _write_switch(runs, **payload):
    from . import livefeed
    path = livefeed.switch_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload["ts"] = time.time()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def switch(config_path, runs, slug, mode_id, stop_check=None, on_status=None):
    """Open the map and, when the map changed, sweep tower spots. Saves config.json.

    Returns a dict with ok, message, run, label. Raises nothing for a locked mode or a
    failed sweep: those come back as ok False. UserStop is re-raised.
    """
    from . import campaign as C
    from .envbase import UserStop
    from .game_io import Game

    def status(message, phase="working", **extra):
        _write_switch(runs, phase=phase, message=message, ok=phase == "done", **extra)
        if on_status:
            on_status(message)

    slug = str(slug or "").strip()
    mode_id = str(mode_id or "").strip()
    m = C.MAP_BY_SLUG.get(slug)
    mode = C.MODE_BY_ID.get(mode_id)
    if m is None or mode is None:
        status("Pick a map and a mode.", phase="error")
        return {"ok": False, "message": "Pick a map and a mode."}
    if mode.get("supported", True) is False:
        message = "%s is not set up to be played by the bot yet." % mode["name"]
        status(message, phase="error")
        return {"ok": False, "message": message}

    cfg = load_config(config_path)
    old_slug, old_mode = current(cfg)
    run = C.run_name(slug, mode_id)
    maps_dir = os.path.join(ROOT, "maps")
    same = old_slug == slug and old_mode == mode_id
    if same:
        message = "Already on %s. Start training when you want it to play." % cfg.get("game", {}).get("label", run)
        status(message, phase="done", run=run, label=cfg.get("game", {}).get("label", ""), map_name=m["name"],
               mode_name="%s · %s" % (mode["diff"].title(), mode["name"]))
        return {"ok": True, "message": message, "run": run, "label": cfg.get("game", {}).get("label", ""), "same": True}

    try:
        game = Game(cfg, os.path.join(ROOT, "calibration"), stop_check or (lambda: False))
        nav = C.Navigator(game)
        frame = game.frame()
        where = screen_where(C.is_main_menu(frame), C.is_in_game(frame), game.state(frame))
        hud = None
        if where == "map":
            if game.state(frame) == "paused":
                game.dismiss_pause()
                frame = game.frame()
            try:
                C.check_map_identity(frame, slug, maps_dir)
            except C.CampaignError as exc:
                if mode.get("test"):
                    status("%s Opening Hard Standard instead." % exc)
                else:
                    status("%s Going to the home page to open it." % exc)
            else:
                if mode.get("test"):
                    try:
                        hud = nav.read_playing_hud()
                    except C.CampaignError as exc:
                        status("Could not read the game on screen (%s). Opening Hard Standard." % exc)
                    else:
                        status("%s is already open. Test mode will play it as it is (%d lives, $%d, round %d)."
                               % (m["name"], hud[1], hud[0], hud[2]))
                else:
                    lives = game.read_lives(default=None)
                    lives_ok = lives is not None and (bool(mode.get("one_life")) == (int(lives) <= 1))
                    if not lives_ok:
                        status("The game on screen is not %s. Going to the home page to open it." % mode["name"])
                    else:
                        rr = game.read_round_range()
                        opening = bool(rr) and rr[0] in C.Navigator.REAL_FIRST_ROUNDS
                        if opening:
                            status("%s is already open. Leaving it there." % m["name"])
                            hud = nav.read_hud()
                            C.check_hud_matches_mode(mode, hud)
                        else:
                            kept = _kept_opening(cfg, mode_id, old_mode)
                            if kept is not None:
                                status("%s is already open, past the first round. Leaving it there." % m["name"])
                                hud = kept
                            else:
                                status("%s is open, but not at the start of %s. Going to the home page for a fresh game."
                                       % (m["name"], mode["name"]))
        elif where == "home":
            if mode.get("test"):
                status("No game is on screen. Opening Hard Standard. The mouse is in use.")
            else:
                status("On the home page. Opening %s, %s. The mouse is in use." % (m["name"], mode["name"]))
        else:
            if mode.get("test"):
                status("Not in a game. Opening Hard Standard. The mouse is in use.")
            else:
                status("Not on the home page or in a game. Opening %s from the home page. The mouse is in use." % m["name"])
        if hud is None:
            launch_mode = C.MODE_BY_ID["hard_standard"] if mode.get("test") else mode
            nav.launch(m, launch_mode, idle_timeout=45)
            if mode.get("test"):
                hud = nav.read_playing_hud()
            else:
                hud = nav.read_hud()
                C.check_hud_matches_mode(mode, hud)
            C.check_map_identity(game.frame(), slug, maps_dir)
        info = None
        if old_slug != slug:
            _backup_slots(cfg, maps_dir, old_slug)
            status("Sweeping %s for tower spots and obstacles. This takes a few minutes." % m["name"])
            info = _sweep(game, m, mode, maps_dir)
        run, label = apply_to_config(cfg, m, mode, hud, info, cfg.get("screen"))
        save_config(config_path, cfg)
    except UserStop:
        status("Map switch cancelled.", phase="error")
        raise
    except Exception as exc:
        message = "Could not switch to %s: %s" % (m["name"], exc)
        status(message, phase="error")
        return {"ok": False, "message": message}

    has_brain = os.path.isfile(os.path.join(runs, run, "model.npz"))
    if has_brain:
        brain = "The saved brain for this map will load the next time you press Start."
    else:
        brain = "This map has no brain yet. The next Start creates one from the default algorithm."
    spots = ""
    if info is not None:
        kinds = cfg.get("slot_kinds") or []
        spots = " Saved %d tower spots (%d land, %d water)." % (
            len(kinds), kinds.count("land"), kinds.count("water"))
    elif old_slug == slug:
        spots = " Tower spots stay as they were; only the mode changed."
    message = "%s. %s%s" % (label, brain, spots)
    status(message, phase="done", run=run, label=label, map_name=m["name"],
           mode_name="%s · %s" % (mode["diff"].title(), mode["name"]))
    try:
        flag = os.path.join(runs, "_ui", "map_switched")
        os.makedirs(os.path.dirname(flag), exist_ok=True)
        with open(flag, "w", encoding="utf-8") as fh:
            fh.write(slug + "\n")
    except OSError:
        pass
    return {"ok": True, "message": message, "run": run, "label": label, "created": not has_brain}


def sweep_path(runs):
    return os.path.join(runs, "_ui", "sweep.json")


def _write_sweep(runs, **payload):
    path = sweep_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload["ts"] = time.time()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def apply_scan_slots(cfg, m, info):
    """Copy a fresh sweep's tower spots into the config. Money, lives and the mode are left as they are."""
    from . import campaign as C
    mode = C.MODE_BY_ID.get("hard_standard")
    game = cfg.get("game") or {}
    hud = (
        int(game.get("start_money") or 0),
        int(game.get("start_lives") or 1),
        int(game.get("first_round") or 1),
        int(game.get("last_round") or 40),
    )
    ov = C.stage_overrides(m, mode, hud, info, None, cfg)
    cfg["slots"] = ov["slots"]
    cfg["slot_kinds"] = ov["slot_kinds"]
    cfg["safe_click"] = ov["safe_click"]
    for key in ("slot_aim", "slot_room", "slot_gate", "slot_cat", "slot_big", "slot_allow"):
        if key in ov:
            cfg[key] = ov[key]
    cfg.pop("slot_off", None)             # new spots: nothing is switched off until they are checked on this screen


def rescan(config_path, runs, slug, step_x, step_y, slot_gap, stop_check=None, on_status=None):
    """Sweep the map that is already on screen and save a new still of it.

    The cursor walks the map. Step x is the sideways jump, step y the jump to the next row.
    The map should be empty. Returns a dict with ok and message. UserStop is re-raised.
    """
    from . import campaign as C
    from . import slotscan
    from .envbase import UserStop
    from .game_io import Game

    def status(message, phase="working", **extra):
        _write_sweep(runs, phase=phase, message=message, ok=phase == "done", **extra)
        if on_status:
            on_status(message)

    slug = str(slug or "").strip()
    m = C.MAP_BY_SLUG.get(slug)
    if m is None:
        status("Pick a map.", phase="error")
        return {"ok": False, "message": "Pick a map."}
    try:
        step_x = max(5, int(step_x))
        step_y = max(5, int(step_y))
        slot_gap = max(40, int(slot_gap))
    except (TypeError, ValueError):
        status("The steps and the spot gap need to be numbers.", phase="error")
        return {"ok": False, "message": "The steps and the spot gap need to be numbers."}

    cfg = load_config(config_path)
    maps_dir = os.path.join(ROOT, "maps")
    try:
        game = Game(cfg, os.path.join(ROOT, "calibration"), stop_check or (lambda: False))
        frame = game.frame()
        where = screen_where(C.is_main_menu(frame), C.is_in_game(frame), game.state(frame))
        if where != "map":
            message = "Open %s first. The sweep uses the map that is on screen, and it should be empty." % m["name"]
            status(message, phase="error")
            return {"ok": False, "message": message}
        if game.state(frame) == "paused":
            game.dismiss_pause()
            frame = game.frame()
        try:
            C.check_map_identity(frame, slug, maps_dir)
        except C.CampaignError as exc:
            status(str(exc), phase="error")
            return {"ok": False, "message": str(exc)}
        status("Sweeping %s. Step x %d px, step y %d px, spot gap %d px. The mouse is in use."
               % (m["name"], step_x, step_y, slot_gap))
        mode_id = current(cfg)[1]
        mode = C.MODE_BY_ID.get(mode_id) or C.MODE_BY_ID["hard_standard"]
        roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
        land_key, water_key = C.scan_probe_keys(roster)
        info = slotscan.scan_map(
            game, land_key, water_key, maps_dir, slug, existing=None, amph_keys=(),
            step=step_x, step_y=step_y, slot_gap=slot_gap)
        if current(cfg)[0] == slug:
            apply_scan_slots(cfg, m, info)
            save_config(config_path, cfg)
        moved = C.retire_runs(runs, slug)
    except UserStop:
        status("Sweep cancelled.", phase="error")
        raise
    except Exception as exc:
        message = "Could not sweep %s: %s" % (m["name"], exc)
        status(message, phase="error")
        return {"ok": False, "message": message}

    kinds = info.get("slot_kinds") or []
    aside = ""
    if moved:
        aside = " The saved brain was set aside, because the spots are in new places."
    message = "Swept %s: %d land and %d water spots, step x %d, step y %d, gap %d.%s" % (
        m["name"], kinds.count("land"), kinds.count("water"), step_x, step_y, slot_gap, aside)
    status(message, phase="done", map_name=m["name"])
    return {"ok": True, "message": message}


def rescan_detail(config_path, runs, slug, cx, cy, radius, stop_check=None, on_status=None, step=1):
    """Check a circle on the map that is already on screen.

    step 1 checks every pixel. A larger step jumps that many pixels between checks.

    The map should already have been swept, and it should be empty. Returns a dict with ok and message.
    UserStop is re-raised.
    """
    from . import campaign as C
    from . import slotscan
    from .envbase import UserStop
    from .game_io import Game

    def status(message, phase="working", **extra):
        _write_sweep(runs, phase=phase, message=message, ok=phase == "done", **extra)
        if on_status:
            on_status(message)

    slug = str(slug or "").strip()
    m = C.MAP_BY_SLUG.get(slug)
    if m is None:
        status("Pick a map.", phase="error")
        return {"ok": False, "message": "Pick a map."}
    try:
        cx, cy, radius, step = int(cx), int(cy), int(radius), int(step)
    except (TypeError, ValueError):
        status("The circle needs a center and a radius.", phase="error")
        return {"ok": False, "message": "The circle needs a center and a radius."}
    if radius < 1:
        status("The circle radius has to be at least 1 pixel.", phase="error")
        return {"ok": False, "message": "The circle radius has to be at least 1 pixel."}
    if step < 1:
        status("Detail step has to be at least 1 pixel.", phase="error")
        return {"ok": False, "message": "Detail step has to be at least 1 pixel."}

    cfg = load_config(config_path)
    maps_dir = os.path.join(ROOT, "maps")
    try:
        game = Game(cfg, os.path.join(ROOT, "calibration"), stop_check or (lambda: False))
        frame = game.frame()
        where = screen_where(C.is_main_menu(frame), C.is_in_game(frame), game.state(frame))
        if where != "map":
            message = "Open %s first. The detailed sweep uses the map that is on screen, and it should be empty." % m["name"]
            status(message, phase="error")
            return {"ok": False, "message": message}
        if game.state(frame) == "paused":
            game.dismiss_pause()
            frame = game.frame()
        try:
            C.check_map_identity(frame, slug, maps_dir)
        except C.CampaignError as exc:
            status(str(exc), phase="error")
            return {"ok": False, "message": str(exc)}
        status("Detailed sweep of %s. Circle radius %d at (%d, %d), every %d pixel(s). The mouse is in use."
               % (m["name"], radius, cx, cy, step))
        mode_id = current(cfg)[1]
        mode = C.MODE_BY_ID.get(mode_id) or C.MODE_BY_ID["hard_standard"]
        roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
        land_key, water_key = C.scan_probe_keys(roster)
        info = slotscan.scan_circle(
            game, land_key, water_key, maps_dir, slug, cx, cy, radius,
            on_progress=lambda msg: status(msg), step=step)
        if current(cfg)[0] == slug:
            apply_scan_slots(cfg, m, info)
            save_config(config_path, cfg)
        moved = C.retire_runs(runs, slug)
    except UserStop:
        status("Detailed sweep cancelled.", phase="error")
        raise
    except Exception as exc:
        message = "Could not run the detailed sweep on %s: %s" % (m["name"], exc)
        status(message, phase="error")
        return {"ok": False, "message": message}

    kinds = info.get("slot_kinds") or []
    aside = ""
    if moved:
        aside = " The saved brain was set aside, because the spots are in new places."
    message = "Detailed sweep of %s: %d land and %d water spots, circle radius %d, every %d pixel(s).%s" % (
        m["name"], kinds.count("land"), kinds.count("water"), radius, step, aside)
    status(message, phase="done", map_name=m["name"])
    return {"ok": True, "message": message}
