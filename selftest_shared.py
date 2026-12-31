#!/usr/bin/env python
"""Tests for the shared-play pieces (screen equivalence, file sync, experience pool): python selftest_shared.py"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

PASSED, FAILED = [], []


def test(fn):
    try:
        fn()
        PASSED.append(fn.__name__)
        print("  ok    " + fn.__name__)
    except Exception:
        FAILED.append(fn.__name__)
        print("  FAIL  " + fn.__name__)
        traceback.print_exc()
    return fn


HERE = os.path.dirname(os.path.abspath(__file__))
TESTDATA = os.path.join(HERE, "btd6ai", "testdata", "shared")        # two pictures of the same empty map from two screens


# ===================================================================================================== screen equivalence
def _imgs():
    import cv2
    cam = cv2.imread(os.path.join(TESTDATA, "skull_tweak_2880x1800_half.png"))
    evn = cv2.imread(os.path.join(TESTDATA, "skull_tweak_1920x1080_half.png"))
    assert cam is not None and evn is not None, "test pictures missing"
    return cam, evn


@test
def two_screens_of_the_same_map_are_matched_tightly():
    from btd6ai import screenmap
    cam, evn = _imgs()
    r = screenmap.register(cam, 0.5, evn, 0.5)          # canon = the 2880x1800 screen, local = the 1920x1080 screen
    assert r and r["ok"], r
    assert r["inliers"] >= 50 and r["rms"] < 1.6 and abs(r["rot_deg"]) < 0.3, r
    # the map is drawn ~1.54x larger on the big screen, i.e. the canon -> local scale is ~1/1.54, not 1/1.5
    s = float(np.hypot(r["M"][0][0], r["M"][0][1]))
    assert 0.62 < s < 0.68, s


@test
def the_conversion_is_its_own_inverse_and_the_wrong_picture_is_refused():
    import cv2
    from btd6ai import screenmap
    cam, evn = _imgs()
    ab = screenmap.register(cam, 0.5, evn, 0.5)
    ba = screenmap.register(evn, 0.5, cam, 0.5)
    pts = [[760, 377], [2300, 1637], [240, 197]]
    there = screenmap.apply_pts(ab["M"], pts)
    back = screenmap.apply_pts(ba["M"], there)
    for p, q in zip(pts, back):
        assert abs(p[0] - q[0]) <= 3 and abs(p[1] - q[1]) <= 3, (p, q)
    noise = np.random.default_rng(0).integers(0, 255, size=cam.shape, dtype=np.uint8)
    bad = screenmap.register(cam, 0.5, noise, 0.5)
    assert bad is None or not bad["ok"], bad


@test
def a_full_size_screenshot_gives_the_same_conversion_as_a_half_size_one():
    import cv2
    from btd6ai import screenmap
    cam, evn = _imgs()
    full = cv2.resize(evn, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)         # as if grabbed at 1920x1080
    a = screenmap.register(cam, 0.5, evn, 0.5)
    b = screenmap.register(cam, 0.5, full, 1.0)
    for p in ([760, 377], [2300, 1637], [1400, 900]):
        x = screenmap.apply_pts(a["M"], [p])[0]
        y = screenmap.apply_pts(b["M"], [p])[0]
        # half-size picture pixels are 2 screen px; the two answers are in different units only if the scale were wrong
        assert abs(x[0] - y[0]) <= 4 and abs(x[1] - y[1]) <= 4, (p, x, y)


@test
def canon_spots_keep_their_numbers_and_land_on_the_same_terrain():
    import cv2
    from btd6ai import screenmap
    cam, evn = _imgs()
    info = json.load(open(os.path.join(TESTDATA, "skull_tweak_canon_info.json")))
    canon, jpeg = screenmap.make_canon(info, 2880, 1800, cam, 0.5, made_by="test")
    d = tempfile.mkdtemp()
    screenmap.save_canon(d, "skull_tweak", canon, jpeg)
    c2, ref = screenmap.load_canon(d, "skull_tweak")
    assert c2["info"]["slots"] == info["slots"] and ref is not None
    r = screenmap.register(ref, c2["ref"]["scale"], evn, 0.5)          # a PC matches ITS picture against the stored one
    assert r and r["ok"], r
    local = screenmap.localize_info(c2, r["M"])
    assert len(local["slots"]) == len(info["slots"]) and local["slot_kinds"] == info["slot_kinds"]
    assert len(local["big_slots"]) == len(info["big_slots"]) and len(local["aim"]) == len(info["aim"])
    # all spots are inside this screen's map area, and a spot on the far left of the big screen is on the far left here too
    assert screenmap.off_screen_slots(local, 1920, 1080) == []
    left_big = min(p[0] for p in info["slots"]); left_here = min(p[0] for p in local["slots"])
    assert left_big / 2880.0 < 0.12 and left_here / 1920.0 < 0.14, (left_big, left_here)


@test
def the_converted_spots_apply_to_a_config_with_the_same_numbering():
    from btd6ai import screenmap, mapswitch, campaign as C
    cam, evn = _imgs()
    info = json.load(open(os.path.join(TESTDATA, "skull_tweak_canon_info.json")))
    canon, _ = screenmap.make_canon(info, 2880, 1800, cam, 0.5)
    r = screenmap.register(cam, 0.5, evn, 0.5)
    local = screenmap.localize_info({"info": info}, r["M"])
    cfg_cam, cfg_local = {"hero": None, "game": {"start_money": 650, "start_lives": 200, "first_round": 6, "last_round": 100}}, \
        {"hero": None, "game": {"start_money": 650, "start_lives": 200, "first_round": 6, "last_round": 100}}
    m = C.MAP_BY_SLUG["skull_tweak"]
    mapswitch.apply_scan_slots(cfg_cam, m, info)
    mapswitch.apply_scan_slots(cfg_local, m, local)
    assert len(cfg_cam["slots"]) == len(cfg_local["slots"]) and cfg_cam["slot_kinds"] == cfg_local["slot_kinds"]
    assert cfg_cam["slot_big"] == cfg_local["slot_big"] and cfg_cam["slot_room"] == cfg_local["slot_room"]
    assert cfg_cam["slots"][7] != cfg_local["slots"][7]                    # different pixels ...
    # ... the same place: converting the local pixel back gives the canon pixel
    inv = screenmap.register(evn, 0.5, cam, 0.5)
    back = screenmap.apply_pts(inv["M"], [cfg_local["slots"][7]])[0]
    assert abs(back[0] - cfg_cam["slots"][7][0]) <= 4 and abs(back[1] - cfg_cam["slots"][7][1]) <= 4


class _SpotGame:
    """A fake game window showing this PC's empty map (a full-size picture). An attached tower's ghost is a grey disc with a
    red ring where `ok(key, x, y)` is False."""
    def __init__(self, picture, ok):
        self.pic, self.ok, self.key_now, self.pos = picture, ok, None, (0, 0)
        self.screen = None

    def focus(self): pass
    def sleep(self, s): pass
    def clear_placement(self): self.key_now = None
    def cancel_placement(self): self.key_now = None
    def dismiss_pause(self): pass
    def placing_calibrated(self): return False
    def placing_visible(self): return None
    def state(self, frame=None): return "idle"
    def key(self, k): self.key_now = k
    def move(self, x, y): self.pos = (int(x), int(y))

    def frame(self):
        import cv2
        img = self.pic.copy()
        if self.key_now:
            x, y = self.pos
            cv2.circle(img, (x, y), 22, (150, 150, 150), -1)
            if not self.ok(self.key_now, x, y):
                cv2.circle(img, (x, y), 30, (20, 20, 240), 4)
        return img


def _fake_world(tmp, ok):
    """Patches the real game out: a map that is open and empty, the camera on `evn` at full size."""
    import cv2
    from btd6ai import game_io, mapswitch, campaign as C
    cam, evn = _imgs()
    full = cv2.resize(evn, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    saved = (game_io.Game, mapswitch.ROOT, mapswitch.screen_where, C.is_main_menu, C.is_in_game, C.check_map_identity)
    game_io.Game = lambda cfg, calib, stop: _SpotGame(full, ok)
    mapswitch.ROOT = tmp
    mapswitch.screen_where = lambda *a, **k: "map"
    C.is_main_menu = lambda f: False
    C.is_in_game = lambda f: True
    C.check_map_identity = lambda *a, **k: None

    def undo():
        game_io.Game, mapswitch.ROOT, mapswitch.screen_where, C.is_main_menu, C.is_in_game, C.check_map_identity = saved
    return undo


@test
def adopt_converts_checks_and_applies_the_shared_spots_and_switches_off_the_bad_one():
    import cv2
    from btd6ai import screenmap, mapswitch, campaign as C
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "maps"))
    cam, evn = _imgs()
    info = json.load(open(os.path.join(TESTDATA, "skull_tweak_canon_info.json")))
    canon, jpeg = screenmap.make_canon(info, 2880, 1800, cam, 0.5, made_by="cameron")
    screenmap.save_canon(os.path.join(tmp, "maps"), "skull_tweak", canon, jpeg)
    cfg_path = os.path.join(tmp, "config.json")
    json.dump({"run_name": "skull_tweak__test", "game": {"start_money": 650, "start_lives": 200, "first_round": 6, "last_round": 100},
               "screen": {"w": 1920, "h": 1080}, "slots": [[1, 1]], "hero": None}, open(cfg_path, "w"))
    mode = C.MODE_BY_ID.get("test") or C.MODE_BY_ID["hard_standard"]          # what screenmap.adopt uses for the ghost keys
    roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
    land_key, water_key = C.scan_probe_keys(roster)
    r0 = screenmap.register(cam, 0.5, evn, 0.5)
    target = screenmap.apply_pts(r0["M"], [info["slots"][3]])[0]                    # this PC's version of spot 3
    ok = lambda key, x, y: not (key == land_key and abs(x - target[0]) < 25 and abs(y - target[1]) < 25)
    undo = _fake_world(tmp, ok)
    try:
        got = screenmap.adopt(cfg_path, "skull_tweak")
    finally:
        undo()
    assert got["ok"], got
    assert 3 in got["off"], got
    cfg = json.load(open(cfg_path))
    assert screenmap.shared_state(tmp, "skull_tweak") == (True, got["off"]), screenmap.shared_state(tmp, "skull_tweak")
    screenmap.apply_shared_state(cfg, tmp)
    assert cfg["slot_off"] == got["off"] and cfg["shared_slots"] is True
    assert len(cfg["slots"]) == len(info["slots"]) + len(info["big_slots"]) and cfg["slot_kinds"][:len(info["slot_kinds"])] == info["slot_kinds"]
    xf = json.load(open(os.path.join(tmp, "maps", "skull_tweak.xform.json")))
    assert xf["inliers"] >= 50 and xf["screen"] == [1920, 1080]
    assert os.path.isfile(os.path.join(tmp, "maps", "skull_tweak.json"))
    # the build model on this PC never offers the switched-off spot, whatever tower is asked
    from btd6ai.config import load_config, deep_merge
    from btd6ai.buildmodel import BuildModel, Knowledge
    base = load_config("/nonexistent.json")
    deep_merge(base, {k: v for k, v in cfg.items() if k != "run_name"})
    base["towers"] = base["towers"]
    mdl = BuildModel(base, Knowledge(None), np.random.default_rng(0))
    mdl.reset()
    assert 3 in mdl.slot_off and all(3 not in mdl.free_slots(t) for t in range(mdl.T))


@test
def adopt_refuses_a_screen_that_does_not_match_and_changes_nothing():
    import cv2
    from btd6ai import screenmap, game_io, mapswitch, campaign as C
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "maps"))
    cam, evn = _imgs()
    info = json.load(open(os.path.join(TESTDATA, "skull_tweak_canon_info.json")))
    canon, jpeg = screenmap.make_canon(info, 2880, 1800, cam, 0.5)
    screenmap.save_canon(os.path.join(tmp, "maps"), "skull_tweak", canon, jpeg)
    cfg_path = os.path.join(tmp, "config.json")
    before = {"run_name": "skull_tweak__test", "slots": [[1, 1]], "game": {}}
    json.dump(before, open(cfg_path, "w"))
    undo = _fake_world(tmp, lambda *a: True)
    game_io.Game = lambda cfg, calib, stop: _SpotGame(np.full((1080, 1920, 3), 60, np.uint8), lambda *a: True)     # a menu / black screen
    try:
        got = screenmap.adopt(cfg_path, "skull_tweak")
    finally:
        undo()
    assert not got["ok"] and "match" in got["message"].lower(), got
    assert json.load(open(cfg_path)) == before and not os.path.exists(os.path.join(tmp, "maps", "skull_tweak.json"))



# ===================================================================================================== shared folder sync
def _pc(root, files):
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
    return root


def _read(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as fh:
        return fh.read()


def _two_pcs():
    from btd6ai import sync
    base = tempfile.mkdtemp(prefix="share_")
    a = _pc(os.path.join(base, "evan"), {
        "train.py": "VALUE = 1\n", "btd6ai/rules.py": "X = 1\n", "config.json": '{"screen": {"w": 1920}}',
        "discord_bot.json": '{"token": "SECRET"}', "runs/x/model.npz": "weights",
        "shared_settings.json": json.dumps({"agent": {"lr": 0.0005, "gamma": 0.98}, "hero": {"name": "silas"}})})
    b = _pc(os.path.join(base, "cameron"), {"config.json": '{"screen": {"w": 2880}}', "train.py": "VALUE = 0\n"})
    shared = os.path.join(base, "cloud")
    return sync, base, a, b, sync.Sync(a, shared, "evan"), sync.Sync(b, shared, "cameron"), shared


@test
def sync_shares_code_and_settings_but_never_the_private_files():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    ra = sa.run()
    assert "train.py" in ra["pushed"] and "btd6ai/rules.py" in ra["pushed"] and "shared_settings.json" in ra["pushed"], ra
    code = os.path.join(shared, "code")
    for private in ("config.json", "discord_bot.json", "runs"):
        assert not os.path.exists(os.path.join(code, private)), private + " must stay on its own PC"
    # Cameron's first run: his own train.py differs from the shared one and he has never synced -> kept, not overwritten
    rb = sb.run()
    assert "train.py" in rb["conflicts"] and _read(b, "train.py") == "VALUE = 0\n", rb
    assert _read(b, "btd6ai/rules.py") == "X = 1\n" and rb["restart_needed"]
    assert _read(b, "config.json") == '{"screen": {"w": 2880}}'
    # ... unless he says to take the shared one
    rb2 = sb.run(adopt_shared=True)
    assert _read(b, "train.py") == "VALUE = 1\n", rb2
    assert os.path.isdir(os.path.join(b, ".sync", "backup")), "the file that was replaced is kept"


@test
def sync_an_edit_on_one_pc_arrives_on_the_other_and_two_edits_in_different_places_both_survive():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    sa.run()
    sb.run(adopt_shared=True)
    _pc(a, {"btd6ai/rules.py": "X = 2\n"})                    # Evan changes the code
    sa.run()
    rb = sb.run()
    assert _read(b, "btd6ai/rules.py") == "X = 2\n" and rb["restart_needed"], rb
    # both edit the settings at the same time, different values
    sa_set = json.loads(_read(a, "shared_settings.json")); sa_set["agent"]["lr"] = 0.001
    sb_set = json.loads(_read(b, "shared_settings.json")); sb_set["hero"]["name"] = "quincy"; sb_set["reward_points"] = {"win": 60}
    _pc(a, {"shared_settings.json": json.dumps(sa_set)})
    _pc(b, {"shared_settings.json": json.dumps(sb_set)})
    sa.run()
    rb = sb.run()
    assert not rb["conflicts"], rb
    merged_b = json.loads(_read(b, "shared_settings.json"))
    assert merged_b["agent"]["lr"] == 0.001 and merged_b["hero"]["name"] == "quincy" and merged_b["reward_points"] == {"win": 60}, merged_b
    sa.run()
    assert json.loads(_read(a, "shared_settings.json")) == merged_b, "both PCs end with the same settings file"


@test
def sync_two_edits_of_the_same_python_file_keep_both_versions_and_say_so():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    sa.run()
    sb.run(adopt_shared=True)
    _pc(a, {"btd6ai/rules.py": "X = 'evan'\n"})
    _pc(b, {"btd6ai/rules.py": "X = 'cameron'\n"})
    sa.run()
    rb = sb.run()
    assert "btd6ai/rules.py" in rb["conflicts"], rb
    assert _read(b, "btd6ai/rules.py") == "X = 'cameron'\n", "this PC's file is left alone"
    assert _read(b, ".sync/conflicts/btd6ai/rules.py.theirs") == "X = 'evan'\n"
    assert "CONFLICT" in sb.summary(rb)


@test
def sync_waits_for_files_the_cloud_has_not_finished_copying():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    sa.run()
    sb.run(adopt_shared=True)
    _pc(a, {"btd6ai/rules.py": "X = 3\n", "train.py": "VALUE = 3\n"})
    sa.run()
    with open(os.path.join(shared, "code", "train.py"), "w") as fh:      # the cloud is half-way through this one
        fh.write("VALU")
    rb = sb.run()
    assert rb["incomplete"] == ["train.py"] and _read(b, "btd6ai/rules.py") == "X = 1\n", rb
    with open(os.path.join(shared, "code", "train.py"), "w") as fh:
        fh.write("VALUE = 3\n")
    rb = sb.run()
    assert _read(b, "train.py") == "VALUE = 3\n" and _read(b, "btd6ai/rules.py") == "X = 3\n", rb


@test
def sync_does_not_apply_python_that_does_not_compile_and_never_deletes():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    sa.run()
    sb.run(adopt_shared=True)
    _pc(a, {"btd6ai/rules.py": "def broken(:\n", "train.py": "VALUE = 9\n"})
    sa.run()
    rb = sb.run()
    assert rb["errors"] and _read(b, "btd6ai/rules.py") == "X = 1\n" and _read(b, "train.py") == "VALUE = 1\n", rb
    os.remove(os.path.join(a, "btd6ai", "rules.py"))              # a deleted file is not deleted anywhere else
    _pc(a, {"train.py": "VALUE = 1\n"})
    sa.run()
    sb.run()
    assert os.path.exists(os.path.join(b, "btd6ai", "rules.py"))


@test
def shared_settings_lie_over_this_pcs_config_but_screen_things_stay_local():
    from btd6ai import config
    root = tempfile.mkdtemp(prefix="cfg_")
    json.dump({"run_name": "x__test", "screen": {"w": 2880, "h": 1800}, "episode": {"neighbor_px": 160}},
              open(os.path.join(root, "config.json"), "w"))
    json.dump({"agent": {"lr": 0.002}, "episode": {"neighbor_px": 5, "slot_explore_prob": 0.4}, "screen": {"w": 1},
               "game": {"start_lives": 1}, "reward_points": {"win": 60}}, open(os.path.join(root, "shared_settings.json"), "w"))
    cfg = config.load_config(os.path.join(root, "config.json"))
    assert cfg["agent"]["lr"] == 0.002 and cfg["episode"]["slot_explore_prob"] == 0.4 and cfg["reward_points"] == {"win": 60}
    assert cfg["episode"]["neighbor_px"] == 160 and cfg["screen"]["w"] == 2880, "pixels belong to this PC"
    assert cfg["game"]["start_lives"] != 1, "the game mode is chosen per PC"
    assert "reward_points" not in json.load(open(os.path.join(root, "config.json"))), "never written into config.json"


@test
def reward_values_follow_the_shared_settings_each_game_and_go_back_when_removed():
    sys.path.insert(0, HERE)
    import train
    from btd6ai import scoring
    root = tempfile.mkdtemp(prefix="rw_")
    try:
        f0 = scoring.fingerprint()
        json.dump({"reward_points": {"round": 2, "perfect_round": 2.2, "win": 60}}, open(os.path.join(root, "shared_settings.json"), "w"))
        train._apply_reward(root)
        assert scoring.ROUND == 2.0 and scoring.WIN == 60.0 and scoring.Ledger().add(1) == 2.2, (scoring.ROUND, scoring.WIN)
        assert scoring.fingerprint() != f0
        os.remove(os.path.join(root, "shared_settings.json"))
        train._apply_reward(root)
        assert scoring.ROUND == 1.0 and scoring.WIN == 50.0 and scoring.fingerprint() == f0
    finally:
        scoring.configure({})


# ===================================================================================================== experience pool
def _agent(obs=6, acts=5, cap=300):
    from btd6ai.dqn import DQNAgent
    from btd6ai.config import DEFAULT_CONFIG
    acfg = dict(DEFAULT_CONFIG["agent"]); acfg["replay_size"] = cap; acfg["hidden"] = [8, 8]
    return DQNAgent(obs, acts, acfg, np.random.default_rng(1))


def _play(agent, steps, seed, reward=1.0):
    rng = np.random.default_rng(seed)
    agent.begin_episode()
    for k in range(steps):
        s = rng.random(agent.obs_dim).astype(np.float32); s2 = rng.random(agent.obs_dim).astype(np.float32)
        m2 = rng.random(agent.n_actions) > 0.3
        agent.remember(s, int(rng.integers(agent.n_actions)), reward, s2, m2, k == steps - 1)
    agent.flush()


def _pool_pc(base, name, shared, slug="skull_tweak", canon=b'{"made": 1}'):
    from btd6ai import pool
    root = os.path.join(base, name)
    os.makedirs(os.path.join(root, "maps"), exist_ok=True)
    with open(os.path.join(root, "maps", slug + ".canon.json"), "wb") as fh:
        fh.write(canon)
    cfg = {"sync": {"enabled": True, "dir": shared, "machine": name, "pool": True}, "shared_slots": True,
           "towers": [{"name": "dart_monkey"}, {"name": "boomerang"}]}
    agent = _agent()
    run = os.path.join(root, "runs", "r")
    why = []
    return root, cfg, agent, pool.from_config(cfg, agent, run, slug, "test", root, why), why


@test
def pool_one_pcs_finished_game_becomes_training_data_on_the_other_and_only_once():
    from btd6ai import scoring
    base = tempfile.mkdtemp(prefix="pool_"); shared = os.path.join(base, "cloud")
    _, _, ag_a, pa, _ = _pool_pc(base, "evan", shared)
    _, _, ag_b, pb, _ = _pool_pc(base, "cameron", shared)
    assert pa.fp == pb.fp and pa is not None
    _play(ag_a, 40, 1, reward=2.0)
    f = pa.export_game(ag_a, {"episode": 1})
    assert f and os.path.isfile(f) and not [x for x in os.listdir(os.path.dirname(f)) if x.endswith(".part")]
    assert pa.import_new(ag_a)["games"] == 0, "a PC never reads its own games back"
    got = pb.import_new(ag_b)
    assert got["games"] == 1 and got["transitions"] == 40 and ag_b.replay.n == 40, got
    rows = np.arange(40)
    assert np.allclose(ag_b.replay.s[rows], ag_a.replay.s[rows]) and (ag_b.replay.m2[rows] == ag_a.replay.m2[rows]).all()
    assert np.allclose(ag_b.replay.r[rows], ag_a.replay.r[rows]) and np.allclose(ag_b.replay.g[rows], ag_a.replay.g[rows])
    assert pb.import_new(ag_b)["games"] == 0, "read once"
    # a restart remembers what it already read
    from btd6ai import pool as poolmod
    again = poolmod.Pool(shared, "cameron", pb.fp, pb.detail, pb.state_path)
    assert again.pending() == []


@test
def pool_a_game_scored_differently_or_numbered_differently_is_not_mixed_in():
    from btd6ai import scoring
    base = tempfile.mkdtemp(prefix="pool_"); shared = os.path.join(base, "cloud")
    _, _, ag_a, pa, _ = _pool_pc(base, "evan", shared)
    _play(ag_a, 20, 2)
    pa.export_game(ag_a, {"episode": 1})
    # different spot file (different slot numbering) -> different pile
    _, _, ag_b, pb, _ = _pool_pc(base, "cameron", shared, canon=b'{"made": 2}')
    assert pb.fp != pa.fp and pb.import_new(ag_b)["games"] == 0
    # changed reward -> different pile
    _, _, ag_c, pc, _ = _pool_pc(base, "third", shared)
    try:
        scoring.configure({"win": 99})
        _, _, ag_d, pd, _ = _pool_pc(base, "fourth", shared)
        assert pd.fp != pa.fp and pd.import_new(ag_d)["games"] == 0
    finally:
        scoring.configure({})
    assert pc.import_new(ag_c)["games"] == 1
    # not on the shared spots -> no pool, with a reason
    from btd6ai import pool as poolmod
    why = []
    assert poolmod.from_config({"sync": {"dir": shared}, "towers": []}, ag_a, "x", "skull_tweak", "test", base, why) is None and why


@test
def pool_a_half_copied_file_is_retried_not_lost_and_the_newest_games_win_when_there_is_too_much():
    base = tempfile.mkdtemp(prefix="pool_"); shared = os.path.join(base, "cloud")
    _, _, ag_a, pa, _ = _pool_pc(base, "evan", shared)
    _, _, ag_b, pb, _ = _pool_pc(base, "cameron", shared)
    _play(ag_a, 30, 3); f1 = pa.export_game(ag_a, {"episode": 1})
    time.sleep(1.1)
    _play(ag_a, 30, 4); f2 = pa.export_game(ag_a, {"episode": 2})
    good = open(f2, "rb").read()
    open(f2, "wb").write(good[: len(good) // 2])                     # the cloud has only half of the second one so far
    got = pb.import_new(ag_b)
    assert got["games"] == 1 and got["skipped"] == 1, got
    open(f2, "wb").write(good)
    assert pb.import_new(ag_b)["games"] == 1 and ag_b.replay.n == 60
    # a buffer smaller than the pile keeps the newest
    base2 = tempfile.mkdtemp(prefix="pool_"); shared2 = os.path.join(base2, "cloud")
    _, _, ag1, p1, _ = _pool_pc(base2, "evan", shared2)
    for e in range(1, 5):
        _play(ag1, 100, 10 + e, reward=float(e)); p1.export_game(ag1, {"episode": e}); time.sleep(1.05)
    _, _, ag2, p2, _ = _pool_pc(base2, "cameron", shared2)
    got = p2.import_new(ag2, limit=150)
    assert got["transitions"] == 150 and ag2.replay.n == 150, got
    assert float(np.mean(ag2.replay.r[:150])) > 3.0, "the old games were the ones dropped"



# ===================================================================================================== setup tool
@test
def setup_tool_writes_the_sync_section_keeps_the_rest_and_the_first_settings_hold_no_pixels():
    sys.path.insert(0, HERE)
    import shared
    from btd6ai.config import load_config
    root = tempfile.mkdtemp(prefix="setup_")
    cfgp = os.path.join(root, "config.json")
    json.dump({"run_name": "skull_tweak__test", "screen": {"w": 2880, "h": 1800}, "episode": {"neighbor_px": 160}}, open(cfgp, "w"))
    folder = os.path.join(root, "cloud"); os.makedirs(folder)
    assert shared.check_folder(folder) is None and "does not exist" in shared.check_folder(os.path.join(root, "nope"))
    sec = shared.write_sync_config(cfgp, folder, "cameron")
    raw = json.load(open(cfgp))
    assert raw["sync"]["dir"] == folder and raw["sync"]["machine"] == "cameron" and raw["screen"]["w"] == 2880
    assert os.path.exists(cfgp + ".before_sync") and "sync" not in json.load(open(cfgp + ".before_sync"))
    st = shared.initial_settings(load_config(cfgp))
    assert "agent" in st and "hero" in st and st["reward_points"] == {} and "neighbor_px" not in st["episode"]
    assert not any(k in st for k in ("screen", "regions", "slots", "anchors", "keys", "timing", "game", "run_name"))
    assert shared.ensure_settings(root, load_config(cfgp)) is True and shared.ensure_settings(root, load_config(cfgp)) is False


@test
def the_pc_the_shared_spots_came_from_can_switch_the_numbering_on_and_another_pc_is_refused():
    import cv2
    from btd6ai import screenmap, mapswitch
    tmp = tempfile.mkdtemp(prefix="ref_"); os.makedirs(os.path.join(tmp, "maps"))
    cam, evn = _imgs()
    info = json.load(open(os.path.join(TESTDATA, "skull_tweak_canon_info.json")))
    canon, jpeg = screenmap.make_canon(info, 2880, 1800, cam, 0.5)
    screenmap.save_canon(os.path.join(tmp, "maps"), "skull_tweak", canon, jpeg)
    cfgp = os.path.join(tmp, "config.json")
    json.dump({"run_name": "skull_tweak__test", "slots": [[1, 1]]}, open(cfgp, "w"))
    saved = mapswitch.ROOT
    mapswitch.ROOT = tmp
    try:
        assert not screenmap.use_as_reference(cfgp, "skull_tweak")["ok"], "no local spots yet"
        json.dump(dict(info, slots=[[5, 5]] + info["slots"][1:]), open(os.path.join(tmp, "maps", "skull_tweak.json"), "w"))
        res = screenmap.use_as_reference(cfgp, "skull_tweak")
        assert not res["ok"] and "not the shared" in res["message"], res
        json.dump(info, open(os.path.join(tmp, "maps", "skull_tweak.json"), "w"))
        res = screenmap.use_as_reference(cfgp, "skull_tweak")
        assert res["ok"], res
        assert screenmap.shared_state(tmp, "skull_tweak") == (True, [])
        cfgx = json.load(open(cfgp)); cfgx["run_name"] = "skull_tweak__test"
        screenmap.apply_shared_state(cfgx, tmp)
        assert cfgx["shared_slots"] is True and "slot_off" not in cfgx
        # a new sweep of the map writes a fresh map file: the shared numbering is off again, by itself
        fresh = dict(info); fresh.pop("shared_from", None)
        json.dump(fresh, open(os.path.join(tmp, "maps", "skull_tweak.json"), "w"))
        assert screenmap.shared_state(tmp, "skull_tweak") == (False, [])
    finally:
        mapswitch.ROOT = saved


@test
def the_shipped_shared_spot_file_is_valid_and_matches_a_1080p_picture_without_the_scan_dots():
    import cv2
    from btd6ai import screenmap
    canon, ref = screenmap.load_canon(os.path.join(HERE, "btd6ai", "testdata", "shared", "shipped"), "skull_tweak")
    assert canon and ref is not None and len(canon["info"]["slots"]) == 26 and len(canon["info"]["big_slots"]) == 6
    cam, evn = _imgs()
    full = cv2.resize(evn, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    clean = cv2.bilateralFilter(cv2.medianBlur(full, 7), 7, 40, 7)          # the live game has no scan dots
    fit = screenmap.register(ref, canon["ref"]["scale"], clean, 1.0)
    assert fit and fit["ok"] and fit["inliers"] >= 100 and fit["rms"] < 1.5, fit



# ===================================================================================================== the trainer's side of it
@test
def trainer_hooks_set_up_share_and_learn_between_games_and_never_stop_the_game_when_the_folder_is_broken():
    import logging
    sys.path.insert(0, HERE)
    import train
    from btd6ai import pool as poolmod
    log = logging.getLogger("t")
    base = tempfile.mkdtemp(prefix="hooks_"); shared = os.path.join(base, "cloud")

    def pc(name):
        root = _pc(os.path.join(base, name), {"train.py": "V = 1\n", "maps/skull_tweak.canon.json": '{"made": 1}'})
        cfg = {"run_name": "skull_tweak__test", "shared_slots": True, "towers": [{"name": "dart_monkey"}],
               "sync": {"enabled": True, "dir": shared, "machine": name, "pool": True, "interval_s": 0}}
        return root, cfg, _agent(), os.path.join(root, "runs", "r")
    ra, ca, aa, runa = pc("evan")
    rb, cb, ab, runb = pc("cameron")
    sa, pa = train._shared_setup(ca, aa, runa, ra, log)
    assert sa is not None and pa is not None, "evan is set up"
    _play(aa, 25, 5)
    assert pa.export_game(aa, {"episode": 1})
    sb, pb = train._shared_setup(cb, ab, runb, rb, log)             # cameron's first start: files are pulled, experience comes in
    assert pb is not None and ab.replay.n == 25, (pb, ab.replay.n)
    _play(aa, 15, 6); pa.export_game(aa, {"episode": 2})
    train._shared_tick(sb, pb, ab, rb, log)
    assert ab.replay.n == 40
    # a shared folder that went away must not raise
    shutil_rmtree = __import__("shutil").rmtree
    shutil_rmtree(shared, ignore_errors=True)
    open(shared, "w").write("this is a file now, not a folder")
    train._shared_tick(sb, pb, ab, rb, log)
    sx, px = train._shared_setup(cb, _agent(), runb, rb, log)
    # no folder configured -> no sharing, no error
    cb2 = dict(cb); cb2["sync"] = {"enabled": True, "dir": ""}
    assert train._shared_setup(cb2, _agent(), runb, rb, log) == (None, None)



@test
def sync_a_file_the_other_pc_dropped_from_the_list_by_writing_at_the_same_time_is_listed_again():
    sync, base, a, b, sa, sb, shared = _two_pcs()
    sa.run()
    sb.run(adopt_shared=True)
    _pc(b, {"btd6ai/mine.py": "M = 1\n"})
    sb.run()
    man_path = os.path.join(shared, "code", "MANIFEST.json")
    man = json.load(open(man_path))
    man["files"].pop("btd6ai/mine.py")                      # Evan's write of the list crossed Cameron's and won
    json.dump(man, open(man_path, "w"))
    rb = sb.run()
    assert "btd6ai/mine.py" in rb["pushed"], rb
    ra = sa.run()
    assert _read(a, "btd6ai/mine.py") == "M = 1\n", ra



@test
def the_reward_fingerprint_ignores_comments_but_not_a_changed_point_value():
    from btd6ai import scoring
    f0 = scoring.fingerprint()
    src = open(scoring.__file__.replace(".pyc", ".py")).read()
    tmp = tempfile.mkdtemp(prefix="fp_")
    import importlib.util

    def fp_of(text):
        path = os.path.join(tmp, "scoring.py")
        open(path, "w").write(text)
        spec = importlib.util.spec_from_file_location("scoring_copy", path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        return mod.fingerprint()
    assert fp_of(src) == f0
    assert fp_of(src.replace("ROUND = 1.0", "ROUND = 1.0  # a comment that changes nothing")) == f0
    assert fp_of('"""another description"""\n' + src.split('"""', 2)[2]) == f0, "docstring text does not count"
    assert fp_of(src.replace("WIN = 50.0", "WIN = 55.0")) != f0


print("\n%d passed, %d failed" % (len(PASSED), len(FAILED)))
sys.exit(1 if FAILED else 0)
