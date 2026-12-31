"""Acceptance checks for the distributed trainer. No game window and no network beyond 127.0.0.1.

    python selftest_distributed.py
"""
import base64
import copy
import io
import json
import os
import shutil
import tempfile
import threading
import time
import zipfile

import numpy as np

from btd6ai.buildmodel import BuildModel, Knowledge
from btd6ai.campaign import TOWER_LIST
from btd6ai.config import DEFAULT_CONFIG
from btd6ai.dist.archive import MAX_REPLAY_ROWS, build_zip, episode_arrays, knowledge_delta, write_zip
from btd6ai.dist.cache import MapCache
from btd6ai.dist.controls import validate_exploration
from btd6ai.dist.geometry import alignment_problems, click_rounded, field_for_screen, map_uv
from btd6ai.dist.protocol import CONTRACT, compatibility_errors, fingerprint
from btd6ai.dist.recorder import GameRecorder
from btd6ai.dqn import DQNAgent
from btd6ai.heroes import hero_by_id, tower_spec
from mock_server import MockServer


def check(cond, text):
    if not cond:
        raise AssertionError(text)


def names():
    return [t["name"] for t in TOWER_LIST] + ["silas"]


def geometry():
    slots = [{"i": i, "u": round(i / 32.0, 6), "v": 0.25} for i in range(32)]
    body = {
        "map_id": "skull_tweak",
        "revision": 1,
        "field": {"left": 100, "top": 50, "width": 1600, "height": 900},
        "reference_screen": {"w": 1920, "h": 1080},
        "slots": slots,
        "land": [], "water": [], "paths": [], "obstacles": [], "boundaries": [], "restrictions": [],
    }
    return json.loads(json.dumps(body))


def positions(geo):
    return [(float(row["u"]), float(row["v"])) for row in geo["slots"]]


def contract_fingerprint(geo):
    return fingerprint("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8)


def contract_cfg(base_url, runs_name="skull_tweak__test"):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["towers"] = [dict(t) for t in TOWER_LIST]
    cfg["towers"].append(tower_spec(hero_by_id("silas"), True))
    cfg["slots"] = [[20 + i * 10, 40] for i in range(32)]
    cfg["screen"] = {"w": 1920, "h": 1080}
    cfg["run_name"] = runs_name
    cfg["game"]["mode_id"] = "test"
    cfg["game"]["test"] = True
    cfg["distributed"] = {
        "enabled": True,
        "base_url": base_url,
        "map_id": "skull_tweak",
        "mode": "test",
        "hero": "",
        "display_name": "same-name",
        "allow_offline_cache": True,
        "background": False,
        "fast_retry": True,
        "max_attempts": 2,
        "heartbeat_s": 5,
    }
    return cfg


def make_brain(cfg, path):
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    check(model.obs_dim == CONTRACT["obs_dim"], "obs %s" % model.obs_dim)
    check(model.n_actions == CONTRACT["n_actions"], "actions %s" % model.n_actions)
    check(model.T == 28 and model.n_slots == 32, "shape %s %s" % (model.T, model.n_slots))
    agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(1))
    replay = path + ".replay.npz"
    agent.save(path, replay)
    with open(path, "rb") as fh:
        blob = fh.read()
    return model, agent, blob


class Tiny:
    def __init__(self, model):
        self.model = model
        self.money = 650
        self.lives = 200
        self.rounds_done = 4
        self.game = None
        self.ledger = type("L", (), {"as_dict": lambda self: {"total": 4.0, "won": False, "lost": False}})()


def publish(server, cfg, geo, blob, version=None, hero="silas"):
    body = {
        "map_id": "skull_tweak",
        "fingerprint": contract_fingerprint(geo),
        "hero": hero,
        "mode": "test",
        "revision": 1,
        "model_b64": base64.b64encode(blob).decode("ascii"),
        "knowledge": {"place_cost": {"dart_monkey": 215}},
        "geometry": geo,
    }
    if version is not None:
        body["version"] = version
    status, reply, _hdr = _post(server, "/api/v1/admin/publish", body)
    check(status == 200, reply)
    return reply


def _post(server, path, body):
    from btd6ai.dist.httpapi import Client
    client = Client(server.url(), "", sleep=lambda _s: None, max_attempts=1)
    try:
        status, reply, hdr = client.request("POST", path, body=body)
        return status, reply, hdr
    except Exception as exc:
        return getattr(exc, "status", 0), getattr(exc, "body", str(exc)), {}


def new_session(server, root, cfg=None):
    from btd6ai.dist.session import DistSession
    import logging
    cfg = cfg or contract_cfg(server.url())
    args = type("A", (), {"runs": root, "sim": True, "distributed": True, "standalone": False})()
    os.makedirs(root, exist_ok=True)
    log = logging.getLogger("dist-test")
    session = DistSession(args, cfg, threading.Event(), log, os.path.join(root, "local"))
    return session


def test_shapes_and_calibration():
    cfg = contract_cfg("http://127.0.0.1:9")
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    errors, _hidden = compatibility_errors(model)
    check(errors == [], errors)
    short = copy.deepcopy(cfg)
    short["slots"] = short["slots"][:26]
    short_model = BuildModel(short, Knowledge(None), np.random.default_rng(0))
    errors, _hidden = compatibility_errors(short_model)
    check(any("26-slot" in e for e in errors), errors)
    swapped = names()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    geo = geometry()
    a = contract_fingerprint(geo)
    b = fingerprint("skull_tweak", 1, "test", "silas", swapped, positions(geo), 0.98, 8)
    moved = positions(geo)
    moved[0], moved[1] = moved[1], moved[0]
    c = fingerprint("skull_tweak", 1, "test", "silas", names(), moved, 0.98, 8)
    check(a != b and a != c, "reordered towers or slots must change the fingerprint")
    base = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    u, v = map_uv(960, 270, base)
    check(abs(u - 0.5) < 1e-9 and abs(v - 0.25) < 1e-9, (u, v))
    for screen, expect in (((1920, 1080), (960, 270)), ((2880, 1800), (1440, 450)), ((1920, 800), (960, 200))):
        field = field_for_screen(screen, base, (1920, 1080))
        got = click_rounded(0.5, 0.25, field)
        check(got == expect, (screen, got, expect))
    check(alignment_problems((1920, 1080), (1920, 800), 1.0, 1.5, False) == ["resolution", "dpi", "focus"], "alignment")
    check(alignment_problems((1920, 1080), (1920, 1080), 1.0, 1.0, None) == [], "aligned")
    percent, reason = validate_exploration({"percent": 0})
    check(percent == 0 and reason == "", reason)
    percent, reason = validate_exploration({"percent": 100})
    check(percent == 100, reason)
    percent, reason = validate_exploration({"percent": 101})
    check(percent is None and reason, reason)
    percent, reason = validate_exploration({"percent": "nope"})
    check(percent is None, "letters must be rejected")


def test_learning_bypass():
    cfg = contract_cfg("http://127.0.0.1:9")
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(2))
    obs = np.zeros(model.obs_dim, np.float32)
    mask = np.ones(model.n_actions, bool)
    agent.begin_episode()
    agent.remember(obs, 0, 1.0, obs, mask, 0.0)
    agent.flush()
    before = agent.net.W[0].copy()
    agent.distributed = True
    check(agent.learn() is None, "learn must not step")
    check(agent.shove(0, 1.0) is False, "shove must not edit weights")
    check(np.array_equal(agent.net.W[0], before), "weights moved")
    path = tempfile.mktemp(suffix=".npz")
    check(agent.save(path, path + ".replay.npz") is False, "save must refuse")
    check(not os.path.exists(path), "distributed save wrote a checkpoint")
    arrays = episode_arrays(agent)
    check(int(arrays["n"]) == 1 and arrays["a"][0] == 0, "replay for this game is kept")
    agent.explore_override = 0.25
    check(abs(agent.epsilon() - 0.25) < 1e-9, "exploration pin")


def test_server_roundtrip():
    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6dist-")
    other = tempfile.mkdtemp(prefix="btd6dist-b-")
    try:
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_path = os.path.join(root, "published.npz")
        model, server_agent, blob = make_brain(cfg, brain_path)
        first = publish(server, cfg, geo, blob, version=1)
        session = new_session(server, root, cfg)
        session.bootstrap()
        check(session.connection == "connected", session.connection + " " + session.block_reason)
        check(session.hero == "silas", session.hero)
        env = Tiny(model)
        check(session.attach(server_agent, env) or session.attach(
            DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3)), env), session.block_reason)
        # attach above may have used server_agent. Build a fresh one and install.
        local = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(4))
        local.net.W[0].fill(0)
        check(session.attach(local, env), session.block_reason)
        check(session.ready_for_game(), session.block_reason)
        check(np.allclose(local.net.W[0], server_agent.net.W[0]), "server weights did not win")
        # A newer-looking local manifest must not beat the server.
        manifest = session.cache.read_manifest()
        manifest["version"] = 50
        with open(session.cache.active_manifest_path(), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
        second_agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(9))
        second_path = os.path.join(root, "v2.npz")
        second_agent.save(second_path, second_path + ".replay.npz")
        with open(second_path, "rb") as fh:
            second_blob = fh.read()
        publish(server, cfg, geo, second_blob, version=2)
        session.full_sync()
        check(int(session.active.get("version")) == 2, session.active)
        check(session.cache.read_manifest()["version"] == 2, "local version 50 was kept")
        fresh = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(5))
        check(session.attach(fresh, env), session.block_reason)
        check(np.allclose(fresh.net.W[0], second_agent.net.W[0]), "rollback/newer server file was not activated")
        # Corrupt download leaves the good file in place. A new publish forces the download;
        # the mock then lies about the hash.
        good = session.cache.model_sha()
        poison = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(11))
        poison_path = os.path.join(root, "poison.npz")
        poison.save(poison_path, poison_path + ".replay.npz")
        with open(poison_path, "rb") as fh:
            publish(server, cfg, geo, fh.read(), version=4)
        server.store.lie_sha = True
        session.full_sync()
        check(session.corrupt_block, "a bad hash was activated")
        check(session.cache.model_sha() == good, "corrupt download replaced the cache")
        check(session.ready_for_game() is False, "play continued after a bad download")
        session.corrupt_block = False
        session.block_reason = ""
        session.full_sync()
        session.attach(fresh, env)
        # Two devices, one display name.
        other_cfg = contract_cfg(server.url())
        other_session = new_session(server, other, other_cfg)
        other_session.bootstrap()
        check(other_session.identity["device_id"] != session.identity["device_id"], "devices collided")
        check(other_session.identity["display_name"] == session.identity["display_name"], "name")
        check(len(server.store.trainers) == 2, server.store.trainers)
        # One game, a lost receipt, a second sync, then a conflicting body.
        player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(6))
        player.install_published(session.cache.active_model_path())
        player.begin_episode()
        obs = np.zeros(model.obs_dim, np.float32)
        mask = np.ones(model.n_actions, bool)
        player.remember(obs, 3, 1.1, obs, mask, 1.0)
        player.flush()
        check(session.begin_game(env, player), session.block_reason)
        frozen = player.net.W[0].copy()
        # Mid-game publish must only stage.
        third = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(7))
        third_path = os.path.join(root, "v3.npz")
        third.save(third_path, third_path + ".replay.npz")
        with open(third_path, "rb") as fh:
            third_blob = fh.read()
        publish(server, cfg, geo, third_blob, version=3)
        session.full_sync()
        check(np.array_equal(player.net.W[0], frozen), "weights changed during the game")
        check(session.staged_model, "new weights were not staged")
        digest = session.finish(env, player, "victory", {"rounds_done": 4})
        check(digest, "no upload")
        check(len(server.store.games) == 1, server.store.games)
        game_id = next(iter(server.store.games))[1]
        row = session.journal.get("skull_tweak", game_id)
        check(row["status"] == "stored", row)
        row["status"] = "pending"
        session.journal.upsert(row)
        session._upload_game("skull_tweak", game_id)
        check(len(server.store.games) == 1, "retry stored a second game")
        check(session.journal.get("skull_tweak", game_id)["status"] == "stored", "lost receipt was not recovered")
        session.full_sync()
        session.full_sync()
        check(len(server.store.games) == 1, "sync twice duplicated the game")
        # A delayed upload keeps the archived game's fingerprint, even if the live session has moved on.
        saved_fp = session.journal.get("skull_tweak", game_id).get("fingerprint")
        check(saved_fp, "game did not record its fingerprint")
        server.store.games.pop(("skull_tweak", game_id))
        row = session.journal.get("skull_tweak", game_id)
        row["status"] = "pending"
        session.journal.upsert(row)
        old_fp, old_map, old_frozen = session.fingerprint, session.map_id, dict(session.frozen)
        session.fingerprint = "current-map-fingerprint"
        session.map_id = "other_map"
        session.frozen = dict(session.frozen, fingerprint="current-map-fingerprint", map_id="other_map")
        try:
            session._upload_game("skull_tweak", game_id)
            hdrs = server.store.last_upload_headers
            check(hdrs.get("x-fingerprint") == saved_fp, hdrs.get("x-fingerprint"))
            check(hdrs.get("x-map-id") == "skull_tweak", hdrs.get("x-map-id"))
            check(session.journal.get("skull_tweak", game_id)["map_id"] == "skull_tweak", "journal map was relabeled")
            check(session.journal.get("skull_tweak", game_id)["status"] == "stored", "delayed upload was not stored")
        finally:
            session.fingerprint, session.map_id, session.frozen = old_fp, old_map, old_frozen
        # Same id, different bytes.
        row = session.journal.get("skull_tweak", game_id)
        with open(row["path"], "rb") as fh:
            original = fh.read()
        with open(row["path"], "wb") as fh:
            fh.write(original + b"nope")
        row["status"] = "pending"
        row["sha256"] = "deadbeef"
        session.journal.upsert(row)
        session._upload_game("skull_tweak", game_id)
        check(session.journal.get("skull_tweak", game_id)["status"] == "conflict", "conflict was not raised")
        with open(row["path"], "wb") as fh:
            fh.write(original)
        # Map routing: a pending archive for another map is not relabeled.
        from btd6ai.dist.journal import Journal
        from btd6ai.dist.paths import cache_dir
        other_map = cache_dir(root, "monkey_meadow", "games")
        os.makedirs(other_map, exist_ok=True)
        foreign = os.path.join(other_map, "foreign.zip")
        with open(foreign, "wb") as fh:
            fh.write(b"PK foreign")
        meadow = Journal(os.path.join(cache_dir(root, "monkey_meadow", "queue"), "journal.jsonl"))
        meadow.upsert({"game_id": "foreign", "map_id": "monkey_meadow", "sha256": "abc", "path": foreign,
                       "bytes": 9, "status": "pending", "review_state": "", "created_at": "t", "attempts": 0})
        session.full_sync()
        stored_maps = {key[0] for key in server.store.games}
        check("skull_tweak" in stored_maps, stored_maps)
        check(all(key[0] != "monkey_meadow" or key[1] == "foreign" for key in server.store.games), server.store.games)
        if ("monkey_meadow", "foreign") in server.store.games:
            check(server.store.games[("monkey_meadow", "foreign")]["map_id"] == "monkey_meadow", "routed onto the wrong map")
        # Held evidence never enters the training queue.
        player.begin_episode()
        player.remember(obs, 1, 0.0, obs, mask, 1.0)
        player.flush()
        session.corrupt_block = False
        session.block_reason = ""
        session.ready = True
        session.installed = True
        session.connection = "connected"
        check(session.begin_game(env, player), session.block_reason)
        session.recorder.ocr_low = 4
        session.recorder._repeat = 8
        session.recorder._last_hash = "abc"
        before_train = list(server.store.training)

        def _release_held():
            time.sleep(0.4)
            with server.store.lock:
                for row in server.store.games.values():
                    if row.get("review_state") == "held":
                        row["review_state"] = "accepted"

        threading.Thread(target=_release_held, daemon=True).start()
        session.finish(env, player, "tracking_loss")
        held_ids = [gid for (_m, gid), row in server.store.games.items()]
        check(held_ids, "broken OCR game was not stored")
        check(os.path.isfile(os.path.join(cache_dir(root, "skull_tweak", "held"), held_ids[-1] + ".zip")), "held zip was deleted")
        check(server.store.training == before_train, "held game reached training")
        # Controls.
        stop = session.handle_command({"id": "c1", "action": "stop", "device_id": session.identity["device_id"]}, env, player)
        check(stop["result"] == "applied" and session.paused, stop)
        acks_before = len(server.store.acks)
        again = session.handle_command({"id": "c1", "action": "stop", "device_id": session.identity["device_id"]}, env, player)
        check(again["reason"] == "duplicate", again)
        check(len(server.store.acks) == acks_before, "a repeated action was acknowledged twice")
        session.paused = False
        nested = session.handle_command({
            "type": "command",
            "command": {"id": "nest", "action": "stop", "device_id": session.identity["device_id"]},
        }, env, player)
        check(nested["result"] == "applied" and session.paused, nested)
        skip = session.handle_command({"id": "c2", "action": "skip_round"}, env, player)
        check(skip["result"] == "rejected", skip)
        session.paused = False
        env.game = type("G", (), {"state": lambda self: "other", "cancel_placement": lambda self: None})()
        skip = session.handle_command({"id": "c3", "action": "skip_round"}, env, player)
        check("no action" in skip["reason"], skip)
        env.game = None
        skip = session.handle_command({"id": "c4", "action": "skip_round"}, env, player)
        check(skip["result"] == "applied" and session.skip_armed, skip)
        bad = session.handle_command({"id": "c5", "action": "exploration", "params": {"percent": -1}}, env, player)
        check(bad["result"] == "rejected", bad)
        good = session.handle_command({"id": "c6", "action": "exploration", "params": {"percent": 15}}, env, player)
        check(good["result"] == "applied", good)
        session.poll(env, player)
        check(abs(player.epsilon() - 0.15) < 1e-9, player.epsilon())
        session._queue_command({"id": "pump-stop", "action": "stop", "device_id": session.identity["device_id"]})
        session.pump(env, player)
        check(session.paused and session.commands[-1]["id"] == "pump-stop" and session.commands[-1]["result"] == "applied", session.commands[-1])
        session.paused = False
        session._clear_pause_file()
        late = session.handle_command({"id": "c7", "action": "stop", "expires_at": "2000-01-01T00:00:00Z"}, env, player)
        check(late["result"] == "timed_out", late)
        again = session.handle_command({"id": "c1", "action": "stop"}, env, player)
        check(again["result"] == "rejected" and again["reason"] == "duplicate", again)
        killed = session.handle_command({"id": "c8", "action": "kill"}, env, player)
        check(killed["result"] == "applied" and session.killed, killed)
        resumed = session.handle_command({"id": "c9", "action": "resume"}, env, player)
        check(resumed["result"] == "rejected", resumed)
        # Reconnect keeps the latch. F10's stop event is a different switch.
        stop_event = threading.Event()
        stop_event.set()
        re = new_session(server, root, cfg)
        re.stop = stop_event
        check(re.killed, "latch did not survive")
        check(stop_event.is_set(), "reconnect cleared the local stop")
        cleared = re.handle_command({"id": "c10", "action": "clear_kill"}, env, player, source="local")
        check(cleared["result"] == "applied" and not re.killed and re.paused, cleared)
        remote_clear = session.handle_command({"id": "c11", "action": "clear_kill", "device_id": session.identity["device_id"]}, env, player, source="remote")
        check(remote_clear["result"] == "applied" and not session.killed and session.paused, remote_clear)
        check(not os.path.isfile(os.path.join(root, "_distributed", "kill.latch")), "remote clear left the latch")
        still_paused = session.handle_command({"id": "c11b", "action": "resume"}, env, player)
        check(still_paused["result"] == "applied" and not session.paused, still_paused)
        session.handle_command({"id": "c11c", "action": "kill"}, env, player)
        expired_clear = session.handle_command({"id": "c11d", "action": "clear_kill", "expires_at": "2000-01-01T00:00:00Z"}, env, player, source="remote")
        check(expired_clear["result"] == "timed_out" and session.killed, expired_clear)
        session.handle_command({"id": "c11e", "action": "clear_kill"}, env, player, source="remote")
        session.paused = False
        # Repeated strategy is not treated as corruption. Repeated observation bytes are evidence only.
        rec = GameRecorder()
        rec.note_step(env, obs, mask, 4, "network", {"event": "place_ok", "reward": 0})
        obs2 = obs.copy()
        obs2[0] = 1
        rec.note_step(env, obs2, mask, 4, "network", {"event": "place_ok", "reward": 0})
        check("repeated_observation_hash" not in rec.diagnostics("victory")["flags"], rec.diagnostics("victory"))
        # Offline: a PC that has synced can play. A fresh one waits.
        cached = session.cache.has_verified_model()
        check(cached, "no cache to go offline with")
        server.stop()
        offline = new_session(server, root, cfg)
        offline.http.max_attempts = 1
        offline.bootstrap()
        check(offline.connection == "offline_cache", offline.connection + " " + offline.block_reason)
        off_agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(8))
        check(offline.attach(off_agent, env), offline.block_reason)
        check(offline.ready_for_game(), "verified offline cache was refused")
        fresh_root = tempfile.mkdtemp(prefix="btd6dist-new-")
        try:
            newbie = new_session(server, fresh_root, cfg)
            newbie.http.max_attempts = 1
            newbie.bootstrap()
            check(newbie.connection == "waiting", newbie.connection)
            check(newbie.attach(off_agent, env) is False, "a fresh offline install started from its own brain")
            check("own brain" in (newbie.block_reason + newbie.connection) or newbie.connection == "waiting", newbie.block_reason)
        finally:
            shutil.rmtree(fresh_root, ignore_errors=True)
        print("published", first["model_id"], "version", first["version"])
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)


def test_disk_and_archive():
    folder = tempfile.mkdtemp(prefix="btd6zip-")
    try:
        meta = {"game_id": "g", "map_id": "skull_tweak", "device_id": "d", "trainer_id": "t",
                "fingerprint": "f", "mode": "test", "hero": "silas", "model_id": "m", "map_revision": 1}
        arrays = {"s": np.zeros((1, 2), np.float32), "a": np.zeros(1, np.int32), "r": np.ones(1, np.float32),
                  "s2": np.zeros((1, 2), np.float32), "m2": np.ones((1, 2), bool), "d": np.ones(1, np.float32),
                  "g": np.ones(1, np.float32), "n": np.int64(1), "i": np.int64(1), "partial": False}
        blob, manifest = build_zip(meta, [{"i": 0}], {"events": []}, [], {"steps": []}, {"keys": {}},
                                   {"outcome": "abort", "partial": True}, {"flags": []}, arrays)
        path = os.path.join(folder, "g.zip")
        write_zip(path, blob)
        with open(path, "rb") as fh:
            kept = fh.read()
        real_replace = os.replace

        def boom(*_a, **_k):
            raise OSError(28, "No space left on device")

        os.replace = boom
        try:
            try:
                write_zip(path, b"new")
                raised = False
            except Exception:
                raised = True
            check(raised, "disk full did not fail the write")
            with open(path, "rb") as fh:
                check(fh.read() == kept, "disk full replaced the pending zip")
        finally:
            os.replace = real_replace
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
        for required in ("manifest.json", "metadata.json", "replay.npz", "actions.jsonl", "rewards.json",
                         "knowledge_delta.json", "result.json", "diagnostics.json", "pops.jsonl", "towers.json"):
            check(required in names, required)
        check("screenshot" not in names, names)
        jpeg = b"\xff\xd8" + b"\x00" * 64
        pictured, man = build_zip(meta, [{"i": 0}], {"events": []}, [], {"steps": []}, {"keys": {}},
                                  {"outcome": "victory", "partial": False}, {"flags": []}, arrays, highlight=jpeg)
        with zipfile.ZipFile(io.BytesIO(pictured)) as zf:
            check("highlight.jpg" in zf.namelist(), zf.namelist())
            check(zf.read("highlight.jpg") == jpeg, "highlight bytes changed")
        check(man["files"]["highlight.jpg"]["bytes"] == len(jpeg), man["files"].get("highlight.jpg"))
        bare, _ = build_zip(meta, [{"i": 0}], {"events": []}, [], {"steps": []}, {"keys": {}},
                            {"outcome": "abort", "partial": True}, {"flags": []}, arrays)
        with zipfile.ZipFile(io.BytesIO(bare)) as zf:
            check("highlight.jpg" not in zf.namelist() and "highlight.png" not in zf.namelist(), zf.namelist())
        # More replay rows than the server will train: the replay is left out and the game is partial.
        class _Replay:
            cap = 9000
            s = np.zeros((1, 2), np.float32)
            a = np.zeros(1, np.int32)
            r = np.zeros(1, np.float32)
            s2 = np.zeros((1, 2), np.float32)
            m2 = np.ones((1, 2), bool)
            d = np.ones(1, np.float32)
            g = np.ones(1, np.float32)
        huge = type("A", (), {"_ep_steps": MAX_REPLAY_ROWS + 1, "_ep_i": 0, "replay": _Replay()})()
        partial_rows = episode_arrays(huge)
        check(partial_rows.get("partial") is True, partial_rows)
        delta = knowledge_delta({"place_cost": {"a": 1}, "games": {"n": 3}},
                                {"place_cost": {"a": 1, "b": 2}, "games": {"n": 4}},
                                ("place_cost", "games"))
        check(delta["semantics"] == "replace_changed_keys", delta)
        check(delta["keys"]["place_cost"]["set"] == {"b": 2}, delta)
        check("a" not in delta["keys"]["place_cost"]["set"], "unchanged price was repeated")
        # Write the sample the other developer can load.
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protocol", "v1")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "sample_game.zip"), "wb") as fh:
            fh.write(blob)
        with open(os.path.join(out, "sample_manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_contract_fixes():
    """Receipts, raw JSON bytes, approval, and inventory batching from the server confirmation."""
    from btd6ai.dist.httpapi import Client
    from btd6ai.dist.session import pack_inventory, receipt_matches
    check(receipt_matches({"stored": True, "game_id": "g", "sha256": "aa", "map_id": "skull_tweak"}, "g", "aa", "skull_tweak"), "good receipt")
    check(not receipt_matches({"stored": True, "game_id": "g", "sha256": "bb"}, "g", "aa", "skull_tweak"), "wrong hash was accepted")
    check(not receipt_matches({"game_id": "g", "sha256": "aa", "stored": False}, "g", "aa", "skull_tweak"), "stored false was accepted")
    body = {"device_id": "d", "maps": [{
        "map_id": "skull_tweak",
        "games": [{"game_id": str(i), "sha256": "ab" * 32, "uploaded": False} for i in range(30)],
        "unsent_packets": [],
    }, {"map_id": "_unknown", "games": [{"game_id": "x", "sha256": "cd" * 32}], "unsent_packets": []}]}
    batches = pack_inventory(body, limit=400)
    check(len(batches) > 1, batches)
    flat = [game["game_id"] for batch in batches for item in batch["maps"] for game in item["games"]]
    check(flat == [str(i) for i in range(30)], flat)
    check(all(item["map_id"] != "_unknown" for batch in batches for item in batch["maps"]), "unknown map was sent")
    server = MockServer("127.0.0.1", 0).start()
    try:
        server.store.fail_next = {"status": 403, "error": "awaiting approval"}
        root = tempfile.mkdtemp(prefix="btd6dist-approve-")
        try:
            waiting = new_session(server, root)
            waiting.http.max_attempts = 1
            waiting.bootstrap()
            check(waiting.connection == "pending_approval", waiting.connection + " " + waiting.block_reason)
            check(waiting.http.auth_blocked is False, "approval wait was treated as a revoked token")
            check(waiting.ready_for_game() is False, "an unapproved trainer started a game")
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # A 2xx whose receipt names a different hash stays pending.
        cfg = contract_cfg(server.url())
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-w-")
        model, _agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
        geo = geometry()
        publish(server, cfg, geo, blob, version=1)
        root = tempfile.mkdtemp(prefix="btd6dist-receipt-")
        try:
            session = new_session(server, root, cfg)
            session.bootstrap()
            server.store.geometry_as_json = True
            client = Client(server.url(), session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
            _status, payload, _hdr = client.request(
                "GET", "/api/v1/maps/skull_tweak", query={"map_id": "skull_tweak", "fingerprint": ""}, accept_raw=True)
            check(isinstance(payload, (bytes, bytearray)), type(payload))
            check(payload[:1] == b"{", payload[:20])
            server.store.geometry_as_json = False
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3))
            player.install_published(session.cache.active_model_path())
            player.begin_episode()
            obs = np.zeros(model.obs_dim, np.float32)
            player.remember(obs, 1, 0.0, obs, np.ones(model.n_actions, bool), 1.0)
            player.flush()
            server.store.lie_receipt = True
            check(session.begin_game(env, player), session.block_reason)
            session.finish(env, player, "victory", {"rounds_done": 1})
            rows = list(session.journal.rows)
            check(rows and rows[-1]["status"] == "stored", rows[-1] if rows else None)
            check(rows[-1].get("review_state") == "accepted", rows[-1])
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
    finally:
        server.stop()


def test_watchdog_respects_hold():
    from btd6ai import failsafe
    wd = failsafe.get()
    wd.hold_automation = True
    wd.limit_s = 0.01
    wd.poll_s = 0.01
    wd.arm("held")
    import time
    time.sleep(0.08)
    fired = wd.fired
    time.sleep(0.08)
    check(wd.fired == fired, "watchdog fired while held")
    wd.hold_automation = False
    wd.disarm()


def _paths(server, since):
    with server.store.lock:
        return list(server.store.calls[since:])


def _session_paths(calls):
    blocked = ("/heartbeat", "/sync/", "/models/", "/maps/", "/games/", "/commands/")
    return [item for item in calls if any(part in item[1] for part in blocked)]


def test_auth_recovery():
    """Approval, a stale session, a revoked token, and shutdown, without restarting the trainer."""
    import time
    from btd6ai.dist.paths import status_path
    server = MockServer("127.0.0.1", 0).start()
    try:
        cfg = contract_cfg(server.url())
        cfg["distributed"]["heartbeat_s"] = 0.05
        geo = geometry()
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-auth-")
        model, _agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
        publish(server, cfg, geo, blob, version=1)
        server.store.require_approval = True
        root = tempfile.mkdtemp(prefix="btd6dist-live-")
        try:
            session = new_session(server, root, cfg)
            identity_path = session.identity["path"]
            with open(identity_path, "rb") as fh:
                identity_bytes = fh.read()
            device_id = session.identity["device_id"]
            token = session.identity["trainer_token"]
            since = len(server.store.calls)
            check(session.bootstrap() == "pending_approval", session.connection + " " + session.block_reason)
            check(session.http.auth_blocked is False, "approval was stored as a revoked token")
            check(session.session_id == "", session.session_id)
            check(session.ready_for_game() is False, "an unapproved trainer was ready to play")
            first = _paths(server, since)
            registers = [item for item in first if item[1].endswith("/register")]
            check(len(registers) == 1, first)
            check(_session_paths(first) == [], first)
            session.send_heartbeat()
            session.send_heartbeat()
            check(_paths(server, since) == first, _paths(server, since))
            time.sleep(0.12)
            session.send_heartbeat()
            polled = _paths(server, since)
            registers = [item for item in polled if item[1].endswith("/register")]
            check(len(registers) == 2, polled)
            check(_session_paths(polled) == [], polled)
            check(session.connection == "pending_approval", session.connection)
            # The host approves this same identity while the process is still running.
            server.store.approved.add(device_id)
            session._next_enroll = 0
            session.http.auth_blocked = True
            session.send_heartbeat()
            check(session.connection == "connected", session.connection + " " + session.block_reason)
            check(session.session_id, "approval did not return a session")
            check(session.http.auth_blocked is False, "a successful connect left the old auth failure set")
            check(session.last_heartbeat, "heartbeat did not update after approval")
            check(session.last_sync, "inventory did not run after approval")
            status = session.publish_status()
            check(status["controls_enabled"] is True, status["connection"])
            check(session.active.get("model_id"), session.active)
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3))
            check(session.attach(player, env), session.block_reason)
            with open(identity_path, "rb") as fh:
                check(fh.read() == identity_bytes, "approval rewrote the identity file")
            # A stale session 401 must reconnect and clear the sticky flag.
            old_session = session.session_id
            session.killed = True
            session.http.auth_blocked = True
            server.store.stale_once = True
            since = len(server.store.calls)
            session.send_heartbeat()
            check(session.http.auth_blocked is False, "reconnect left auth_blocked set")
            check(session.connection == "connected", session.connection + " " + session.last_error)
            check(session.session_id and session.session_id != old_session, "stale reconnect reused the dead session")
            check(session.last_heartbeat, "heartbeat did not recover")
            check(session.killed is True, "reconnect cleared the kill latch")
            renewed = [item for item in _paths(server, since) if item[1].endswith("/connect")]
            check(len(renewed) == 1, _paths(server, since))
            # Sync and heartbeat together renew the session once, and a repeated command is not applied twice.
            session.connected = False
            session.session_id = ""
            session.connection = "stale_session"
            session.sync_requested = True
            since = len(server.store.calls)
            gate = threading.Barrier(2)

            def run_sync():
                gate.wait(5)
                session._consume_sync()

            def run_beat():
                gate.wait(5)
                session.send_heartbeat()

            left = threading.Thread(target=run_sync)
            right = threading.Thread(target=run_beat)
            left.start()
            right.start()
            left.join()
            right.join()
            connects = [item for item in _paths(server, since) if item[1].endswith("/connect")]
            check(len(connects) == 1, _paths(server, since))
            check(session.connection == "connected", session.connection)
            check(session.sync_requested is False, "sync stayed queued")
            acks = len(server.store.acks)
            session.handle_command({"id": "once", "action": "stop", "device_id": device_id})
            session.handle_command({"id": "once", "action": "stop", "device_id": device_id})
            check(len(server.store.acks) == acks + 1, "one command was acknowledged twice")
            # Revoking the token stops retries and does not mint another identity.
            server.store.revoked.add(token)
            session.send_heartbeat()
            check(session.connection == "auth_failed", session.connection + " " + session.block_reason)
            check(session.http.auth_blocked is True, "a revoked token was left retryable")
            check(session.session_id == "", session.session_id)
            check(token not in session.block_reason and token not in session.last_error, "token was shown in the error")
            since = len(server.store.calls)
            session.send_heartbeat()
            check(_paths(server, since) == [], _paths(server, since))
            with open(identity_path, "rb") as fh:
                check(fh.read() == identity_bytes, "a rejected token was replaced")
            check(session.identity["device_id"] == device_id, "device id changed")
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
        # Clean shutdown reports stopped, including when the heartbeat thread is running.
        server.store.require_approval = False
        cfg = contract_cfg(server.url())
        cfg["distributed"]["background"] = True
        cfg["distributed"]["heartbeat_s"] = 0.05
        root = tempfile.mkdtemp(prefix="btd6dist-stop-")
        try:
            running = new_session(server, root, cfg)
            check(running.bootstrap() == "connected", running.connection + " " + running.block_reason)
            running.close()
            check(running.connection == "stopped", running.connection)
            with open(status_path(root), encoding="utf-8") as fh:
                saved = json.load(fh)
            check(saved["connection"] == "stopped", saved["connection"])
            check(saved["connected"] is False, saved)
            check(saved["controls_enabled"] is False, saved)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # A verified cache is the offline brain. It is not retrained on this PC.
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-off-")
        root = tempfile.mkdtemp(prefix="btd6dist-offrun-")
        try:
            model, server_agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
            publish(server, cfg, geo, blob, version=1)
            offline = new_session(server, root, cfg)
            offline.bootstrap()
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(8))
            player.net.W[0].fill(0)
            check(offline.attach(player, env), offline.block_reason)
            held = player.net.W[0].copy()
            check(np.allclose(held, server_agent.net.W[0]), "offline setup did not install the server brain")
            offline.http.base = "http://127.0.0.1:9"
            offline.http.max_attempts = 1
            offline.send_heartbeat()
            check(offline.connection == "offline_cache", offline.connection + " " + offline.last_error)
            check(offline.http.auth_blocked is False, "a dead link was called an auth failure")
            check(offline.ready_for_game(), offline.block_reason)
            player.learn()
            check(np.allclose(player.net.W[0], held), "offline play updated the weights")
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
    finally:
        server.stop()


def test_legacy_and_errors():
    """The canonical run wins over retired folders, and 409/422 keep their own meanings."""
    from btd6ai.dist.protocol import sha256_bytes
    from btd6ai.dist import session as session_mod

    def write_run(root, name, replay, knowledge):
        folder = os.path.join(root, name)
        os.makedirs(folder, exist_ok=True)
        for filename, data in (("replay.npz", replay), ("knowledge.json", knowledge), ("model.npz", b"local-weights")):
            with open(os.path.join(folder, filename), "wb") as fh:
                fh.write(data)

    root = tempfile.mkdtemp(prefix="btd6dist-legacy-")
    try:
        canon_replay = b"CANON-REPLAY"
        canon_knowledge = b"CANON-KNOWLEDGE"
        write_run(root, "skull_tweak__test", canon_replay, canon_knowledge)
        write_run(root, "skull_tweak__test_retired", b"R" * 80, b"OLD-KNOWLEDGE")
        write_run(root, "skull_tweak__test__retired_9", b"later", b"later-k")
        write_run(root, "other_map__easy", b"OTHER", b"OTHER-K")
        write_run(root, "mystery", b"UNK", b"UNK-K")
        server = MockServer("127.0.0.1", 0).start()
        try:
            cfg = contract_cfg(server.url())
            session = new_session(server, root, cfg)
            body = session.inventory_body()
            listed = {item["map_id"]: item for item in body["maps"]}
            check("other_map" not in listed, listed.keys())
            check("_unknown" not in listed, listed.keys())
            legacy = listed["skull_tweak"]["legacy"]
            check(legacy.get("unknown_ancestry") is False, legacy)
            check(legacy["replay"]["path_label"] == "runs/skull_tweak__test/replay.npz", legacy["replay"])
            check(legacy["knowledge"]["path_label"] == "runs/skull_tweak__test/knowledge.json", legacy["knowledge"])
            check(legacy["replay"]["sha256"] == sha256_bytes(canon_replay), "canonical replay hash was not offered")
            check(legacy["knowledge"]["sha256"] == sha256_bytes(canon_knowledge), "canonical knowledge hash was not offered")
            check(legacy["model"]["informational"] is True, legacy["model"])
            session.bootstrap()
            imported = {(row["kind"], row["sha256"], row["bytes"]) for row in server.store.legacy}
            check(("legacy_replay", sha256_bytes(canon_replay), len(canon_replay)) in imported, server.store.legacy)
            check(("legacy_knowledge", sha256_bytes(canon_knowledge), len(canon_knowledge)) in imported, server.store.legacy)
            check(len(server.store.legacy) == 2, server.store.legacy)
            check(all(row["kind"] in ("legacy_replay", "legacy_knowledge") for row in server.store.legacy), server.store.legacy)
            check(session.legacy_receipts, "historical receipt was not recorded")
            check(all(row["review_state"] == "held" and row["training"] == "not_promised" for row in session.legacy_receipts),
                  session.legacy_receipts)
            imports = [item for item in server.store.calls if item[1].endswith("/sync/import")]
            session.full_sync()
            again = [item for item in server.store.calls if item[1].endswith("/sync/import")]
            check(again == imports, again)
            before = len(server.store.legacy)
            session._upload_legacy({
                "kind": "legacy_replay", "map_id": "skull_tweak", "run": "skull_tweak__test_retired",
                "sha256": sha256_bytes(b"R" * 80),
            })
            check(len(server.store.legacy) == before, "a retired run was uploaded")
            check(os.path.getsize(os.path.join(root, "skull_tweak__test_retired", "replay.npz")) == 80, "retired file was changed")
            old_limit = session_mod.MAX_UPLOAD_BYTES
            session_mod.MAX_UPLOAD_BYTES = 4
            try:
                session._upload_legacy({
                    "kind": "legacy_replay", "map_id": "skull_tweak", "mode": "test",
                    "run": "skull_tweak__test", "sha256": sha256_bytes(canon_replay),
                })
            finally:
                session_mod.MAX_UPLOAD_BYTES = old_limit
            check(len(server.store.legacy) == before, "an oversized historical file was uploaded")
            check(os.path.getsize(os.path.join(root, "skull_tweak__test", "replay.npz")) == len(canon_replay), "canonical file was changed")
            check(any("left in place" in note for note in session.legacy_problems), session.legacy_problems)
        finally:
            server.stop()
        # No canonical folder: a retired run is not a substitute.
        bare = tempfile.mkdtemp(prefix="btd6dist-bare-")
        try:
            write_run(bare, "skull_tweak__test_retired", b"ONLY-RETIRED", b"ONLY-K")
            bare_server = MockServer("127.0.0.1", 0).start()
            try:
                bare_session = new_session(bare_server, bare, contract_cfg(bare_server.url()))
                listed = {item["map_id"]: item for item in bare_session.inventory_body()["maps"]}
                check(listed["skull_tweak"]["legacy"] == {}, listed["skull_tweak"])
            finally:
                bare_server.stop()
        finally:
            shutil.rmtree(bare, ignore_errors=True)
        # 409 on register, 409 on connect, 422, and a missing session id stay distinct.
        err_server = MockServer("127.0.0.1", 0).start()
        err_root = tempfile.mkdtemp(prefix="btd6dist-err-")
        try:
            err = new_session(err_server, err_root, contract_cfg(err_server.url()))
            with open(err.identity["path"], "rb") as fh:
                saved_identity = fh.read()
            err_server.store.trainers[err.identity["device_id"]] = {
                "device_id": err.identity["device_id"], "token": "different-token",
                "display_name": "other", "trainer_id": "t", "session_id": "",
            }
            check(err.bootstrap() == "identity_conflict", err.connection + " " + err.block_reason)
            check("identity.json" in err.block_reason, err.block_reason)
            check(err.session_id == "", err.session_id)
            profile = new_session(err_server, err_root + "b", contract_cfg(err_server.url()))
            err_server.store.connect_error = {"status": 409, "error": "incompatible map revision"}
            check(profile.bootstrap() == "incompatible", profile.connection + " " + profile.block_reason)
            check("incompatible map revision" in profile.block_reason, profile.block_reason)
            check(profile.connection != "identity_conflict", profile.connection)
            check(profile.session_id == "", profile.session_id)
            err_server.store.connect_error = None
            bad = new_session(err_server, err_root + "c", contract_cfg(err_server.url()))
            err_server.store.register_error = {"status": 422, "error": "bad device id"}
            check(bad.bootstrap() == "incompatible", bad.connection + " " + bad.block_reason)
            check("bad device id" in bad.block_reason, bad.block_reason)
            leaked = new_session(err_server, err_root + "d", contract_cfg(err_server.url()))
            leaked_token = leaked.identity["trainer_token"]
            err_server.store.register_error = {"status": 401, "error": "rejected " + leaked_token}
            check(leaked.bootstrap() == "auth_failed", leaked.connection + " " + leaked.block_reason)
            check(leaked_token not in leaked.block_reason and leaked_token not in leaked.last_error, leaked.block_reason)
            check("[redacted]" in leaked.block_reason, leaked.block_reason)
            check(leaked.session_id == "", leaked.session_id)
            since = len(err_server.store.calls)
            leaked.send_heartbeat()
            check(_paths(err_server, since) == [], "auth failure kept calling the server")
            err_server.store.register_error = None
            blank = new_session(err_server, err_root + "e", contract_cfg(err_server.url()))
            err_server.store.omit_session = True
            check(blank.bootstrap() == "waiting", blank.connection + " " + blank.block_reason)
            check(blank.session_id == "", blank.session_id)
            check("session id" in blank.block_reason, blank.block_reason)
            with open(err.identity["path"], "rb") as fh:
                check(fh.read() == saved_identity, "an error replaced the saved identity")
            noted = new_session(err_server, err_root + "f", contract_cfg(err_server.url()))
            noted.review = {"review_state": "archived", "training": "archived", "reason": "ended before play"}
            noted._note_archive("abort", True)
            check("without training" in noted.archive_note and "abort" in noted.archive_note, noted.archive_note)
            noted.review = {"review_state": "rejected", "training": "not_promised", "reason": "non-gameplay outcome"}
            noted._note_archive("abort", True)
            check("rejected" in noted.archive_note and "not_promised" in noted.archive_note, noted.archive_note)
            check(noted.publish_status()["archive_note"] == noted.archive_note, "status hid the archive reason")
        finally:
            err_server.stop()
            shutil.rmtree(err_root, ignore_errors=True)
            for extra in ("b", "c", "d", "e", "f"):
                shutil.rmtree(err_root + extra, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def canonical_geometry(reference):
    from btd6ai.dist.protocol import sha256_bytes
    slots = []
    for i in range(32):
        water = i == 31
        slots.append({
            "i": i, "id": i,
            "u": round(i / 32.0, 6), "v": 0.25,
            "xy": [220, 200] if water else [200, 200],
            "kind": "water" if water else "land",
            "large": i >= 26,
        })
    land = ["101", "111"]
    water = ["010", "000"]
    nested = {
        "field": [200, 200, 240, 220],
        "canonical": {"frame": {"w": 2880, "h": 1800}},
        "scan": {"land_grid": land, "water_grid": water, "step_x": 20, "step_y": 20},
        "reference_sha256": sha256_bytes(reference),
        "sweep_revision": 1,
    }
    return {
        "map_id": "skull_tweak",
        "revision": 1,
        "sweep_revision": 1,
        "fingerprint": "",
        "field": {"left": 200, "top": 200, "width": 40, "height": 20},
        "reference_screen": {"w": 2880, "h": 1800},
        "slots": slots,
        "geometry": nested,
    }


def test_map_sweep():
    from btd6ai.dist.httpapi import Client
    from btd6ai.dist.layout import apply_matrix, has_canonical, slots_match
    from btd6ai.real_env import RealEnv

    reference = b"reference-jpeg-bytes"
    geo = canonical_geometry(reference)
    geo["fingerprint"] = contract_fingerprint(geo)
    check(has_canonical(geo), "canonical fixture was not recognized")
    from btd6ai.dist.layout import reference_scale
    check(abs(reference_scale(geo, 960) - (960 / 2880.0)) < 1e-9, reference_scale(geo, 960))

    # Same physical slot, two screens. A reordered local list cannot pass.
    half = [[0.5, 0.0, 10.0], [0.0, 0.5, 4.0], [0.0, 0.0, 1.0]]
    wide = apply_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [(200, 200), (220, 200)])
    narrow = apply_matrix(half, [(200, 200), (220, 200)])
    check(wide == [(200, 200), (220, 200)], wide)
    check(narrow == [(110, 104), (120, 104)], narrow)
    check(slots_match(narrow, narrow), "identical transform rejected")
    check(not slots_match(list(reversed(narrow)), narrow), "reordered slots passed")
    check(not slots_match([(1, 1), (2, 2)], narrow), "wrong pixels passed")

    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6sweep-")
    other = tempfile.mkdtemp(prefix="btd6sweep-b-")
    maps_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "_sweep_fixture.json")
    try:
        cfg = contract_cfg(server.url())
        cfg["slots"] = [[8, 8] for _ in range(32)]
        brain_path = os.path.join(root, "published.npz")
        model, agent, blob = make_brain(cfg, brain_path)
        body = {
            "map_id": "skull_tweak",
            "fingerprint": geo["fingerprint"],
            "hero": "silas",
            "mode": "test",
            "revision": 1,
            "sweep_revision": 1,
            "model_b64": base64.b64encode(blob).decode("ascii"),
            "knowledge": {},
            "geometry": geo,
            "reference_b64": base64.b64encode(reference).decode("ascii"),
        }
        status, reply, _hdr = _post(server, "/api/v1/admin/publish", body)
        check(status == 200, reply)
        session = new_session(server, root, cfg)
        session.bootstrap()
        check(session.connection == "connected", session.connection + " " + session.block_reason)
        check(session.sweep_revision == 1, session.sweep_revision)
        check(session.reference_ok, "reference hash was not accepted")
        env = Tiny(model)
        check(session.attach(agent, env) is False, "play started before alignment")
        check(session.verify_alignment(matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), "identity alignment failed")
        check(session.attach(agent, env), session.block_reason)
        check(session.ready_for_game(), session.block_reason)
        check(list(env.model.slots[0]) == [200, 200], env.model.slots[0])
        check(env.model.slot_kind[31] == "water", env.model.slot_kind[31])
        saved = [list(p) for p in session.cfg["slots"]]
        session.cfg["slots"] = list(reversed(saved))
        check(session.ready_for_game() is False, "reordered slots were accepted")
        session.cfg["slots"] = saved
        session.apply_runtime(env)
        check(session.ready_for_game(), session.block_reason)

        other_cfg = contract_cfg(server.url())
        other_session = new_session(server, other, other_cfg)
        other_session.bootstrap()
        check(other_session.fingerprint == session.fingerprint, "fingerprints diverged across screens")
        check(session.verify_alignment(matrix=half), "scaled alignment failed")
        check(session.cfg["slots"][0] == [110, 104], session.cfg["slots"][0])
        session.verify_alignment(matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        session.apply_runtime(env)

        # Server terrain wins even when a local scan file disagrees.
        os.makedirs(os.path.dirname(maps_path), exist_ok=True)
        with open(maps_path, "w", encoding="utf-8") as fh:
            json.dump({"land": [[1, 1]], "water": []}, fh)
        probe = type("P", (), {})()
        probe.cfg = {"run_name": "_sweep_fixture__test", "screen": {"w": 1920, "h": 1080}}
        probe._server_terrain = ([(200, 200)], [(220, 200)], 20)
        probe._valid_pts = None
        land, water = RealEnv._valid_points(probe)
        check(land == [(200, 200)] and water == [(220, 200)], (land, water))

        # An assignment waits for the game to end, and the other trainer cannot claim it.
        player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(6))
        check(session.attach(player, env), session.block_reason)
        check(session.begin_game(env, player), session.block_reason)
        frozen_rev = session.frozen["sweep_revision"]
        status, job, _hdr = _post(server, "/api/v1/admin/sweep", {
            "action": "assign", "device_id": session.identity["device_id"],
            "map_id": "skull_tweak", "base_revision": 1, "reason": "check the pond",
        })
        check(status == 200, job)
        session.send_heartbeat()
        before = len(server.store.calls)
        session.run_assigned_sweep(env)
        claimed = [path for method, path in server.store.calls[before:] if path.endswith("/claim")]
        check(claimed == [], claimed)
        check(session.sweep_job.get("message") == "waiting for the current game to end", session.sweep_job)
        session.finish(env, player, "abort")
        check(frozen_rev == 1, frozen_rev)

        session.send_heartbeat()
        check(session.sweep_job.get("id") == job["id"], session.sweep_job)
        other_client = Client(server.url(), other_session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
        try:
            other_client.request("POST", "/api/v1/sweeps/" + job["id"] + "/claim", body={
                "device_id": other_session.identity["device_id"], "session_id": other_session.session_id})
            stolen = False
        except Exception as exc:
            stolen = getattr(exc, "status", 0) == 403
        check(stolen, "another trainer claimed the sweep")

        def scan(owner):
            from btd6ai.dist.layout import apply_matrix, lattice
            grid = lattice(owner.cache.read_geometry())
            land_hits, water_hits = {}, {}
            for row_i, row in enumerate(grid["points"]):
                local = apply_matrix(owner.align_M, row)
                for col, point in enumerate(local):
                    land_hits[point] = grid["land_grid"][row_i][col] == "1"
                    water_hits[point] = grid["water_grid"][row_i][col] == "1"
            return land_hits, water_hits

        session.scan_fn = scan
        session.run_assigned_sweep(env)
        check(session.sweep_job.get("status") == "submitted", session.sweep_job)
        cached = session.cache.read_geometry()
        check(int(cached.get("sweep_revision") or 0) == 1, "a pending candidate replaced the published map")
        saved_job = json.load(open(os.path.join(root, "_distributed", "sweep_job.json"), encoding="utf-8"))
        again = dict(saved_job["candidate"])
        client = Client(server.url(), session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
        client.session_id = session.session_id
        status, reply, _hdr = client.request("POST", "/api/v1/sweeps/" + job["id"] + "/submit", body=again)
        check(status == 200 and reply.get("status") == "submitted", reply)
        bad = dict(again)
        bad["land_grid"] = ["1"]
        try:
            client.request("POST", "/api/v1/sweeps/" + job["id"] + "/submit", body=bad)
            rejected = False
        except Exception as exc:
            rejected = getattr(exc, "status", 0) == 409
        check(rejected, "a different payload was accepted for the same sweep")

        status, published, _hdr = _post(server, "/api/v1/admin/sweep", {"action": "publish", "id": job["id"]})
        check(status == 200 and published.get("sweep_revision") == 2, published)
        before_fp = session.fingerprint
        weights = session.cache.model_sha()
        session.full_sync()
        check(session.sweep_revision == 2, session.sweep_revision)
        check(session.fingerprint == before_fp, "terrain publish changed the fingerprint")
        check(session.cache.model_sha() == weights, "terrain publish replaced the brain")
        session.verify_alignment(matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        check(session.attach(player, env), session.block_reason)
        check(session.begin_game(env, player), session.block_reason)
        check(session.frozen["sweep_revision"] == 2, session.frozen)
        check(session.frozen["alignment_verified"] is True, session.frozen)
        session.send_heartbeat()
        beat = server.store.heartbeats[session.identity["device_id"]]["body"]
        check(beat.get("sweep_revision") == 2 and beat.get("alignment_status") == "verified", beat)
        game_id = session.game_id
        digest = session.finish(env, player, "abort")
        check(digest, "game was not sealed")
        games = os.path.join(root, "_distributed", "maps", "skull_tweak", "games")
        zips = [name for name in os.listdir(games) if name.endswith(".zip")]
        check(zips, "no game zip")
        chosen = ""
        for name in zips:
            with zipfile.ZipFile(os.path.join(games, name)) as zf:
                meta = json.loads(zf.read("metadata.json"))
            if str(meta.get("game_id") or "") == str(game_id):
                chosen = name
                break
        check(chosen, "the finished game zip was not found")
        with zipfile.ZipFile(os.path.join(games, chosen)) as zf:
            meta = json.loads(zf.read("metadata.json"))
            manifest = json.loads(zf.read("manifest.json"))
        check(meta.get("sweep_revision") == 2 and meta.get("alignment_verified") is True, meta)
        check(manifest.get("sweep_revision") == meta.get("sweep_revision"), manifest)
        check(manifest.get("alignment_verified") == meta.get("alignment_verified"), manifest)

        # Standalone sweep controls stay in the panel source, and distributed training does not rescan locally.
        ui_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.py"), encoding="utf-8").read()
        train_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py"), encoding="utf-8").read()
        check("Sweep the map" in ui_src and "Server map" in ui_src, "map tab lost a mode")
        check("if not args.sim and not distributed:" in train_src, "distributed play still rescans locally")
        session.killed = True
        check("Clear it from the server" in session.activity_text(), session.activity_text())
        session.killed = False
        session.sweep_job = {}
        session.disabled_slots = [3, 8]
        session.in_game = False
        session.alignment_status = "verified"
        check("2 slots are off" in session.activity_text(), session.activity_text())
        session.close()
        from btd6ai.dist.link import IdleLink
        link_root = tempfile.mkdtemp(prefix="btd6link-")
        link = None
        try:
            link_cfg = contract_cfg(server.url())
            link_cfg["distributed"]["background"] = True
            link_cfg["distributed"]["heartbeat_s"] = 0.4
            cfg_path = os.path.join(link_root, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(link_cfg, fh)
            # The idle link reads the panel config. Point it at this mock and this runs folder.
            link = IdleLink(link_root, cfg_path)
            link.start()
            device = ""
            for _ in range(40):
                time.sleep(0.25)
                session = link.session
                if session is not None and session.connected and session.identity["device_id"] in server.store.heartbeats:
                    device = session.identity["device_id"]
                    break
            check(device, "idle link never reached the server")
            check(link.session is not None and link.session.connected, "idle link is not connected")
            check(link.session.in_game is False, "idle link started a game")
            check(link.session.play_enabled is False, "idle link enabled play")
            check("Training is not running" in link.session.activity_text(), link.session.activity_text())
            beat = server.store.heartbeats[device]["body"]
            check(not beat.get("game_id"), beat)
            skip = link.session.handle_command({"id": "idle-skip", "action": "skip_round"}, None, None)
            check(skip["result"] == "rejected", skip)
            explore = link.session.handle_command(
                {"id": "idle-explore", "action": "exploration", "params": {"percent": 12}}, None, None)
            check(explore["result"] == "applied", explore)
            link.session.poll(None, None)
            check(link.session.explore_percent == 12, link.session.explore_percent)
            saved = json.load(open(os.path.join(link_root, "_distributed", "explore.json"), encoding="utf-8"))
            check(saved.get("percent") == 12, saved)
            killed = link.session.handle_command({"id": "idle-kill", "action": "kill"}, None, None)
            check(killed["result"] == "applied" and link.session.killed, killed)
            check(os.path.isfile(os.path.join(link_root, "_distributed", "kill.latch")), "idle kill did not latch")
            cleared = link.session.handle_command({"id": "idle-clear", "action": "clear_kill"}, None, None, source="remote")
            check(cleared["result"] == "applied" and not link.session.killed and link.session.paused, cleared)
            check(not os.path.isfile(os.path.join(link_root, "_distributed", "kill.latch")), "idle remote clear left the latch")
        finally:
            if link is not None:
                link.stop_link()
            shutil.rmtree(link_root, ignore_errors=True)
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)
        try:
            os.remove(maps_path)
        except OSError:
            pass


def _blob_frame(width, height, color=(40, 140, 40)):
    frame = np.zeros((height, width, 3), np.uint8)
    frame[:] = color
    return frame


def _paint(frame, x, y, bgr, radius=4):
    import cv2
    cv2.circle(frame, (int(x), int(y)), radius, bgr, -1)


def test_full_calibration():
    from btd6ai.dist.calibrate import (
        accumulate_track, detect_color, finish_payload, rasterize_track, track_complete)
    from btd6ai.dist.layout import apply_matrix, canonical_slots
    from btd6ai.dist.protocol import actions_for

    check(actions_for(32) == 1038 and actions_for(64) == 1934, "layout sizes")
    cfg64 = contract_cfg("http://127.0.0.1:9")
    cfg64["slots"] = [[20 + i * 8, 40] for i in range(64)]
    model64 = BuildModel(cfg64, Knowledge(None), np.random.default_rng(0))
    errors, _hidden = compatibility_errors(model64)
    check(errors == [], errors)
    check(model64.n_actions == 1934 and model64.obs_dim == 392 and model64.n_slots == 64, "64-slot shape")
    check(model64.SLOT0 == 142, model64.SLOT0)
    check(model64.buy_action(0, 0) == 142 and model64.buy_action(0, 63) == 205, "slot action index")
    old = DQNAgent(392, 1038, cfg64["agent"], np.random.default_rng(1))
    path = os.path.join(tempfile.mkdtemp(prefix="btd6cal-brain-"), "old.npz")
    old.save(path, path + ".replay.npz")
    fresh = DQNAgent(392, 1934, cfg64["agent"], np.random.default_rng(2))
    refused = False
    try:
        fresh.install_published(path)
    except ValueError:
        refused = True
    check(refused, "1038 weights loaded into a 1934 brain")

    field = [20, 20, 180, 140]
    background = _blob_frame(200, 160)
    purple = (180, 40, 160)
    frames = []
    for step in range(16):
        frame = background.copy()
        _paint(frame, 30 + step * 6, 50, purple)
        _paint(frame, 140, 40 + step * 4, purple)
        frames.append(frame)
    victory = background.copy()
    victory[:] = (0, 220, 255)
    check(detect_color(frames, background) == "purple", "purple wave")
    line, usable = accumulate_track(frames + [victory], background, "purple", field, hud_boxes=[(0, 0, 40, 16)])
    check(usable >= 10, usable)
    track = rasterize_track(line, field, 10, 10)
    check(track_complete(track), track)
    spur = background.copy()
    _paint(spur, 10, 8, purple, radius=2)
    check(detect_color([spur], background) == "", "a single HUD speck counted as a wave")
    try:
        accumulate_track([spur] * 12, background, "purple", field, hud_boxes=[(0, 0, 40, 16)])
        check(False, "HUD-only frames produced a track")
    except RuntimeError:
        pass

    half = [[0.5, 0.0, 10.0], [0.0, 0.5, 4.0], [0.0, 0.0, 1.0]]
    mapped = apply_matrix(half, [(200, 200), (220, 200)])
    check(mapped == [(110, 104), (120, 104)], mapped)

    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6cal-")
    other = tempfile.mkdtemp(prefix="btd6cal-new-")
    try:
        cfg = contract_cfg(server.url())
        geo = canonical_geometry(b"reference-jpeg-bytes")
        geo["fingerprint"] = contract_fingerprint(geo)
        brain_path = os.path.join(root, "published.npz")
        _model, _agent, blob = make_brain(cfg, brain_path)
        status, reply, _hdr = _post(server, "/api/v1/admin/publish", {
            "map_id": "skull_tweak", "fingerprint": geo["fingerprint"], "hero": "silas", "mode": "test",
            "revision": 1, "sweep_revision": 1, "model_b64": base64.b64encode(blob).decode("ascii"),
            "knowledge": {}, "geometry": geo,
            "reference_b64": base64.b64encode(b"reference-jpeg-bytes").decode("ascii"),
        })
        check(status == 200, reply)
        session = new_session(server, root, cfg)
        session.bootstrap()
        check(session.connection == "connected", session.connection + " " + session.block_reason)
        device = session.identity["device_id"]
        status, job, _hdr = _post(server, "/api/v1/admin/calibration", {
            "action": "assign", "map_id": "skull_tweak", "device_id": device,
            "base_fingerprint": geo["fingerprint"], "base_revision": 1, "id": "cal-1",
        })
        check(status == 200, job)
        session.send_heartbeat()
        check(session.calibration_job.get("id") == "cal-1", session.calibration_job)
        session.alignment_status = "waiting"
        session.align_M = None
        session.run_prepared_calibration(None)
        check(not any(path.endswith("/claim") for _method, path in server.store.calls), "claimed before a game frame")
        check("game display" in str(session.calibration_job.get("message") or "").lower()
              or "screenshot" in str(session.calibration_job.get("message") or "").lower()
              or "match" in str(session.calibration_job.get("message") or "").lower(),
              session.calibration_job)
        check(session.game_id == "" and session.journal.outstanding() == 0, "calibration wrote a game")

        ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        session.frame_fn = lambda _sess: np.zeros((1800, 2880, 3), np.uint8)
        session.register_fn = lambda _sess, _frame: ident
        land = ["111", "111"]
        water = ["000", "000"]
        large = ["100", "000"]
        track_grid = ["111", "100"]

        def fake_capture(sess):
            base = {
                "map_id": "skull_tweak",
                "base_fingerprint": geo["fingerprint"],
                "base_sweep_revision": 1,
                "reference_screen": {"w": 2880, "h": 1800},
                "field": [200, 200, 240, 220],
                "reference_sha256": geo["geometry"]["reference_sha256"],
                "step_x": 20, "step_y": 20,
            }
            return finish_payload(base, land, water, large, track_grid, 12, "purple", "victory")

        session.calibrate_fn = fake_capture
        session.run_prepared_calibration(None)
        check(any(path.endswith("/claim") for _method, path in server.store.calls), "scan did not claim after alignment")
        check(session.calibration_job.get("status") == "submitted", session.calibration_job)
        saved = json.load(open(os.path.join(root, "_distributed", "calibration_job.json"), encoding="utf-8"))
        check(saved.get("payload") and "slots" not in saved["payload"], saved)
        check(session.game_id == "" and not session.in_game, "calibration started a game")
        skip = session.handle_command({"id": "cal-skip", "action": "skip_round"}, None, None)
        check(skip["result"] == "rejected", skip)
        again = dict(saved["payload"])
        from btd6ai.dist.httpapi import Client
        client = Client(server.url(), session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
        client.session_id = session.session_id
        status, reply, _hdr = client.request("POST", "/api/v1/calibrations/cal-1/submit", body=again)
        check(status == 200 and reply.get("status") == "submitted", reply)
        changed = dict(again, frames=13)
        try:
            client.request("POST", "/api/v1/calibrations/cal-1/submit", body=changed)
            check(False, "changed calibration payload was accepted")
        except Exception as exc:
            check(getattr(exc, "status", 0) == 409, exc)

        session.calibration_job = {"id": "cal-1", "status": "submitted", "map_id": "skull_tweak"}
        session.cancel_calibration("operator cancelled after submit")
        # A submitted job is no longer failed by the trainer; the server review owns it.
        check(server.store.calibrations["cal-1"]["status"] == "submitted", server.store.calibrations["cal-1"])
        session._retry_calibration_submit()
        check(server.store.calibrations["cal-1"]["status"] == "submitted", "retry failed a stored calibration")

        session.in_game = True
        session.game_id = "game-keep"
        session.map_id = "skull_tweak"
        session.calibration_job = {"id": "cal-1", "status": "assigned", "map_id": "skull_tweak"}
        session.send_heartbeat()
        beat = server.store.heartbeats[device]["body"]
        check(beat.get("game_id") == "game-keep" and beat.get("map_id") == "skull_tweak", beat)
        check("calibration_job_id" not in beat, beat)
        skip_play = session.handle_command({"id": "cal-skip-play", "action": "skip_round"}, Tiny(BuildModel(cfg, Knowledge(None), np.random.default_rng(3))), None)
        check("calibration" not in str(skip_play.get("reason") or ""), skip_play)
        session.in_game = False
        session.game_id = ""

        fresh_cfg = contract_cfg(server.url())
        fresh_cfg["distributed"]["map_id"] = "candy_falls"
        newbie = new_session(server, other, fresh_cfg)
        newbie.bootstrap()
        check(newbie.connection == "connected" and newbie.discover, newbie.connection + " " + newbie.block_reason)
        check(newbie.session_id, "discovery connect returned no session")
        beat = server.store.heartbeats.get(newbie.identity["device_id"], {}).get("body") or {}
        # bootstrap heartbeats only when background is on. Send one now.
        newbie.send_heartbeat()
        beat = server.store.heartbeats[newbie.identity["device_id"]]["body"]
        check(beat.get("map_id") in (None, ""), beat)
        status, assigned, _hdr = _post(server, "/api/v1/admin/calibration", {
            "action": "assign", "map_id": "candy_falls", "device_id": newbie.identity["device_id"],
            "base_fingerprint": None, "base_revision": 0, "id": "cal-new",
        })
        check(status == 200, assigned)
        newbie.send_heartbeat()
        check(newbie.calibration_job.get("map_id") == "candy_falls", newbie.calibration_job)
        newbie.close()
        session.close()

        slots = canonical_slots(geo)
        check([row["i"] for row in slots] == list(range(32)), "canonical order")
        check(slots[31]["kind"] == "water", slots[31])
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)


def test_lattice_exclusions():
    from btd6ai.dist.calibrate import calibration_probe_keys, hits_to_grid
    from btd6ai.dist.layout import classify_lattice, lattice

    land_key, water_key = calibration_probe_keys()
    check(land_key and water_key and land_key != water_key, (land_key, water_key))

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "runs", "_distributed", "maps", "skull_tweak", "geometry", "geometry.json")
    check(os.path.isfile(path), "published Skull Tweak geometry is missing")
    packet = json.load(open(path, encoding="utf-8"))
    grid = lattice(packet)
    check(grid["rows"] * grid["cols"] == 9558, grid["rows"] * grid["cols"])
    ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    classified = classify_lattice(packet, ident, 2880, 1800)
    check(classified["excluded"] == 132, classified["excluded"])
    check(classified["expected"] == 9426, classified["expected"])
    land = packet["geometry"]["scan"]["land_grid"]
    water = packet["geometry"]["scan"]["water_grid"]
    for cell in classified["cells"]:
        if not cell["excluded"]:
            continue
        check(land[cell["row"]][cell["col"]] != "1" and water[cell["row"]][cell["col"]] != "1", cell)

    hits = {point: False for point in classified["probe_points"]}
    rows = hits_to_grid(packet, ident, hits, (2880, 1800))
    check(len(rows) == grid["rows"] and len(rows[0]) == grid["cols"], (len(rows), len(rows[0])))
    missing = dict(hits)
    missing.pop(classified["probe_points"][0])
    failed = False
    try:
        hits_to_grid(packet, ident, missing, (2880, 1800))
    except RuntimeError:
        failed = True
    check(failed, "a missing playable cell was treated as terrain")

    scale_1080 = [[1920 / 2880.0, 0, 0], [0, 1080 / 1800.0, 0], [0, 0, 1]]
    wide = classify_lattice(packet, scale_1080, 1920, 1080)
    check(wide["expected"] + wide["excluded"] == 9558, wide)
    mapped_800 = classify_lattice(packet, [[1920 / 2880.0, 0, 0], [0, 800 / 1800.0, 0], [0, 0, 1]], 1920, 800)
    check(mapped_800["expected"] + mapped_800["excluded"] == 9558, mapped_800)
    cropped = False
    try:
        classify_lattice(packet, [[1, 0, 0], [0, 1, -180], [0, 0, 1]], 2880, 1800)
    except RuntimeError as exc:
        cropped = "hidden" in str(exc) or "viewport" in str(exc)
    check(cropped, "a cropped viewport was accepted as terrain")


def test_calibration_repair():
    from btd6ai.dist.calibrate import _probe_rows, capture_wave, finish_payload
    from btd6ai.dist.httpapi import ApiError, Client

    rows = _probe_rows([(10, 20), (30, 20), (10, 40), (30, 40)])
    check(rows == [(20, 10, 10), (20, 30, 30), (40, 30, 30), (40, 10, 10)], rows)
    from btd6ai.dist.calibrate import select_probe_points, expand_hits
    from btd6ai.dist.layout import classify_lattice
    packet = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "runs", "_distributed", "maps", "skull_tweak", "geometry", "geometry.json"),
                            encoding="utf-8"))
    classified = classify_lattice(packet, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2880, 1800)
    coarse = select_probe_points(classified)
    check(0 < len(coarse) < classified["expected"], (len(coarse), classified["expected"]))
    check(len(coarse) < classified["expected"] * 0.6, len(coarse))
    sample = {point: True for point in coarse}
    expanded = expand_hits(classified, sample)
    check(len(expanded) == classified["expected"], len(expanded))

    ui_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.py"), encoding="utf-8").read()
    check("Scan prepared challenge" in ui_src, "scan button missing")
    check("Calibrate / verify alignment" not in ui_src, "legacy align button is still visible")
    check("Scan assigned map" not in ui_src, "legacy sweep button is still visible")
    check("no sweep assigned" not in ui_src, "legacy sweep status is still visible")

    class FakeGame:
        def __init__(self, frames, states=None):
            self.frames = list(frames)
            self.states = list(states or [])
            self.i = 0
            self.starts = 0

        def clear_placement(self):
            return None

        def press_start(self):
            self.starts += 1

        def frame(self):
            frame = self.frames[min(self.i, len(self.frames) - 1)]
            self.i += 1
            return frame

        def state(self, frame=None):
            if self.states:
                return self.states[min(self.i - 1, len(self.states) - 1)]
            return "idle"

        def placing_visible(self, frame=None):
            return False

        def sleep(self, _seconds):
            return None

    field = [20, 20, 180, 140]
    background = _blob_frame(200, 160)
    purple = (180, 40, 160)
    frames = []
    for step in range(80):
        frame = background.copy()
        _paint(frame, 30 + (step % 20) * 6, 50, purple)
        _paint(frame, 140, 40 + (step % 16) * 4, purple)
        frames.append(frame)
    game = FakeGame(frames)
    ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    import btd6ai.dist.calibrate as calmod
    old_fill = calmod.TRACK_FILL_S
    calmod.TRACK_FILL_S = 0.0
    try:
        captured = capture_wave(
            game, background, lambda: False,
            matrix=ident, canon_size=(200, 160), field=field, hud_boxes=[(0, 0, 40, 16)])
        check(game.starts == 1, game.starts)
        check(captured["round_end"] == "wave_empty" and captured["color"] == "purple", captured)
        check(captured["usable"] >= 10 and captured["line"] is not None, captured)
        check(game.i <= 80, game.i)

        stopped = FakeGame(frames)
        try:
            capture_wave(stopped, background, lambda: stopped.i >= 3,
                         matrix=ident, canon_size=(200, 160), field=field)
            check(False, "cancel during capture was ignored")
        except RuntimeError as exc:
            check("stopped" in str(exc), exc)

        victory = FakeGame(frames, states=["victory"] * 80)
        try:
            capture_wave(victory, background, lambda: False,
                         matrix=ident, canon_size=(200, 160), field=field)
            check(False, "victory screen kept capturing")
        except RuntimeError as exc:
            check("ended before" in str(exc), exc)
        check(victory.i <= 2, victory.i)
    finally:
        calmod.TRACK_FILL_S = old_fill

    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6repair-")
    try:
        cfg = contract_cfg(server.url())
        geo = canonical_geometry(b"reference-jpeg-bytes")
        geo["fingerprint"] = contract_fingerprint(geo)
        brain_path = os.path.join(root, "published.npz")
        _model, _agent, blob = make_brain(cfg, brain_path)
        status, reply, _hdr = _post(server, "/api/v1/admin/publish", {
            "map_id": "skull_tweak", "fingerprint": geo["fingerprint"], "hero": "silas", "mode": "test",
            "revision": 1, "sweep_revision": 1, "model_b64": base64.b64encode(blob).decode("ascii"),
            "knowledge": {}, "geometry": geo,
            "reference_b64": base64.b64encode(b"reference-jpeg-bytes").decode("ascii"),
        })
        check(status == 200, reply)
        session = new_session(server, root, cfg)
        session.bootstrap()
        device = session.identity["device_id"]
        status, job, _hdr = _post(server, "/api/v1/admin/calibration", {
            "action": "assign", "map_id": "skull_tweak", "device_id": device,
            "base_fingerprint": geo["fingerprint"], "base_revision": 1, "id": "cal-repair",
        })
        check(status == 200, job)
        session.send_heartbeat()
        session.frame_fn = lambda _sess: np.zeros((1800, 2880, 3), np.uint8)
        session.register_fn = lambda _sess, _frame: None
        session.run_prepared_calibration(None)
        check(not any(path.endswith("/calibrations/cal-repair/claim") for _method, path in server.store.calls),
              "failed registration claimed the job")
        check(server.store.calibrations["cal-repair"]["status"] == "assigned", server.store.calibrations["cal-repair"])

        session.register_fn = lambda _sess, _frame: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        session.calibration_job["map_id"] = "other_map"
        session.run_prepared_calibration(None)
        check("Switch trainer to other_map" in str(session.calibration_job.get("message") or ""), session.calibration_job)
        session.calibration_job["map_id"] = "skull_tweak"
        session.calibration_job["status"] = "assigned"

        def fake_capture(_sess):
            return finish_payload({
                "map_id": "skull_tweak",
                "base_fingerprint": geo["fingerprint"],
                "base_sweep_revision": 1,
                "reference_screen": {"w": 2880, "h": 1800},
                "field": [200, 200, 240, 220],
                "reference_sha256": geo["geometry"]["reference_sha256"],
                "step_x": 20, "step_y": 20,
            }, ["111", "111"], ["000", "000"], ["100", "000"], ["111", "100"], 12, "purple", "victory")

        session.calibrate_fn = fake_capture
        session._calibration_active = True
        before = sum(1 for _method, path in server.store.calls if path.endswith("/claim"))
        session.run_prepared_calibration(None)
        after = sum(1 for _method, path in server.store.calls if path.endswith("/claim"))
        check(after == before, "repeated Scan claimed again")
        session._calibration_active = False

        real_call = session.http.call

        def lose_submit(method, path, **kwargs):
            result = real_call(method, path, **kwargs)
            if method == "POST" and str(path).endswith("/submit"):
                raise ApiError(0, {"error": "transport", "detail": "lost reply"}, True)
            return result

        session.http.call = lose_submit
        session.run_prepared_calibration(None)
        session.http.call = real_call
        check(server.store.calibrations["cal-repair"]["status"] == "submitted", server.store.calibrations["cal-repair"])
        check(session.calibration_job.get("status") == "submitted", session.calibration_job)
        submits = [path for method, path in server.store.calls if method == "POST" and str(path).endswith("/submit")]
        check(len(submits) == 1, submits)

        client = Client(server.url(), session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
        client.session_id = session.session_id
        try:
            client.request("POST", "/api/v1/calibrations/cal-repair/submit", body={"prepared": True})
            check(False, "malformed calibration body was accepted")
        except Exception as exc:
            check(getattr(exc, "status", 0) in (409, 422), exc)
            check(getattr(exc, "body", None), exc)

        session.send_heartbeat()
        check(session.calibration_job.get("status") == "submitted", session.calibration_job)
        _post(server, "/api/v1/admin/calibration", {"action": "reject", "id": "cal-repair"})
        session.send_heartbeat()
        check(session.calibration_job.get("status") == "rejected", session.calibration_job)
        check(session.connected, "heartbeat went offline after reject")

        def assign(job_id):
            status, job, _hdr = _post(server, "/api/v1/admin/calibration", {
                "action": "assign", "map_id": "skull_tweak", "device_id": device,
                "base_fingerprint": geo["fingerprint"], "base_revision": 1, "id": job_id,
            })
            check(status == 200, job)
            session.send_heartbeat()
            session.calibration_job["status"] = "assigned"
            session.calibration_cancel = False
            session.killed = False
            session.connected = True

        def stop_capture(sess):
            sess.calibration_cancel = True
            if sess._calibration_stop():
                raise RuntimeError("calibration stopped")
            return fake_capture(sess)

        assign("cal-cancel")
        session.calibrate_fn = stop_capture
        session.run_prepared_calibration(None)
        check(server.store.calibrations["cal-cancel"]["status"] in ("failed", "cancelled"),
              server.store.calibrations["cal-cancel"])
        check(not any(path.endswith("/calibrations/cal-cancel/submit") for _method, path in server.store.calls),
              "cancelled scan submitted a payload")

        def kill_capture(sess):
            sess.killed = True
            if sess._calibration_stop():
                raise RuntimeError("calibration stopped")
            return fake_capture(sess)

        assign("cal-kill")
        session.calibrate_fn = kill_capture
        session.run_prepared_calibration(None)
        check(server.store.calibrations["cal-kill"]["status"] in ("failed", "cancelled"),
              server.store.calibrations["cal-kill"])
        check(not any(path.endswith("/calibrations/cal-kill/submit") for _method, path in server.store.calls),
              "killed scan submitted a payload")
        session.killed = False

        def drop_capture(sess):
            sess.connected = False
            sess.session_id = ""
            if sess._calibration_stop():
                raise RuntimeError("calibration stopped")
            return fake_capture(sess)

        assign("cal-drop")
        session.calibrate_fn = drop_capture
        session.run_prepared_calibration(None)
        check(not any(path.endswith("/calibrations/cal-drop/submit") for _method, path in server.store.calls),
              "disconnected scan submitted a payload")
        session.connected = False
        session.session_id = ""
        session.bootstrap()
        check(session.connected and session.session_id, "trainer did not reconnect after a dropped scan")

        assign("cal-start")
        session._calibration_active = True
        session.calibration_job["status"] = "scanning"
        check(session.ready_for_game() is False, "Start was allowed during a scan")
        session._calibration_active = False
        session.calibration_job["status"] = "submitted"
        check(session.ready_for_game() is False, "Start was allowed while awaiting approval")
        session.calibration_job["status"] = "assigned"

        session.close()
        again = new_session(server, root, cfg)
        again.bootstrap()
        again.send_heartbeat()
        check(again.connected, "reconnect after calibration history went offline")
        check(again.calibration_job.get("id"), again.calibration_job)
        again.close()

        other = tempfile.mkdtemp(prefix="btd6repair-new-")
        try:
            fresh_cfg = contract_cfg(server.url())
            fresh_cfg["distributed"]["map_id"] = "candy_falls"
            newbie = new_session(server, other, fresh_cfg)
            newbie.bootstrap()
            check(newbie.connection == "connected" and newbie.discover, newbie.connection + " " + newbie.block_reason)
            status, assigned, _hdr = _post(server, "/api/v1/admin/calibration", {
                "action": "assign", "map_id": "candy_falls", "device_id": newbie.identity["device_id"],
                "base_fingerprint": None, "base_revision": 0, "id": "cal-new-fail",
            })
            check(status == 200, assigned)
            newbie.send_heartbeat()
            newbie.frame_fn = lambda _sess: np.zeros((1800, 2880, 3), np.uint8)
            newbie.calibrate_fn = lambda _sess: (_ for _ in ()).throw(RuntimeError("new map scan stopped"))
            newbie.run_prepared_calibration(None)
            check(server.store.calibrations["cal-new-fail"]["status"] == "failed", server.store.calibrations["cal-new-fail"])
            check(newbie.connected, "new-map failure dropped the idle link")
            skip = newbie.handle_command({"id": "new-skip", "action": "skip_round"}, None, None)
            check(skip["result"] == "rejected", skip)
            status, assigned, _hdr = _post(server, "/api/v1/admin/calibration", {
                "action": "assign", "map_id": "candy_falls", "device_id": newbie.identity["device_id"],
                "base_fingerprint": None, "base_revision": 0, "id": "cal-new-retry",
            })
            check(status == 200, assigned)
            newbie.send_heartbeat()
            check(newbie.calibration_job.get("id") == "cal-new-retry", newbie.calibration_job)
            _post(server, "/api/v1/admin/calibration", {"action": "cancel", "id": "cal-new-retry"})
            newbie.send_heartbeat()
            check(newbie.calibration_job.get("status") == "cancelled", newbie.calibration_job)
            check(newbie.connected, "new-map cancel dropped the idle link")
            ident_path = os.path.join(other, "_distributed", "identity.json")
            check(os.path.isfile(ident_path), "retry deleted the trainer identity")
            newbie.close()
        finally:
            shutil.rmtree(other, ignore_errors=True)
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)


def test_real_server_loopback():
    """Disposable local server only. Does not touch production training data or the live game."""
    import socket
    import subprocess
    import sys
    import urllib.request

    server_root = r"C:\Users\camer\OneDrive\Desktop\btd6_server\btd6_server"
    server_py = os.path.join(os.environ.get("LOCALAPPDATA") or "", "BTD6Server", "venv", "Scripts", "python.exe")
    if not os.path.isfile(server_py):
        server_py = sys.executable
    if not os.path.isfile(os.path.join(server_root, "server.py")):
        print("loopback skipped: local server checkout is missing")
        return
    try:
        import aiohttp  # noqa: F401
    except ImportError:
        print("loopback skipped: aiohttp is not available to start the disposable server")
        return
    data = tempfile.mkdtemp(prefix="btd6loop-")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    issued = subprocess.run(
        [server_py, "server.py", "--data", data, "--issue", "loopback"],
        cwd=server_root, capture_output=True, text=True)
    check(issued.returncode == 0, issued.stderr or issued.stdout)
    token = (issued.stdout or "").strip().splitlines()[-1].strip()
    check(len(token) >= 32, "loopback token was not issued")
    proc = subprocess.Popen(
        [server_py, "server.py", "--data", data, "--port", str(port)],
        cwd=server_root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    root = tempfile.mkdtemp(prefix="btd6loop-run-")
    session = None
    try:
        url = "http://127.0.0.1:%d" % port
        ready = False
        for _ in range(40):
            try:
                urllib.request.urlopen(url + "/api/v1/health", timeout=0.5).read()
                ready = True
                break
            except Exception:
                time.sleep(0.25)
        check(ready, "disposable server did not start")
        admin = open(os.path.join(data, "admin.key"), encoding="utf-8").read().strip()
        cfg = contract_cfg(url)
        os.makedirs(os.path.join(root, "_distributed"), exist_ok=True)
        from btd6ai.dist.identity import load_or_create
        ident = load_or_create(root, "loopback")
        ident["trainer_token"] = token
        with open(os.path.join(root, "_distributed", "identity.json"), "w", encoding="utf-8") as fh:
            json.dump(ident, fh)
        session = new_session(type("S", (), {"url": lambda self: url})(), root, cfg)
        session.bootstrap()
        check(session.connection == "connected", session.connection + " " + session.block_reason)
        from btd6ai.dist.httpapi import Client
        admin_client = Client(url, admin, sleep=lambda _s: None, max_attempts=1)
        status, job, _hdr = admin_client.request("POST", "/admin/calibration_request", body={
            "map_id": "skull_tweak", "id": session.identity["device_id"], "prepared": True,
        })
        check(status == 200 and job.get("id"), job)
        session.send_heartbeat()
        check(session.calibration_job.get("id") == job.get("id"), session.calibration_job)
        session.alignment_status = "waiting"
        session.align_M = None
        session.run_prepared_calibration(None)
        check(session.calibration_job.get("status") in ("assigned", "failed")
              or "game display" in str(session.calibration_job.get("message") or "").lower()
              or "screenshot" in str(session.calibration_job.get("message") or "").lower()
              or "match" in str(session.calibration_job.get("message") or "").lower()
              or "reference" in str(session.calibration_job.get("message") or "").lower(),
              session.calibration_job)
        claimed = False
        try:
            trainer = Client(url, token, sleep=lambda _s: None, max_attempts=1)
            trainer.session_id = session.session_id
            trainer.request("GET", "/api/v1/calibrations/" + job["id"])
        except Exception:
            pass
        status_reply = Client(url, token, sleep=lambda _s: None, max_attempts=1)
        status_reply.session_id = session.session_id
        _st, current, _h = status_reply.request("GET", "/api/v1/calibrations/" + job["id"])
        check(current.get("status") == "assigned", current)
        admin_client.request("POST", "/admin/calibration_cancel", body={"id": job["id"]})
        session.send_heartbeat()
        check(str(session.calibration_job.get("status") or "") == "cancelled", session.calibration_job)
        check(session.connected, "loopback heartbeat went offline after cancel")
    finally:
        if session is not None:
            session.close()
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(data, ignore_errors=True)


def test_reward_only_profiles():
    from btd6ai.dist import LEGACY_PROFILE, V2_PROFILE, profile_from_packet
    from btd6ai.dist.protocol import fingerprint_body
    geo = geometry()
    legacy = fingerprint_body("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8)
    check(legacy["obs_dim"] == 392 and legacy["board_slots"] == 16, legacy)
    check(legacy["obs_schema"] == LEGACY_PROFILE["obs_schema"], legacy["obs_schema"])
    check(legacy["preprocessing"] == "legacy-screen-normalized-v1", legacy["preprocessing"])
    profile, err = profile_from_packet({})
    check(err == "" and profile["obs_dim"] == 392, (profile, err))
    v2_packet = dict(V2_PROFILE)
    profile, err = profile_from_packet(v2_packet)
    check(err == "" and profile["obs_dim"] == 1144, (profile, err))
    v2 = fingerprint_body("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8, V2_PROFILE)
    check(v2["obs_dim"] == 1144 and v2["board_slots"] == 64, v2)
    check(v2["n_actions"] == 1038 and legacy["n_actions"] == 1038, "action count changed")
    check(fingerprint("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8)
          != fingerprint("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8, V2_PROFILE),
          "v2 fingerprint matched the legacy hash")
    cfg = contract_cfg("http://127.0.0.1:9")
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    check(model.obs_dim == 392 and model.n_actions == 1038, "legacy shape")
    cfg["observation"] = dict(V2_PROFILE)
    raw = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    check(raw.obs_dim == 1144 and raw.n_actions == 1038 and raw.board_slots == 64, "v2 shape")
    errors, _hidden = compatibility_errors(raw)
    check(errors == [], errors)
    agent = DQNAgent(raw.obs_dim, raw.n_actions, cfg["agent"], np.random.default_rng(1))
    check(agent.obs_dim == 1144 and agent.n_actions == 1038, "network shape")
    path = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "btd6_server", "btd6_server",
        "profiles", "skull_tweak", "profile.json"))
    if os.path.exists(path):
        published = json.load(open(path, encoding="utf-8"))
        body = published.get("fingerprint_body") or {}
        if int(body.get("obs_dim") or 0) == 392:
            check(body.get("obs_schema") == legacy["obs_schema"], body.get("obs_schema"))
            check(body.get("preprocessing") == legacy["preprocessing"], body.get("preprocessing"))
            check(int(body.get("board_slots") or 0) == 16, body.get("board_slots"))
            local = fingerprint(
                body["map_id"], body["map_revision"], body["mode"], body["hero"], body["towers"],
                body["slots"], body["gamma"], body["n_step"])
            check(local == published.get("fingerprint"), "legacy fingerprint differs from the server profile")
        elif int(body.get("obs_dim") or 0) == 1144:
            check(body.get("obs_schema") == V2_PROFILE["obs_schema"], body.get("obs_schema"))
            check(int(body.get("board_slots") or 0) == 64, body.get("board_slots"))
            local = fingerprint(
                body["map_id"], body["map_revision"], body["mode"], body["hero"], body["towers"],
                body["slots"], body["gamma"], body["n_step"], V2_PROFILE)
            check(local == published.get("fingerprint"), "v2 fingerprint differs from the server profile")


def test_start_lock_and_heartbeat_health():
    import types
    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6dist-start-")
    session = None
    try:
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_path = os.path.join(root, "published.npz")
        model, _server_agent, blob = make_brain(cfg, brain_path)
        publish(server, cfg, geo, blob, version=1)
        session = new_session(server, root, cfg)
        session.bootstrap()
        env = Tiny(model)
        env.rounds_done = 3
        env.hud_round = 9
        env.game = types.SimpleNamespace(money_ocr="ok", screen=types.SimpleNamespace(w=1920, h=1080))
        agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3))
        check(session.attach(agent, env), session.block_reason)
        check(session.begin_game(env, agent), session.block_reason)
        first = session.game_id
        session.send_heartbeat()
        beat = (server.store.heartbeats.get(session.identity["device_id"]) or {}).get("body") or {}
        check(beat.get("screen_width") and beat.get("screen_height"), beat)
        check(beat.get("dpi"), beat)
        check(beat.get("money_ocr") in ("ok", "unreadable", "recovered", "estimated"), beat)
        check(beat.get("completed_rounds") == 3, beat)
        check(beat.get("hud_round") == 9, beat)
        session.in_game = False
        session.start_accepted = True
        session.game_id = first
        check(session.begin_game(env, agent) is False, "second start minted a new game while the first was open")
        check(session.game_id in ("", first), session.game_id)
    finally:
        if session is not None:
            session.close()
        server.stop()


def main():
    test_shapes_and_calibration()
    test_learning_bypass()
    test_disk_and_archive()
    test_contract_fixes()
    test_watchdog_respects_hold()
    test_server_roundtrip()
    test_auth_recovery()
    test_legacy_and_errors()
    test_map_sweep()
    test_full_calibration()
    test_lattice_exclusions()
    test_calibration_repair()
    test_reward_only_profiles()
    test_start_lock_and_heartbeat_health()
    test_review_wait_and_screenshot()
    test_real_server_loopback()
    print("distributed acceptance checks passed")


def test_review_wait_and_screenshot():
    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6dist-review-")
    try:
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_path = os.path.join(root, "published.npz")
        _model, _agent, blob = make_brain(cfg, brain_path)
        publish(server, cfg, geo, blob, version=1)
        session = new_session(server, root, cfg)
        session.bootstrap()
        model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
        player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(4))
        player.install_published(session.cache.active_model_path())
        env = Tiny(model)
        check(session.attach(player, env), session.block_reason)
        check(session.begin_game(env, player), session.block_reason)
        player.begin_episode()
        obs = np.zeros(model.obs_dim, np.float32)
        mask = np.ones(model.n_actions, bool)
        player.remember(obs, 1, 0.0, obs, mask, 1.0)
        player.flush()
        session.finish(env, player, "victory", {"rounds_done": 4})
        game_id = next(iter(server.store.games))[1]
        row = session.journal.get("skull_tweak", game_id)
        check(row["review_state"] == "accepted", row)
        import zipfile
        with zipfile.ZipFile(row["path"]) as zf:
            pops = zf.read("pops.jsonl").decode("utf-8")
        check("total_spent" not in pops, pops)

        server.store.force_review = "additional_review"
        server.store.review_towers = [{"name": "dart_monkey", "slot": 3, "pops": None, "reason": "unknown"}]
        check(session.begin_game(env, player), session.block_reason)
        player.begin_episode()
        player.remember(obs, 1, 0.0, obs, mask, 1.0)
        player.flush()

        def reread(towers):
            return [{"name": "dart_monkey", "slot": 3, "pops": 1200, "pops_known": True}]

        env.reread_review_towers = reread
        session.finish(env, player, "victory", {"rounds_done": 4})
        reviewed = [gid for (_m, gid), item in server.store.games.items() if gid in server.store.rereads]
        check(reviewed, "additional review was not reread")
        check(server.store.games[("skull_tweak", reviewed[-1])]["review_state"] == "accepted",
              server.store.games[("skull_tweak", reviewed[-1])])

        env.game = type("G", (), {"frame": lambda self: np.zeros((64, 64, 3), np.uint8)})()
        shot = session.handle_command(
            {"id": "shot-1", "action": "screenshot", "device_id": session.identity["device_id"]}, env, player)
        check(shot["result"] == "applied", shot)
        check(session.identity["device_id"] in server.store.screenshots, server.store.screenshots)
        check(not session.paused, "screenshot paused the trainer")
        server.store.force_review = None
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
