"""One ZIP per finished game. The optional highlight photo is the only screenshot allowed."""
import io
import json
import os
import zipfile

import numpy as np

from btd6ai.dist.httpapi import DiskGuard
from btd6ai.dist.protocol import canonical, sha256_bytes

SCHEMA = "btd6ai.gamezip.v1"
REPLAY_KEYS = ("s", "a", "r", "s2", "m2", "d", "g", "n", "i")
# The server archives a complete game only up to this many replay rows.
MAX_REPLAY_ROWS = 8192


def knowledge_delta(before, after, keys):
    """Changed knowledge keys only. Values replace the server's key; they are not added to it."""
    delta = {"semantics": "replace_changed_keys", "keys": {}}
    for key in keys:
        old = before.get(key)
        new = after.get(key)
        if old == new:
            continue
        if isinstance(new, dict) and isinstance(old, dict):
            changed = {name: value for name, value in new.items() if old.get(name) != value}
            removed = [name for name in old if name not in new]
            if changed or removed:
                delta["keys"][key] = {"set": changed, "removed": removed}
        elif isinstance(new, list) and isinstance(old, list) and new[:len(old)] == old:
            extra = new[len(old):]
            if extra:
                delta["keys"][key] = {"append": extra}
        else:
            delta["keys"][key] = {"set": new}
    return delta


def snapshot_knowledge(knowledge):
    keys = tuple(getattr(knowledge, "KEYS", ()) or ())
    return {key: json.loads(json.dumps(getattr(knowledge, key))) for key in keys}


def episode_arrays(agent):
    """This game's n-step transitions, in order, after the terminal flush and any reward edits."""
    steps = int(getattr(agent, "_ep_steps", 0) or 0)
    replay = agent.replay
    obs = int(replay.s.shape[1]) if replay.s.ndim == 2 else 0
    actions = int(replay.m2.shape[1]) if replay.m2.ndim == 2 else 0
    if steps <= 0:
        return {
            "s": np.zeros((0, obs), np.float32),
            "a": np.zeros((0,), np.int32),
            "r": np.zeros((0,), np.float32),
            "s2": np.zeros((0, obs), np.float32),
            "m2": np.zeros((0, actions), bool),
            "d": np.zeros((0,), np.float32),
            "g": np.zeros((0,), np.float32),
            "n": np.int64(0),
            "i": np.int64(0),
            "partial": False,
        }
    if steps > replay.cap or steps > MAX_REPLAY_ROWS:
        # Over the cap, or more rows than the server will train. Leave the replay out
        # and mark the game partial so the missing rows are not invented.
        return {"partial": True, "steps": steps, "n": np.int64(steps), "i": np.int64(0)}
    idx = np.asarray([(int(agent._ep_i) + i) % replay.cap for i in range(steps)], dtype=np.int64)
    return {
        "s": np.asarray(replay.s[idx], np.float32),
        "a": np.asarray(replay.a[idx], np.int32),
        "r": np.asarray(replay.r[idx], np.float32),
        "s2": np.asarray(replay.s2[idx], np.float32),
        "m2": np.asarray(replay.m2[idx]),
        "d": np.asarray(replay.d[idx], np.float32),
        "g": np.asarray(replay.g[idx], np.float32),
        "n": np.int64(steps),
        "i": np.int64(steps),
        "partial": False,
    }


def _npz_bytes(arrays):
    bio = io.BytesIO()
    payload = {key: arrays[key] for key in REPLAY_KEYS if key in arrays}
    np.savez(bio, **payload)
    return bio.getvalue()


def _json_bytes(obj):
    return (canonical(obj) + "\n").encode("utf-8")


def build_zip(metadata, actions, towers, pops, rewards, knowledge, result, diagnostics, arrays, highlight=None):
    """Return (zip bytes, manifest dict). File digests cover the bytes stored in the zip.

    `highlight` is optional JPEG or PNG bytes. It is stored as highlight.jpg or highlight.png.
    """
    files = {
        "metadata.json": _json_bytes(metadata),
        "actions.jsonl": ("".join(canonical(row) + "\n" for row in actions)).encode("utf-8"),
        "towers.json": _json_bytes(towers),
        "pops.jsonl": ("".join(canonical(row) + "\n" for row in pops)).encode("utf-8"),
        "rewards.json": _json_bytes(rewards),
        "knowledge_delta.json": _json_bytes(knowledge),
        "result.json": _json_bytes(result),
        "diagnostics.json": _json_bytes(diagnostics),
    }
    if not arrays.get("partial"):
        files["replay.npz"] = _npz_bytes(arrays)
    if highlight:
        raw = bytes(highlight)
        if raw[:2] == b"\xff\xd8":
            files["highlight.jpg"] = raw
        elif raw[:8] == b"\x89PNG\r\n\x1a\n":
            files["highlight.png"] = raw
    # The manifest lists every other file. Its own bytes are covered by the zip hash on upload,
    # because a file cannot contain a digest of itself.
    manifest = {
        "schema": SCHEMA,
        "files": {name: {"sha256": sha256_bytes(data), "bytes": len(data)} for name, data in sorted(files.items())},
        "game_id": metadata.get("game_id"),
        "trainer_id": metadata.get("trainer_id"),
        "device_id": metadata.get("device_id"),
        "map_id": metadata.get("map_id"),
        "map_revision": metadata.get("map_revision"),
        "sweep_revision": metadata.get("sweep_revision"),
        "alignment_verified": metadata.get("alignment_verified"),
        "fingerprint": metadata.get("fingerprint"),
        "mode": metadata.get("mode"),
        "hero": metadata.get("hero"),
        "model_id": metadata.get("model_id"),
        "replay_partial": bool(arrays.get("partial")),
    }
    files["manifest.json"] = _json_bytes(manifest)
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            zf.writestr(name, files[name])
    return bio.getvalue(), manifest


def write_zip(path, blob):
    """Atomic write. On failure the previous file at `path`, if any, is left alone."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise DiskGuard(str(exc))
