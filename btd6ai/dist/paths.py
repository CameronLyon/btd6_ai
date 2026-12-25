"""Directories for the distributed cache. These never sit inside a standalone run folder."""
import os
import re

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_id(value, what="id"):
    """A single path segment. Rejects slashes so a map id cannot escape its folder."""
    text = _SAFE.sub("_", str(value or "").strip()).strip("._")
    if not text or text in (".", ".."):
        raise ValueError("bad %s" % what)
    return text[:80]


def root(runs):
    return os.path.join(runs, "_distributed")


def identity_path(runs):
    return os.path.join(root(runs), "identity.json")


def latch_path(runs):
    return os.path.join(root(runs), "kill.latch")


def map_root(runs, map_id):
    return os.path.join(root(runs), "maps", safe_id(map_id, "map id"))


def local_dir(runs, map_id):
    return os.path.join(map_root(runs, map_id), "local")


def cache_dir(runs, map_id, kind):
    if kind not in ("model", "knowledge", "geometry", "pending", "queue", "held", "games"):
        raise ValueError("bad cache kind")
    return os.path.join(map_root(runs, map_id), kind)


def status_path(runs):
    return os.path.join(runs, "_ui", "dist_status.json")


def inbox_dir(runs):
    return os.path.join(runs, "_ui", "dist_inbox")


def launch_mode_path(runs):
    return os.path.join(runs, "_ui", "launch_mode.json")


def open_start_path(runs):
    return os.path.join(root(runs), "open_start.json")
