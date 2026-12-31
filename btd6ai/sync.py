"""Keeps this PC's copy of the bot in step with other PCs through a shared cloud folder (Drive, Dropbox, OneDrive, Syncthing).

What is shared: the code (*.py), shared_settings.json (the reward and the other settings both PCs should agree on),
the shared map spots (maps/*.canon.*), assets and docs. What is NOT: config.json (screen, calibration, hotkeys),
discord_bot.json (the token), runs/, calibration/, debug/, anything else.

How, without ever overwriting someone's edit:
  * every shared file is compared with three things: this PC's copy, the shared copy, and what both were when this PC last
    synced (its "base"). Only this PC changed it -> it is copied to the shared folder. Only the other PC changed it -> it is
    copied here (the old file is kept in .sync/backup/). Both changed it -> a conflict: this PC's file stays, the other
    version is saved in .sync/conflicts/, and the report says so. shared_settings.json is merged value by value instead.
  * a code update is applied only when every file of it has fully arrived (the cloud service syncs file by file), every
    Python file in it compiles, and then all of it is written at once.
  * nothing is ever deleted by a sync.
The training loop calls Sync.run() when it starts and between games. A code update takes effect at the next restart; the report
says "restart_needed".
"""
import fnmatch
import hashlib
import json
import logging
import os
import py_compile
import shutil
import tempfile
import time

log = logging.getLogger("sync")

SHARE = ("*.py", "btd6ai/*.py", "btd6ai/assets/*", "btd6ai/testdata/*", "btd6ai/testdata/shared/*", "maps/*.canon.json",
         "maps/*.canon.jpg", "shared_settings.json", "requirements.txt", "README.md", "START_HERE.md", "btd6ai/README.md")
NOT_SHARED = ("scan5.py", "*.pyc", "__pycache__/*", "*/__pycache__/*", "*.tmp", "*conflicted copy*")
JSON_MERGE = ("shared_settings.json",)
MANIFEST = "MANIFEST.json"
LOCAL_DIR = ".sync"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _wanted(rel):
    rel = rel.replace("\\", "/")
    if any(fnmatch.fnmatch(rel, p) for p in NOT_SHARED):
        return False
    return any(fnmatch.fnmatch(rel, p) and (p.count("/") == rel.count("/") or p.endswith("*")) for p in SHARE)


def _scan(root):
    out = {}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (LOCAL_DIR, "runs", "debug", "calibration", ".git", "__pycache__", "_backup")]
        for name in files:
            rel = os.path.relpath(os.path.join(base, name), root).replace("\\", "/")
            if _wanted(rel):
                out[rel] = os.path.join(base, name)
    return out


def _atomic_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".sync.tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def merge3(base, ours, theirs, path="", conflicts=None):
    """Value-by-value three-way merge of JSON values. Where both sides changed the same value to different things, ours stays
    and the path is added to `conflicts`."""
    if conflicts is None:
        conflicts = []
    if ours == theirs:
        return ours
    if ours == base:
        return theirs
    if theirs == base:
        return ours
    if isinstance(ours, dict) and isinstance(theirs, dict):
        b = base if isinstance(base, dict) else {}
        out = {}
        for key in list(ours) + [k for k in theirs if k not in ours]:
            sub = "%s/%s" % (path, key)
            if key in ours and key in theirs:
                out[key] = merge3(b.get(key), ours[key], theirs[key], sub, conflicts)
            elif key in ours:
                if key in b and b[key] == ours[key]:
                    continue                       # they removed it and we did not touch it
                out[key] = ours[key]
            else:
                if key in b and b[key] == theirs[key]:
                    continue                       # we removed it and they did not touch it
                out[key] = theirs[key]
        return out
    conflicts.append(path or "/")
    return ours


class Sync:
    def __init__(self, root, shared_dir, machine, runs=None):
        self.root = os.path.abspath(root)
        self.shared = os.path.abspath(shared_dir)
        self.code = os.path.join(self.shared, "code")
        self.machine = str(machine or "pc")
        self.local = os.path.join(self.root, LOCAL_DIR)
        self.state_path = os.path.join(self.local, "state.json")
        self._last_run = 0.0
        self.interval_s = 120.0

    # -------------------------------------------------------------------------------------------------- one sync
    def run(self, adopt_shared=False, dry_run=False):
        """Pull what changed elsewhere, push what changed here. Returns a report dict."""
        self._last_run = time.time()
        rep = {"pulled": [], "pushed": [], "conflicts": [], "merged": [], "incomplete": [], "errors": [],
               "restart_needed": False, "skipped": "", "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            os.makedirs(self.code, exist_ok=True)
        except OSError as exc:
            rep["errors"].append("the shared folder cannot be used (%s)" % exc)
            return rep
        state = _read_json(self.state_path, {}) or {}
        base = dict(state.get("base") or {})
        man = _read_json(os.path.join(self.code, MANIFEST), None)
        theirs = dict((man or {}).get("files") or {})
        # a code update that is still arriving: every file named in the manifest has to be here and whole
        for rel, want in theirs.items():
            p = os.path.join(self.code, rel)
            if not os.path.isfile(p) or sha(p) != want:
                rep["incomplete"].append(rel)
        if rep["incomplete"]:
            rep["skipped"] = "the shared folder is still syncing (%d file(s) not complete yet)" % len(rep["incomplete"])
            self._save_report(rep)
            return rep
        mine_paths = _scan(self.root)
        mine = {rel: sha(p) for rel, p in mine_paths.items()}
        pull, push, merge, conflict = [], [], [], []
        for rel in sorted(set(mine) | set(theirs)):
            L, S, B = mine.get(rel), theirs.get(rel), base.get(rel)
            if L == S:
                continue
            if S is None:
                copy = os.path.join(self.code, rel)
                if B is None or L != B or (os.path.isfile(copy) and sha(copy) == L):
                    push.append(rel)                       # new here, changed here and never shared, or shared but dropped from the list
                continue                                   # (shared copy gone: never delete from a sync)
            if L is None:
                pull.append(rel)
                continue
            if B is None:                                  # both exist and differ, and this PC has never synced this file
                (pull if adopt_shared else conflict).append(rel)
                continue
            if L == B:
                pull.append(rel)
            elif S == B:
                push.append(rel)
            elif rel in JSON_MERGE:
                merge.append(rel)
            else:
                conflict.append(rel)
        if dry_run:
            rep.update(pulled=pull, pushed=push, merged=merge, conflicts=conflict, skipped="dry run")
            return rep
        # ---- stage and check everything that comes in before anything is written
        stage = tempfile.mkdtemp(prefix="sync_", dir=self._ensure(self.local))
        incoming = {}
        try:
            for rel in pull:
                incoming[rel] = os.path.join(self.code, rel)
            merged_text = {}
            for rel in merge:
                ours = _read_json(mine_paths[rel], {})
                their = _read_json(os.path.join(self.code, rel), {})
                basej = _read_json(os.path.join(self.local, "base", rel), {})
                clashes = []
                out = merge3(basej, ours, their, "", clashes)
                p = os.path.join(stage, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                _write_json(p, out)
                merged_text[rel] = p
                if clashes:
                    rep["conflicts"].extend("%s:%s" % (rel, c) for c in clashes)
            for rel, src in list(incoming.items()) + list(merged_text.items()):
                if rel.endswith(".py"):
                    try:
                        py_compile.compile(src, cfile=os.path.join(stage, "chk.pyc"), doraise=True)
                    except py_compile.PyCompileError as exc:
                        rep["errors"].append("%s from the shared folder does not compile (%s): the update was not applied" % (rel, exc.msg.strip()))
                        self._save_report(rep)
                        return rep
            # ---- apply
            stamp = time.strftime("%Y%m%d_%H%M%S")
            for rel, src in list(incoming.items()) + list(merged_text.items()):
                dst = os.path.join(self.root, rel)
                if os.path.isfile(dst):
                    _atomic_copy(dst, os.path.join(self.local, "backup", stamp, rel))
                _atomic_copy(src, dst)
                if rel.endswith(".py"):
                    rep["restart_needed"] = True
                (rep["merged"] if rel in merged_text else rep["pulled"]).append(rel)
            for rel in conflict:
                _atomic_copy(os.path.join(self.code, rel), os.path.join(self.local, "conflicts", rel + "." + "theirs"))
                rep["conflicts"].append(rel)
            # ---- push (the merged settings go back too, so both PCs end with the same file)
            now = {rel: sha(os.path.join(self.root, rel)) for rel in set(mine) | set(incoming) | set(merged_text) if
                   os.path.isfile(os.path.join(self.root, rel))}
            to_push = [rel for rel in push + list(merged_text) if rel in now]
            for rel in to_push:
                _atomic_copy(os.path.join(self.root, rel), os.path.join(self.code, rel))
                theirs[rel] = now[rel]
                rep["pushed"].append(rel)
            if to_push:
                _write_json(os.path.join(self.code, MANIFEST), {
                    "seq": int((man or {}).get("seq", 0)) + 1, "by": self.machine, "ts": rep["ts"], "files": theirs})
            # ---- remember what both sides are now
            for rel in sorted(set(now) | set(theirs)):
                if rel in conflict:
                    continue
                if now.get(rel) is not None and now.get(rel) == theirs.get(rel):
                    base[rel] = now[rel]
                    if rel in JSON_MERGE:
                        _atomic_copy(os.path.join(self.root, rel), os.path.join(self.local, "base", rel))
            _write_json(self.state_path, {"base": base, "machine": self.machine, "ts": rep["ts"]})
        except OSError as exc:
            rep["errors"].append("file error: %s" % exc)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        if rep["restart_needed"]:
            _write_json(os.path.join(self.local, "restart_needed.json"), {"files": rep["pulled"], "ts": rep["ts"]})
        self._save_report(rep)
        return rep

    def maybe_run(self, every_s=120.0):
        """run(), but not more often than every_s seconds. None when it was too soon."""
        now = time.time()
        if now - self._last_run < every_s:
            return None
        self._last_run = now
        return self.run()

    # -------------------------------------------------------------------------------------------------- helpers
    def _ensure(self, path):
        os.makedirs(path, exist_ok=True)
        return path

    def _save_report(self, rep):
        try:
            _write_json(os.path.join(self.local, "last_report.json"), rep)
        except OSError:
            pass

    def summary(self, rep):
        """One plain line for the log or the panel."""
        if rep.get("errors"):
            return "Shared folder: " + "; ".join(rep["errors"])
        if rep.get("skipped"):
            return "Shared folder: " + rep["skipped"]
        bits = []
        if rep["pulled"] or rep["merged"]:
            bits.append("got %d file(s) from the other PC" % (len(rep["pulled"]) + len(rep["merged"])))
        if rep["pushed"]:
            bits.append("shared %d file(s)" % len(rep["pushed"]))
        if rep["conflicts"]:
            bits.append("%d CONFLICT(S) left alone: %s" % (len(rep["conflicts"]), ", ".join(rep["conflicts"][:4])))
        if rep["restart_needed"]:
            bits.append("restart the trainer to load the new code")
        return "Shared folder: " + ("; ".join(bits) if bits else "in step")


def from_config(root, cfg):
    """A Sync for this config's "sync" section, or None when sharing is not set up."""
    sc = (cfg or {}).get("sync") or {}
    if not sc.get("enabled", True) or not sc.get("dir"):
        return None
    return Sync(root, sc["dir"], sc.get("machine") or os.environ.get("COMPUTERNAME") or "pc")


def apply_shared_settings(cfg, root):
    """Lay shared_settings.json over a config dict (in place), the same way config.load_config does. True if there was a file."""
    from .config import deep_merge, shared_settings
    data = shared_settings(root)
    if data:
        deep_merge(cfg, data)
    return bool(data)
