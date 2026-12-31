"""A small status file the control panel reads. The trainer writes it; the panel never shares the process.

Activations (the node picture) are written only while the panel's heartbeat is fresh, and at most a few
times a second, so a closed panel costs one tiny status write a second and an open one stays cheap.
"""
import json
import os
import threading
import time

import numpy as np


def ui_dir(runs_dir):
    path = os.path.join(runs_dir, "_ui")
    os.makedirs(path, exist_ok=True)
    return path


def send_command(runs_dir, cmd):
    inbox = os.path.join(ui_dir(runs_dir), "inbox")
    os.makedirs(inbox, exist_ok=True)
    path = os.path.join(inbox, "cmd_%d.json" % time.time_ns())
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cmd, f)
    os.replace(tmp, path)


def send_remote(runs_dir, cmd):
    """A command for the trainer window itself (start, stop, shut down). The training loop does not read these."""
    folder = os.path.join(ui_dir(runs_dir), "remote")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "cmd_%d.json" % time.time_ns())
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cmd, f)
    os.replace(tmp, path)


def take_remote(runs_dir):
    """Commands waiting for the trainer window, oldest first. Each one is removed as it is read."""
    folder = os.path.join(runs_dir, "_ui", "remote")
    if not os.path.isdir(folder):
        return []
    out = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as f:
                item = json.load(f)
            os.remove(path)
        except (OSError, ValueError):
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def heartbeat_path(runs_dir):
    return os.path.join(runs_dir, "_ui", "heartbeat")


def touch_heartbeat(runs_dir):
    os.makedirs(os.path.join(runs_dir, "_ui"), exist_ok=True)
    path = heartbeat_path(runs_dir)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(time.time()))


def pause_path(runs_dir):
    return os.path.join(runs_dir, "_ui", "pause")


def presence_path(runs_dir):
    return os.path.join(runs_dir, "_ui", "presence.json")


def presence_age(runs_dir):
    """Seconds since the trainer last said it is alive, or None when it has not."""
    try:
        with open(presence_path(runs_dir), encoding="utf-8") as f:
            data = json.load(f)
        return max(0.0, time.time() - float(data["ts"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def session_path(runs_dir):
    return os.path.join(runs_dir, "_ui", "session.json")


def switch_path(runs_dir):
    return os.path.join(runs_dir, "_ui", "switch.json")


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def begin_session(runs_dir):
    """Mark a new training session and remember how long each log already is.

    The panel shows only lines written after this, and it ignores
    status left over from the previous session.
    """
    cuts = {}
    if os.path.isdir(runs_dir):
        for name in os.listdir(runs_dir):
            path = os.path.join(runs_dir, name, "train.log")
            if not os.path.isfile(path):
                continue
            try:
                cuts[path] = os.path.getsize(path)
            except OSError:
                pass
    payload = {"started": time.time(), "logs": cuts}
    dest = session_path(runs_dir)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, dest)
    return payload


def status_floor(runs_dir):
    """Status older than this belongs to a previous session or to the map being switched away from."""
    floor = 0.0
    session = _read_json(session_path(runs_dir)) or {}
    try:
        floor = float(session.get("started") or 0)
    except (TypeError, ValueError):
        floor = 0.0
    switch = _read_json(switch_path(runs_dir)) or {}
    # While a switch is in progress, hide every status line, including one the
    # trainer publishes as it is stopping.
    if switch.get("phase") == "working":
        return 1e18
    try:
        floor = max(floor, float(switch.get("ts") or 0))
    except (TypeError, ValueError):
        pass
    return floor


def live_is_current(live, floor):
    """False when this status was written before the latest session or map switch."""
    if not floor:
        return True
    ts = (live or {}).get("ts")
    if not ts:
        return False
    try:
        return float(ts) >= float(floor) - 0.05
    except (TypeError, ValueError):
        return False


class Presence:
    """The trainer writes this from the moment it starts until it exits, including the long
    stretch before the first decision. The panel uses it to tell 'running' from 'not open'."""

    def __init__(self, runs_dir, run_name=""):
        self.path = presence_path(runs_dir)
        self.run = run_name
        self.phase = "starting"
        self._stop = threading.Event()
        self._thread = None

    def start(self, phase="starting"):
        self.phase = phase
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._beat()
        self._thread = threading.Thread(target=self._loop, name="trainer-presence", daemon=True)
        self._thread.start()
        return self

    def set_phase(self, phase):
        self.phase = phase

    def stop(self):
        self._stop.set()
        try:
            os.remove(self.path)
        except OSError:
            pass

    def _loop(self):
        while not self._stop.wait(0.8):
            self._beat()

    def _beat(self):
        payload = {"ts": time.time(), "pid": os.getpid(), "run": self.run, "phase": self.phase}
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


def _threats(env):
    """Special bloons in the round being played, or about to be started."""
    model = getattr(env, "model", None)
    if model is None or not hasattr(model, "threat_text"):
        return "—"
    try:
        return model.threat_text(getattr(env, "rounds_done", 0))
    except Exception:
        return "—"


class LiveFeed:
    def __init__(self, runs_dir, run_name, log_path=""):
        self.runs = runs_dir
        self.run = run_name
        self.log_path = log_path
        self.meta = {}
        self._last = {}
        self._next = 0.0
        self._watch_until = 0.0
        self._watching = False
        self._pause_until = 0.0
        self._paused = False
        self._cmd_at = 0.0
        root = ui_dir(runs_dir)
        self.live_path = os.path.join(root, "live.json")
        self.act_path = os.path.join(root, "act.npz")
        self.inbox = os.path.join(root, "inbox")
        self.pause_file = os.path.join(root, "pause")
        self.heart = os.path.join(root, "heartbeat")

    def watching(self):
        now = time.time()
        if now < self._watch_until:
            return self._watching
        self._watch_until = now + 0.5
        try:
            self._watching = (now - os.path.getmtime(self.heart)) < 2.0
        except OSError:
            self._watching = False
        return self._watching

    def paused(self):
        now = time.time()
        if now < self._pause_until:
            return self._paused
        self._pause_until = now + 0.3
        self._paused = os.path.isfile(self.pause_file)
        return self._paused

    def commands_due(self):
        now = time.time()
        if now < self._cmd_at:
            return False
        self._cmd_at = now + 1.0
        return True

    def drain(self):
        if not os.path.isdir(self.inbox):
            return []
        out = []
        for name in sorted(os.listdir(self.inbox)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(self.inbox, name)
            try:
                with open(path, encoding="utf-8") as f:
                    item = json.load(f)
                os.remove(path)
            except (OSError, ValueError):
                continue
            if isinstance(item, dict):
                out.append(item)
        return out

    def note_net_update(self, finished):
        """A network update is about to start. `finished` is how many updates have already completed."""
        self._net_seq = int(getattr(self, "_net_seq", 0)) + 1
        path = os.path.join(ui_dir(self.runs), "net_update.json")
        payload = {"n": int(finished) + 1, "seq": self._net_seq, "ts": time.time(), "run": self.run}
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, path)
        except OSError:
            pass

    def note_decision(self, env, agent, obs, mask, action, reason, info, force=False):
        now = time.time()
        watch = self.watching()
        if not force and now < self._next:
            return
        self._next = now + (0.28 if watch else 1.0)
        try:
            payload = self._payload(env, agent, obs, mask, action, reason, info, watch)
            self._write(payload)
        except Exception:
            return

    def note_hud(self, env, force=False):
        """Refresh cash, lives and the round while a round is running and no new decision is made."""
        now = time.time()
        if not force and now < getattr(self, "_hud_next", 0.0):
            return
        self._hud_next = now + 1.0
        if not self._last:
            return
        payload = dict(self._last)
        if getattr(env, "hud_money", None) is not None:
            payload["money"] = int(env.hud_money)
        if getattr(env, "hud_round", None) is not None:
            payload["round"] = int(env.hud_round)
        if getattr(env, "hud_last", None) is not None:
            payload["max_round"] = int(env.hud_last)
        if getattr(env, "hud_lives", None) is not None:
            payload["lives"] = int(env.hud_lives)
        payload["ts"] = now
        payload["phase"] = "in game"
        try:
            self._write(payload)
            self._last = payload
        except Exception:
            return

    def note_status(self, env, agent, phase):
        """A line when the trainer is paused or between games and has no fresh decision."""
        try:
            payload = dict(self._last)
            payload.update(self._common(env, agent))
            payload["phase"] = phase
            payload["ts"] = time.time()
            self._write(payload)
        except Exception:
            return

    def publish_meta(self):
        try:
            payload = dict(self._last)
            payload.update(self.meta)
            payload["ts"] = time.time()
            if "phase" not in payload:
                payload["phase"] = "between games"
            self._write(payload)
        except Exception:
            return

    def _common(self, env, agent):
        visits = getattr(agent, "visits", None)
        tried = int((visits > 0).sum()) if visits is not None else 0
        layers = [int(agent.net.W[0].shape[0])]
        for w in agent.net.W:
            layers.append(int(w.shape[1]))
        disabled = []
        try:
            disabled = list(getattr(env.model.k, "disabled", {}) or {})
        except Exception:
            disabled = []
        return {
            "run": self.run,
            "log": self.log_path,
            "label": self.meta.get("label") or "",
            "default": self.meta.get("default") or "",
            "episode": int(getattr(agent, "episodes", 0)),
            "epsilon": round(float(agent.epsilon()), 4),
            "eps_hold": int(agent.cfg.get("eps_hold_episodes", 0) or 0),
            "eps_decay": int(agent.cfg.get("eps_decay_episodes", 1) or 1),
            "eps_end": float(agent.cfg.get("eps_end", 0.0)),
            "eps_start": float(agent.cfg.get("eps_start", 0.0)),
            "updates": int(getattr(agent, "updates", 0)),
            "replay": int(getattr(agent.replay, "n", 0)),
            "round": int(env.hud_round if getattr(env, "hud_round", None) is not None else getattr(env, "rounds_done", 0)),
            "lives": int(env.hud_lives if getattr(env, "hud_lives", None) is not None else getattr(env, "lives", 0)),
            "money": int(env.hud_money if getattr(env, "hud_money", None) is not None else getattr(env, "money", 0)),
            "max_round": int(env.hud_last if getattr(env, "hud_last", None) else getattr(getattr(env, "model", None), "max_round", 0) or 0),
            "n_actions": int(getattr(env, "n_actions", 0)),
            "obs_dim": int(getattr(env, "obs_dim", 0)),
            "layers": layers,
            "tried": tried,
            "curiosity_left": round(float(getattr(env, "_curiosity_left", 0.0)), 2),
            "disabled": disabled[:12],
            "towers": env.model.describe() if getattr(env, "model", None) is not None else "",
            "threats": _threats(env),
            "best": self.meta.get("best", 0),
            "avg10": self.meta.get("avg10", 0),
            "wins": self.meta.get("wins", 0),
            "recent": self.meta.get("recent") or [],
            "last_score": self.meta.get("last_score") or "",
            "learned": self.meta.get("learned") or "",
            "loss": self.meta.get("loss", ""),
            "gamma": float(agent.cfg.get("gamma", 0.0)),
            "n_step": int(agent.cfg.get("n_step", 0)),
        }

    def _payload(self, env, agent, obs, mask, action, reason, info, watch):
        payload = self._common(env, agent)
        payload["ts"] = time.time()
        payload["phase"] = "paused" if self._paused else "in game"
        payload["reason"] = reason or ""
        payload["action"] = int(action)
        try:
            payload["did"] = env.model.describe_action(int(action))
        except Exception:
            payload["did"] = "action %s" % action
        if isinstance(info, dict):
            payload["event"] = info.get("event") or ""
            payload["detail"] = info.get("desc") or ""
            payload["step_reward"] = round(float(info.get("reward") or 0.0), 3)
            if info.get("status") == "defeat" and info.get("desc"):
                payload["did"] = info["desc"]
        want = []
        q = None
        try:
            # One forward pass. The node picture needs the hidden layers; the "what it wants" list only needs Q.
            if watch:
                acts, q = agent.trace(obs)
                try:
                    self._write_acts(acts, q, int(action))
                except Exception:
                    pass
            else:
                q = agent.q_values(obs)
            legal = np.flatnonzero(mask) if mask is not None else np.arange(q.shape[0])
            if len(legal):
                scores = q[legal]
                k = min(5, len(legal))
                pick = np.argpartition(-scores, k - 1)[:k]
                order = pick[np.argsort(-scores[pick])]
                for i in order:
                    a = int(legal[i])
                    want.append({"action": a, "q": round(float(scores[i]), 2),
                                 "desc": env.model.describe_action(a)})
        except Exception:
            want = []
        payload["want"] = want
        return payload

    def _write_acts(self, acts, q, chosen):
        packed = {"chosen": np.int32(chosen)}
        for i, layer in enumerate(acts):
            layer = np.asarray(layer, np.float32).ravel()
            if i == 0:
                values = np.clip(layer, 0.0, 1.0) * 255.0
            elif i == len(acts) - 1:
                src = np.asarray(q, np.float32).ravel()
                if src.shape[0] != layer.shape[0]:
                    src = layer
                shifted = src - float(src.max()) if src.size else src
                weights = np.exp(np.clip(shifted, -6.0, 0.0))
                peak = float(weights.max()) if weights.size else 1.0
                values = weights / (peak or 1.0) * 255.0
            else:
                peak = float(layer.max()) if layer.size else 1.0
                values = layer / (peak if peak > 1e-6 else 1.0) * 255.0
            packed["a%d" % i] = np.clip(values, 0, 255).astype(np.uint8)
        tmp = self.act_path + ".tmp.npz"
        np.savez(tmp, **packed)
        os.replace(tmp, self.act_path)

    def _write(self, payload):
        self._last = payload
        tmp = self.live_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, self.live_path)
