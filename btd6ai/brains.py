"""One learned network per map (a run folder). A chosen run is the default foundation: a new map
copies that network once, then keeps learning its own. Changing the default does not overwrite a map
that already has a brain; that only happens when the control panel asks for it."""
import json
import os
import shutil

import numpy as np

_EXPLORE_FLOATS = ("eps_start", "eps_end")
_EXPLORE_INTS = ("eps_hold_episodes", "eps_decay_episodes")


def _ui_dir(runs_dir):
    return os.path.join(runs_dir, "_ui")


def default_file(runs_dir):
    return os.path.join(runs_dir, "default_brain.json")


def get_default(runs_dir):
    path = default_file(runs_dir)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            name = json.load(f).get("run") or ""
    except (OSError, ValueError):
        return None
    name = str(name).strip()
    return name or None


def set_default(runs_dir, run_name):
    os.makedirs(runs_dir, exist_ok=True)
    path = default_file(runs_dir)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"run": str(run_name or "").strip()}, f, indent=1)
    os.replace(tmp, path)


def list_brains(runs_dir):
    """Run folders that hold a network, oldest name first. Each entry is {run, episodes}."""
    out = []
    if not os.path.isdir(runs_dir):
        return out
    for name in sorted(os.listdir(runs_dir)):
        if name.startswith("_"):
            continue
        model = os.path.join(runs_dir, name, "model.npz")
        if not os.path.isfile(model):
            continue
        episodes = None
        try:
            with np.load(model) as z:
                episodes = int(z["episodes"]) if "episodes" in z.files else None
        except Exception:
            episodes = None
        out.append({"run": name, "episodes": episodes})
    return out


def settings_file(runs_dir):
    return os.path.join(_ui_dir(runs_dir), "settings.json")


def read_settings(runs_dir):
    path = settings_file(runs_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_settings(runs_dir, values):
    os.makedirs(_ui_dir(runs_dir), exist_ok=True)
    data = read_settings(runs_dir)
    for key in _EXPLORE_FLOATS:
        if key in values and values[key] is not None:
            data[key] = float(values[key])
    for key in _EXPLORE_INTS:
        if key in values and values[key] is not None:
            data[key] = int(values[key])
    if values.get("hero_name"):
        data["hero_name"] = str(values["hero_name"])
    if "hero_enabled" in values:
        data["hero_enabled"] = bool(values["hero_enabled"])
    path = settings_file(runs_dir)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)
    return data


def apply_settings(cfg, runs_dir):
    """The control panel's exploration knobs override config.json for the next launch."""
    saved = read_settings(runs_dir)
    if not saved:
        return
    agent = cfg.setdefault("agent", {})
    for key in _EXPLORE_FLOATS:
        if key in saved:
            agent[key] = float(saved[key])
    for key in _EXPLORE_INTS:
        if key in saved:
            agent[key] = int(saved[key])


def install_foundation(src_model, dst_model, build):
    """Copy another map's network onto `dst_model` and fit it to this map's towers and slots.

    Hidden layers stay. Slot outputs are rebuilt for THIS map (the other map's spot numbers mean
    different ground), starting from that tower's buy-value plus this map's spot notes.
    """
    from .dqn import expand_brain, widen_for_slots, widen_for_targets

    os.makedirs(os.path.dirname(os.path.abspath(dst_model)), exist_ok=True)
    expand_brain(src_model, dst_model, build.T)
    if build.n_target:
        widen_for_targets(dst_model, dst_model, build.T)
    if build.slot_pick:
        widen_for_slots(dst_model, dst_model, build.T, build.n_slots, build.SLOT0, None)


def consume_reseed(run_dir, model_path, replay_path, build, runs_dir, log=None):
    """If this run has a reseed.flag, replace its network with that foundation.

    Returns the episode count this map had already played (so the log is not replaced by the other
    map's count), or None when there was nothing to do. The old network and replay are kept beside
    the run as *.before_reseed. This map's prices and spot notes are not touched.
    """
    flag = os.path.join(run_dir, "reseed.flag")
    if not os.path.isfile(flag):
        return None
    try:
        with open(flag, encoding="utf-8") as f:
            src_name = f.read().strip()
    except OSError:
        return None
    try:
        os.remove(flag)
    except OSError:
        pass
    run_name = os.path.basename(os.path.normpath(run_dir))
    if not src_name or src_name == run_name:
        if log is not None:
            log.warning("reseed skipped (source %s)", src_name or "empty")
        return None
    src = os.path.join(runs_dir, src_name, "model.npz")
    if not os.path.isfile(src):
        if log is not None:
            log.warning("reseed skipped: %s has no saved network", src_name)
        return None
    kept = 0
    backup = model_path + ".before_reseed"
    had = os.path.isfile(model_path)
    if had:
        try:
            with np.load(model_path) as z:
                kept = int(z["episodes"]) if "episodes" in z.files else 0
        except Exception:
            kept = 0
        shutil.copy2(model_path, backup)
    try:
        install_foundation(src, model_path, build)
    except Exception as exc:
        if had and os.path.isfile(backup):
            shutil.copy2(backup, model_path)
        if log is not None:
            log.error("could not install the foundation from %s (%s)", src_name, exc)
        return None
    if replay_path and os.path.isfile(replay_path):
        try:
            os.replace(replay_path, replay_path + ".before_reseed")
        except OSError:
            pass
    if log is not None:
        log.info("foundation %s installed for %s (this map had played %d games; exploration restarts)",
                 src_name, run_name, kept)
    return kept
