"""Remote actions. A kill latch stays until clear_kill or a local clear, then Resume."""
import json
import os

from btd6ai.dist.paths import latch_path
from btd6ai.dist.protocol import parse_time, utc_now


ACTIONS = ("stop", "resume", "skip_round", "kill", "clear_kill", "sync", "exploration", "screenshot")


def load_latch(runs):
    path = latch_path(runs)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {"at": "", "by": "unknown", "latched": True}
    if isinstance(data, dict) and data.get("latched", True):
        return data
    return None


def write_latch(runs, source):
    path = latch_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = {"latched": True, "at": utc_now(), "by": source}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(body, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return body


def clear_latch(runs):
    """Drop the latch. Resume, stop, and sync must not call this."""
    path = latch_path(runs)
    try:
        os.remove(path)
    except OSError:
        pass


def validate_exploration(params):
    """0 through 100 inclusive. Anything else is rejected."""
    if not isinstance(params, dict) or "percent" not in params:
        return None, "exploration needs a percent from 0 to 100"
    try:
        value = float(params.get("percent"))
    except (TypeError, ValueError):
        return None, "exploration percent is not a number"
    if value != value or value in (float("inf"), float("-inf")):
        return None, "exploration percent is not a number"
    if value < 0 or value > 100:
        return None, "exploration percent must be from 0 to 100"
    return value, ""


def command_expired(cmd, now):
    when = parse_time(cmd.get("expires_at"))
    if when is None:
        return False
    return now > when


def release_inputs(env):
    """Drop a tower on the cursor and let go of keys. Best effort."""
    game = getattr(env, "game", None)
    if game is not None:
        for name in ("cancel_placement", "ensure_closed"):
            fn = getattr(game, name, None)
            if fn is None:
                continue
            try:
                fn()
            except Exception:
                pass
    try:
        import pydirectinput as pdi
        for key in ("space", "q", "w", "e", "r", "t", "y", "u", "i", "o", "p", "a", "s", "d", "f", "g", "h", "j", "k", "l", "z", "x", "c", "v", "b", "n", "m"):
            try:
                pdi.keyUp(key)
            except Exception:
                pass
    except Exception:
        pass


def round_is_idle(env):
    """True only when the start-round control is the right thing to press.

    A simulator has no live screen, so the build phase between decisions counts as idle.
    Anything the screen reader cannot classify is uncertain, and the skip does nothing.
    """
    game = getattr(env, "game", None)
    if game is None:
        return True
    state = getattr(game, "state", None)
    if state is None:
        return False
    try:
        found = state()
    except Exception:
        return False
    return found == "idle"
