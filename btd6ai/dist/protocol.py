"""Wire helpers for protocol v1. Endpoint names and bodies are a draft until both sides accept the fixtures."""
import hashlib
import json
from datetime import datetime, timezone

from btd6ai.dist import CLIENT_VERSION, CONTRACT, LEGACY_PROFILE, PROTOCOL_VERSION, V2_PROFILE, actions_for

API = "/api/v1"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical(obj):
    """UTF-8 JSON with sorted keys and no extra space. This is the only byte string we hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj):
    return sha256_bytes(canonical(obj).encode("utf-8"))


def parse_time(text):
    """UTC timestamp as written by utc_now, or None."""
    if not text or not isinstance(text, str):
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def scoring_block():
    """The fixed point values. Exploration and the machine's screen are not part of this."""
    from btd6ai import scoring
    return {
        "round": float(scoring.ROUND),
        "perfect_round": float(scoring.PERFECT_ROUND),
        "win": float(scoring.WIN),
        "loss": float(scoring.LOSS),
        "per_life_lost": float(scoring.PER_LIFE_LOST),
        "per_life_gained": float(scoring.PER_LIFE_GAINED),
        "source": "btd6ai.scoring",
    }


def fingerprint_body(map_id, revision, mode, hero, tower_names, slot_positions, gamma, n_step, profile=None):
    """What must match before a game can train the shared brain.

    Left out on purpose: trainer name, resolution, local click offsets, exploration.
    The legacy body stays byte-identical until the server advertises the v2 profile.
    """
    profile = dict(profile or LEGACY_PROFILE)
    return {
        "protocol": PROTOCOL_VERSION,
        "map_id": str(map_id),
        "map_revision": int(revision),
        "mode": str(mode),
        "hero": str(hero or ""),
        "towers": list(tower_names),
        "slots": [[round(float(u), 6), round(float(v), 6)] for u, v in slot_positions],
        "obs_dim": int(profile.get("obs_dim") or LEGACY_PROFILE["obs_dim"]),
        "obs_schema": str(profile.get("obs_schema") or LEGACY_PROFILE["obs_schema"]),
        "n_actions": int(actions_for(len(slot_positions)) or CONTRACT["n_actions"]),
        "hidden": list(CONTRACT["hidden"]),
        "board_slots": int(profile.get("board_slots") or LEGACY_PROFILE["board_slots"]),
        "tower_feats": int(profile.get("tower_feats") or LEGACY_PROFILE["tower_feats"]),
        "preprocessing": str(profile.get("preprocessing") or LEGACY_PROFILE["preprocessing"]),
        "gamma": float(gamma),
        "n_step": int(n_step),
        "scoring": scoring_block(),
        "monkey_knowledge": False,
    }


def fingerprint(map_id, revision, mode, hero, tower_names, slot_positions, gamma, n_step, profile=None):
    return sha256_json(fingerprint_body(
        map_id, revision, mode, hero, tower_names, slot_positions, gamma, n_step, profile))


def compatibility_errors(model):
    """Reasons this brain cannot play a connected game. Empty means the shape matches the contract."""
    errors = []
    slots = int(getattr(model, "n_slots", 0) or 0)
    expect_actions = actions_for(slots)
    if slots in CONTRACT["rejected_slot_counts"]:
        errors.append("%d-slot reference cannot drive a published brain" % slots)
    if expect_actions is None:
        errors.append("expected 32 or 64 slots, found %d" % slots)
    towers = int(getattr(model, "T", 0) or 0)
    if towers != CONTRACT["towers"]:
        errors.append("expected %d tower entries including the hero, found %d" % (CONTRACT["towers"], towers))
    obs = int(getattr(model, "obs_dim", 0) or 0)
    board = int(getattr(model, "board_slots", 0) or 0)
    feats = int(getattr(model, "tower_feats", 0) or 0)
    legacy = obs == LEGACY_PROFILE["obs_dim"] and board == LEGACY_PROFILE["board_slots"]
    raw = obs == V2_PROFILE["obs_dim"] and board == V2_PROFILE["board_slots"]
    if not (legacy or raw):
        errors.append("expected %d or %d inputs, found %d" % (
            LEGACY_PROFILE["obs_dim"], V2_PROFILE["obs_dim"], obs))
    actions = int(getattr(model, "n_actions", 0) or 0)
    if expect_actions is not None and actions != expect_actions:
        errors.append("expected %d outputs, found %d" % (expect_actions, actions))
    if feats != CONTRACT["tower_feats"]:
        errors.append("expected %d tower features, found %d" % (CONTRACT["tower_feats"], feats))
    if legacy and board != LEGACY_PROFILE["board_slots"]:
        errors.append("expected %d board records, found %d" % (LEGACY_PROFILE["board_slots"], board))
    if raw and board != V2_PROFILE["board_slots"]:
        errors.append("expected %d board records, found %d" % (V2_PROFILE["board_slots"], board))
    hidden = list(CONTRACT["hidden"])
    return errors, hidden


def client_banner():
    return {"client_version": CLIENT_VERSION, "protocol_version": PROTOCOL_VERSION}
