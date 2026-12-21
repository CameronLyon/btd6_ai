"""Distributed trainer client.

Standalone play is unchanged. When distributed mode is on, this package talks to the
server that owns the brain: it downloads that brain, plays, and uploads finished games.
It does not run the optimizer and it does not overwrite the standalone checkpoint.
"""

PROTOCOL_VERSION = "1"
CLIENT_VERSION = "2.0.0"

# The brain the server and every trainer must share. A 26-slot map cannot drive it.
# 32 slots is the layout published before a full calibration. After approval the
# same observation and tower list drive 64 slots and 1934 actions.
SLOT0 = 142
LAYOUTS = {32: 1038, 64: 1934}
# Legacy observation stays the published shape until the server advertises v2.
LEGACY_PROFILE = {
    "obs_dim": 392,
    "obs_schema": "7+5T+T_target+9_threat+16*13",
    "board_slots": 16,
    "tower_feats": 13,
    "preprocessing": "legacy-screen-normalized-v1",
}
V2_PROFILE = {
    "obs_dim": 1144,
    "obs_schema": "7+5T+T_target+9_threat+64*13+64*2_age_v2",
    "board_slots": 64,
    "tower_feats": 13,
    "preprocessing": "legacy-screen-normalized-v1+reward-only-raw-v2",
}
CONTRACT = {
    "obs_dim": 392,
    "hidden": [128, 128],
    "n_actions": 1038,
    "towers": 28,          # tower list plus the hero entry
    "slots": 32,
    "board_slots": 16,
    "tower_feats": 13,
    "n_threats": 9,
    "rejected_slot_counts": [26],
    "layouts": LAYOUTS,
    "slot0": SLOT0,
    "obs_schema": LEGACY_PROFILE["obs_schema"],
    "preprocessing": LEGACY_PROFILE["preprocessing"],
}


def profile_from_packet(packet):
    """Observation profile advertised by a map packet. Missing fields mean the legacy 392 shape.

    Returns (profile, error). An unknown advertised shape is an error, not a guessed layout.
    """
    packet = packet if isinstance(packet, dict) else {}
    spec = packet.get("spec") if isinstance(packet.get("spec"), dict) else {}
    body = packet.get("fingerprint_body") if isinstance(packet.get("fingerprint_body"), dict) else {}

    def field(name):
        for src in (packet, spec, body):
            if isinstance(src, dict) and src.get(name) not in (None, ""):
                return src.get(name)
        return None

    dim = field("obs_dim")
    if dim in (None, ""):
        return dict(LEGACY_PROFILE), ""
    try:
        dim = int(dim)
    except (TypeError, ValueError):
        return dict(LEGACY_PROFILE), "observation size is not a number"
    if dim == LEGACY_PROFILE["obs_dim"]:
        schema = field("obs_schema")
        if schema not in (None, "", LEGACY_PROFILE["obs_schema"]):
            return dict(LEGACY_PROFILE), "legacy observation schema does not match"
        return dict(LEGACY_PROFILE), ""
    if dim == V2_PROFILE["obs_dim"]:
        got = {
            "obs_dim": dim,
            "obs_schema": field("obs_schema") or V2_PROFILE["obs_schema"],
            "board_slots": int(field("board_slots") or V2_PROFILE["board_slots"]),
            "tower_feats": int(field("tower_feats") or V2_PROFILE["tower_feats"]),
            "preprocessing": field("preprocessing") or V2_PROFILE["preprocessing"],
        }
        for key, want in V2_PROFILE.items():
            if got.get(key) != want:
                return dict(LEGACY_PROFILE), "v2 observation profile does not match the server schema"
        return dict(V2_PROFILE), ""
    return dict(LEGACY_PROFILE), "unsupported observation size %s" % dim


def actions_for(n_slots):
    """Outputs for a published layout. Unknown slot counts have no shared brain."""
    return LAYOUTS.get(int(n_slots or 0))
