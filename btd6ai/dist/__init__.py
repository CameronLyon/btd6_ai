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
}


def actions_for(n_slots):
    """Outputs for a published layout. Unknown slot counts have no shared brain."""
    return LAYOUTS.get(int(n_slots or 0))
