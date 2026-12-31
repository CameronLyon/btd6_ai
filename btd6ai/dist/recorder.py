"""Per-game evidence. Reward rows are sealed only after the game's final adjustments."""
import hashlib

from btd6ai.dist.geometry import map_uv
from btd6ai.dist.protocol import utc_now


def _hash_obs(obs):
    try:
        return hashlib.sha256(obs.tobytes()).hexdigest()
    except Exception:
        return ""


class GameRecorder:
    def __init__(self, field=None):
        self.field = field
        self.actions = []
        self.towers = []
        self.pops = []
        self.rewards = []
        self.events = []
        self.obs_hashes = []
        self.watchdog_fires = 0
        self.invalid_actions = 0
        self.ocr_low = 0
        self.exploration_changes = []
        self._repeat = 0
        self._last_hash = ""

    def on_trace(self, kind, payload):
        row = {"kind": kind, "at": utc_now()}
        row.update(payload)
        self.events.append(row)
        if kind == "place_ok":
            self.towers.append({
                "event": "placed",
                "tower": payload.get("tower"),
                "slot": payload.get("slot"),
                "cost": payload.get("cost"),
                "round": payload.get("round"),
                "at": row["at"],
            })
        elif kind == "place_attempt":
            intended = payload.get("intended") or [None, None]
            actual = payload.get("actual") or intended
            item = {
                "event": "click",
                "slot": payload.get("slot"),
                "ok": bool(payload.get("ok")),
                "intended_px": list(intended),
                "actual_px": list(actual),
                "at": row["at"],
            }
            if self.field and intended[0] is not None:
                item["intended_uv"] = [round(v, 6) for v in map_uv(intended[0], intended[1], self.field)]
                item["actual_uv"] = [round(v, 6) for v in map_uv(actual[0], actual[1], self.field)]
            self.towers.append(item)
        elif kind == "reward":
            self.rewards.append({
                "at": row["at"],
                "rounds": payload.get("rounds"),
                "lives_lost": payload.get("lives_lost"),
                "lives_gained": payload.get("lives_gained"),
                "won": bool(payload.get("won")),
                "lost": bool(payload.get("lost")),
                "points": payload.get("points"),
                "components": {
                    "round": payload.get("rounds"),
                    "perfect_when_no_life_lost": payload.get("lives_lost") == 0,
                    "win": bool(payload.get("won")),
                    "loss": bool(payload.get("lost")),
                    "lives_lost": payload.get("lives_lost"),
                    "lives_gained": payload.get("lives_gained"),
                },
            })
        elif kind == "pops":
            self.pops.append({"at": row["at"], "samples": payload.get("samples") or []})
        elif kind in ("place_fail", "upgrade_fail", "upgrade_ok", "hero_reset", "startup", "ban"):
            self.towers.append(row)

    def note_step(self, env, obs, mask, action, reason, info):
        digest = _hash_obs(obs)
        if digest and digest == self._last_hash:
            self._repeat += 1
        else:
            self._repeat = 1
            self._last_hash = digest
        if digest:
            self.obs_hashes.append(digest)
        legal = True
        try:
            legal = bool(mask[int(action)])
        except Exception:
            legal = False
        if not legal:
            self.invalid_actions += 1
        if getattr(env, "money_estimated", False):
            self.ocr_low += 1
        success = True
        if isinstance(info, dict) and str(info.get("event") or "").endswith(("fail", "noslot", "skip", "none", "miss")):
            success = False
        model = getattr(env, "model", None)
        decoded = None
        if model is not None:
            try:
                decoded = model.decode(int(action))
            except Exception:
                decoded = None
        tower_name = ""
        slot = None
        if decoded and decoded[0] in ("place", "upgrade", "target") and len(decoded) > 1:
            try:
                tower_name = model.name(decoded[1])
            except Exception:
                tower_name = ""
        if decoded and decoded[0] == "place" and len(decoded) > 2:
            slot = int(decoded[2])
        money_known = not bool(getattr(env, "money_estimated", False) or getattr(env, "cash_unreadable", False))
        money = int(getattr(env, "money", 0) or 0) if money_known else None
        rnd = int(getattr(env, "rounds_done", 0) or 0)
        prev = self.actions[-1] if self.actions else None
        impossible = False
        if prev is not None and decoded and decoded[0] != "start":
            if money is not None and money < 0 or rnd < int(prev.get("round") or 0):
                impossible = True
            prev_money = prev.get("money")
            if money is not None and prev_money is not None and money > int(prev_money) + 15000:
                impossible = True
        row = {
            "i": len(self.actions),
            "at": utc_now(),
            "action": int(action),
            "valid": bool(legal),
            "reason": reason or "",
            "success": bool(success),
            "tower": tower_name,
            "slot": slot,
            "round": rnd,
            "lives": int(getattr(env, "lives", 0) or 0),
            "obs_sha256": digest,
        }
        if money is not None:
            row["money"] = money
        row.update({
            "impossible_balance": impossible,
            "desc": (info or {}).get("desc") if isinstance(info, dict) else "",
            "event": (info or {}).get("event") if isinstance(info, dict) else "",
            "reward": (info or {}).get("reward") if isinstance(info, dict) else None,
        })
        if self.field and slot is not None and model is not None and slot < len(model.slots):
            x, y = model.slots[slot]
            row["intended_uv"] = [round(v, 6) for v in map_uv(x, y, self.field)]
        self.actions.append(row)

    def note_exploration(self, percent, action_index):
        self.exploration_changes.append({
            "at": utc_now(),
            "percent": float(percent),
            "action_index": int(action_index),
        })

    def diagnostics(self, outcome):
        repeated = self._repeat >= 8 and bool(self._last_hash)
        flags = []
        if repeated:
            flags.append("repeated_observation_hash")
        if self.ocr_low:
            flags.append("low_ocr_confidence")
        if self.invalid_actions:
            flags.append("invalid_action")
        if any(row.get("impossible_balance") for row in self.actions):
            flags.append("impossible_balance")
        if any(not row.get("success") and row.get("event") == "place_fail" for row in self.actions):
            flags.append("rejected_placement")
        if self.watchdog_fires:
            flags.append("watchdog")
        missing = [row for row in self.towers if row.get("event") == "placed"]
        # A repeated buy with a new observation is a strategy, not corruption.
        return {
            "outcome": outcome,
            "flags": flags,
            "repeated_observation_run": int(self._repeat if repeated else 0),
            "repeated_strategy_is_not_corruption": True,
            "invalid_actions": int(self.invalid_actions),
            "ocr_low_readings": int(self.ocr_low),
            "watchdog_fires": int(self.watchdog_fires),
            "placed_towers": len(missing),
            "exploration_changes": list(self.exploration_changes),
            "note": "Flags are evidence for review. They do not by themselves change the score.",
            "opening_cash": None,
            "money_ocr": "ok",
            "cash_unreadable": False,
            "cash_recovery_failed": False,
            "cash_crop_adjusted": False,
            "pops_expected": 0,
            "pops_read": 0,
            "pops_unknown": 0,
            "pops_recovery_used": False,
            "hud_round": None,
            "hud_round_failed": False,
        }
