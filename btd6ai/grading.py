"""End-of-game grades, booked onto the clicks that bought and upgraded each tower.

A click is worth what that tower did, not the best guess the network made afterward.
Popping towers (and farms, and Benjamin, whose counter is cash) are scored on pops
per $1,000 spent per round they stood. The same 3,000 pops in five rounds is worth
far more than the same 3,000 spread over ninety, and a tower that cost a lot for
those pops scores less than a cheap one. The points are split across the buy and
its upgrades, and they stay in the tens.

A tower that popped nothing scores 0. It is not also fined.

Monkey Village. The placement score is how many neighbors are inside the buff
circle at the end of the game and actually popped. A village dropped on an empty
spot that later fills in is credited for that crowd. Its upgrades are credited
for neighbors popping faster than that tower type usually does, and for Radar
when the game gets past the camo round.

Glue Gunner. An off-track glue, and every dollar spent upgrading it, scores 0.
The spot is off the track when attacking towers placed there have barely popped.
Among glues on a real track spot, the same slot and the same main upgrade path
are compared with earlier games. Once a handful of those games are on record,
the glue is paid for how much longer they lasted than games in general, and a
corrosive glue (top path 2 or higher, so it pops leads) is paid a little more
when those games get past the round-28 leads more often. The game being graded
is not part of its own average.
"""
import math

# Bloon types a missed defense is fined for. A MOAB death is already the loss itself.
_SPECIAL = ("Lead", "Purple", "Camo")
_LEAD_ROUND = 28
_CAMO_ROUND = 33


def apply_job_grades(env, agent, cfg, ended=True, type_eff=None):
    """Report raw tower facts. Pop counts do not change the return.

    The score ledger already paid rounds, lives, and the win or loss.
    """
    del agent, cfg, ended, type_eff
    model = getattr(env, "model", None)
    if model is None:
        return 0.0, ""
    bits = []
    for tw in model.towers:
        fact = model.tower_facts(tw, getattr(env, "rounds_done", model.round_now))
        pops = "unknown" if fact["pops"] is None else str(fact["pops"])
        bits.append("%s@%d pops %s spent $%d owned %d" % (
            fact["tower"], fact["slot"], pops, fact["total_spent"], fact["rounds_owned"]))
    return 0.0, ("tower facts: " + "; ".join(bits)) if bits else ""

    from .rewardlog import pretty, stored_return, touch
    model = env.model
    rw = cfg.get("reward") or {}
    per = float(rw.get("grade_per_eff", 0.15))
    cap = float(rw.get("grade_cap", 20.0))
    baseline = type_eff if type_eff is not None else getattr(model.k, "type_eff", {})
    bits = []
    total = 0.0
    # Read every click's stored return before any grade is added, so the stats line can show old + reward = new.
    baselines = {id(tw): stored_return(agent, _steps(tw)) for tw in model.towers}
    rows = {}

    popped = []
    quiet = []
    for tw in model.towers:
        spec = model.towers_cfg[tw.t]
        if spec.get("no_pops") and not model.is_income(tw):
            continue
        if any(tw.merged) or tw.pops is None or tw.spent <= 0:
            continue
        owned = int(tw.pops_round) - int(tw.placed_round)
        if owned < 1:
            continue
        name, path = pretty(model.name(tw.t)), _path(tw)
        if tw.pops <= 0:
            if owned >= 2:
                quiet.append("%s@%d" % (model.name(tw.t), tw.slot))
                why = "generated no cash" if model.is_income(tw) else "popped nothing"
                touch(rows, baselines, tw, name, path, 0.0,
                      "slot %d, %s, so this scores 0" % (tw.slot, why))
            continue
        eff = float(tw.pops) / (float(tw.spent) / 1000.0) / float(owned)
        points = min(cap, per * eff)
        if points <= 0:
            continue
        steps = _steps(tw)
        total += _pay(agent, steps, points)
        popped.append((points, eff, owned, tw))
        kind = "cash" if model.is_income(tw) else "pops"
        touch(rows, baselines, tw, name, path, points,
              "slot %d, %.0f %s per $1,000 per round over %d rounds" % (tw.slot, eff, kind, owned))
    if popped:
        popped.sort(key=lambda row: -row[0])
        shown = ", ".join(
            "%s@%d %+.1f (%.0f/$k/rd, %d rounds)" % (model.name(tw.t), tw.slot, pts, eff, owned)
            for pts, eff, owned, tw in popped)
        bits.append("grade: %s" % shown)
    if quiet:
        bits.append("%d tower%s with 0 pops scored 0: %s" % (
            len(quiet), "" if len(quiet) == 1 else "s", ", ".join(quiet)))

    reached = _reached(env)
    past_lead = reached > _LEAD_ROUND
    past_camo = reached > _CAMO_ROUND

    vtotal, vnote = _villages(env, agent, rw, baseline, past_camo, rows, baselines)
    total += vtotal
    if vnote:
        bits.append(vnote)

    gtotal, gnote = _glues(env, agent, rw, reached, past_lead, ended, rows, baselines)
    total += gtotal
    if gnote:
        bits.append(gnote)

    if ended:
        lost = [name for name in (getattr(env, "lost_to", None) or []) if name in _SPECIAL]
        fine = float(rw.get("special_penalty", 3.0))
        for threat in lost:
            guilty = [tw for tw in model.towers if _guilty(model, tw, threat)]
            if not guilty or fine <= 0:
                continue
            share = fine / len(guilty)
            for tw in guilty:
                agent.punish(tw.step, share)
                touch(rows, baselines, tw, pretty(model.name(tw.t)), _path(tw), -share,
                      "could not pop the %s that ended the game" % threat)
            total -= fine
            bits.append("lost to %s: -%.1f shared by %d tower%s that could not pop it" % (
                threat, fine, len(guilty), "" if len(guilty) == 1 else "s"))
    env.reward_rows = list(rows.values())
    return total, " | ".join(bits)


def _path(tw):
    return "%d-%d-%d" % tuple(int(x) for x in tw.tiers)


def _steps(tw):
    steps = [int(tw.step)]
    for s in getattr(tw, "upg_steps", ()) or ():
        if int(s) not in steps:
            steps.append(int(s))
    return steps


def _pay(agent, steps, points):
    if not steps or points == 0:
        return 0.0
    each = float(points) / len(steps)
    for s in steps:
        agent.punish(s, -each)
    return float(points)


def _reached(env):
    died = getattr(env, "death_round", None)
    if died:
        return int(died)
    model = env.model
    done = getattr(env, "rounds_done", None)
    if done:
        return int(getattr(model, "first_round", 1)) + int(done) - 1
    return int(getattr(model, "round_now", 0) or 0)


def _px(model, at_1920):
    w = float((model.cfg.get("screen") or {}).get("w") or 1920)
    return float(at_1920) * w / 1920.0


def _dist(model, a, b):
    (x, y), (u, v) = model.slots[int(a)], model.slots[int(b)]
    return math.hypot(x - u, y - v)


def _village_radius(model, tw):
    """Buff circle in screen pixels. Wider than the 'too close to place' gap, and
    wider again once Bigger Radius (top path, tier 1) is bought. Scaled from a
    1920-wide screen, so it is an estimate of the circle, not a measured one."""
    base = 250.0 if tw.tiers[0] >= 1 else 190.0
    return _px(model, base)


def _in_village(model, village, tw):
    if tw is village:
        return False
    return _dist(model, village.slot, tw.slot) <= _village_radius(model, village)


def _villages(env, agent, rw, baseline, past_camo, rows, baselines):
    from .rewardlog import pretty, touch
    model = env.model
    per = float(rw.get("village_per_neighbor", 1.5))
    place_cap = float(rw.get("village_place_cap", 8.0))
    lift_scale = float(rw.get("village_lift_scale", 0.12))
    lift_cap = float(rw.get("village_lift_cap", 12.0))
    notes = []
    total = 0.0
    for tw in model.towers:
        if model.name(tw.t) != "monkey_village":
            continue
        neighbors = [o for o in model.towers if _in_village(model, tw, o)]
        popping = [o for o in neighbors if o.pops is not None and o.pops > 0 and not model.towers_cfg[o.t].get("no_pops")]
        place = min(place_cap, per * len(popping))
        total += _pay(agent, [int(tw.step)], place)
        lift = 0.0
        if max(tw.tiers) > 0:
            for o in neighbors:
                if o.pops is None or o.pops <= 0 or o.spent <= 0:
                    continue
                if model.towers_cfg[o.t].get("no_pops") and not model.is_income(o):
                    continue
                owned = int(o.pops_round) - int(o.placed_round)
                if owned < 1:
                    continue
                eff = float(o.pops) / (float(o.spent) / 1000.0) / float(owned)
                usual = (baseline or {}).get(model.name(o.t))
                if not usual or len(usual) < 2 or int(usual[1]) < 2:
                    continue
                lift += max(0.0, eff - float(usual[0]))
            bonus = 2.0 if (tw.tiers[1] >= 2 and past_camo and neighbors) else 0.0
            lift_pts = min(lift_cap, lift_scale * lift + bonus)
            upg = list(getattr(tw, "upg_steps", ()) or ()) or [int(tw.step)]
            total += _pay(agent, upg, lift_pts)
        else:
            lift_pts = 0.0
        if place or lift_pts:
            notes.append("village@%d %+.1f for %d popping neighbor%s%s" % (
                tw.slot, place + lift_pts, len(popping), "" if len(popping) == 1 else "s",
                "" if not lift_pts else ", upgrades %+.1f" % lift_pts))
            why = "slot %d, %d popping neighbor%s inside the circle at the end" % (
                tw.slot, len(popping), "" if len(popping) == 1 else "s")
            if lift_pts:
                why += "; upgrades paid for neighbors popping faster than usual"
        else:
            why = "slot %d, no popping neighbors inside the circle, so this scores 0" % tw.slot
        touch(rows, baselines, tw, pretty(model.name(tw.t)), _path(tw), place + lift_pts, why)
    return total, "; ".join(notes)


def _stat(raw):
    if not isinstance(raw, dict):
        return {"n": 0, "rounds": 0.0, "past": 0}
    return {"n": int(raw.get("n", 0) or 0), "rounds": float(raw.get("rounds", 0) or 0),
            "past": int(raw.get("past", 0) or 0)}


def _slot_on_track(model, slot):
    """True when some attacking tower has actually popped on this slot.
    None when no attacking tower has been measured there yet."""
    best = None
    for key, rec in model.k.slot_eff.items():
        name, sep, raw = str(key).rpartition("|")
        if not sep:
            continue
        try:
            s = int(raw)
        except ValueError:
            continue
        if s != int(slot):
            continue
        spec = next((t for t in model.towers_cfg if t.get("name") == name), None)
        if spec is not None and spec.get("no_pops") and not spec.get("income"):
            continue
        if not rec or len(rec) < 2 or int(rec[1]) < 1:
            continue
        val = float(rec[0])
        best = val if best is None else max(best, val)
    if best is None:
        return None
    return best >= 8.0


def _glues(env, agent, rw, reached, past_lead, ended, rows, baselines):
    from .rewardlog import pretty, touch
    model = env.model
    need = int(rw.get("glue_min_games", 3))
    cap = float(rw.get("glue_cap", 12.0))
    lead_bonus = float(rw.get("glue_lead_bonus", 4.0))
    knowledge = model.k
    base = _stat(getattr(knowledge, "glue_base", {}))
    recs = knowledge.glue_rec if isinstance(getattr(knowledge, "glue_rec", None), dict) else {}
    knowledge.glue_rec = recs
    notes = []
    total = 0.0
    seen = []
    for tw in model.towers:
        if model.name(tw.t) != "glue_gunner":
            continue
        on = _slot_on_track(model, tw.slot)
        path = model.main_path(tw.tiers)
        label, tiers = pretty(model.name(tw.t)), _path(tw)
        if on is not True:
            why = "off the track" if on is False else "spot not measured yet"
            notes.append("glue@%d 0 (%s)" % (tw.slot, why))
            touch(rows, baselines, tw, label, tiers, 0.0,
                  "slot %d, %s, so this scores 0" % (tw.slot, why))
            continue
        key = "%d|%s" % (int(tw.slot), path)
        prior = _stat(recs.get(key))
        points = 0.0
        lead = False
        if prior["n"] >= need and prior["n"] > 0 and base["n"] > 0:
            avg = prior["rounds"] / prior["n"]
            usual = base["rounds"] / base["n"]
            points = max(0.0, min(cap, avg - usual))
            if tw.tiers[0] >= 2 and base["n"] > 0:
                gap = prior["past"] / prior["n"] - base["past"] / base["n"]
                if gap > 0:
                    lead = True
                    points = min(cap, points + lead_bonus * gap)
        total += _pay(agent, _steps(tw), points)
        seen.append((key, path, tw.tiers[0] >= 2))
        if prior["n"] >= need and points:
            notes.append("glue@%d path %s %+.1f from %d earlier games" % (tw.slot, path, points, prior["n"]))
            why = "slot %d, earlier games with this glue lasted longer than other games" % tw.slot
            if lead:
                why += ", and more of them got past the lead round"
        elif prior["n"] < need:
            notes.append("glue@%d on the track, %d/%d games so far" % (tw.slot, prior["n"], need))
            why = "slot %d, on the track, %d of %d games recorded so far" % (tw.slot, prior["n"], need)
        else:
            why = "slot %d, these games did not last longer than other games, so this scores 0" % tw.slot
        touch(rows, baselines, tw, label, tiers, points, why)
    if ended:
        base["n"] += 1
        base["rounds"] += float(reached)
        base["past"] += 1 if past_lead else 0
        knowledge.glue_base = base
        for key, _main, _corrosive in seen:
            st = _stat(recs.get(key))
            st["n"] += 1
            st["rounds"] += float(reached)
            st["past"] += 1 if past_lead else 0
            recs[key] = st
    if not notes:
        return total, ""
    return total, "; ".join(notes)


def _covers(model, tw, threat):
    for v in model.towers:
        if model.name(v.t) != "monkey_village" or not _in_village(model, v, tw):
            continue
        if v.tiers[1] >= 3:
            return True
        if threat == "Camo" and v.tiers[1] >= 2:
            return True
    if threat == "Camo":
        for o in model.towers:
            if model.name(o.t) == "mortar" and o.tiers[1] >= 3:
                return True
    return False


def _own(name, tiers, threat):
    """Whether this tower's own attacks deal with the bloon. The common cases,
    not every crosspath. A village or a Signal Flare is handled by the caller."""
    t = tiers
    if threat == "Lead":
        if name in ("bomb_shooter", "mortar", "alchemist"):
            return True
        if name == "wizard_monkey" and (t[1] >= 1 or t[0] >= 4):
            return True
        if name == "glue_gunner" and t[0] >= 2:
            return True
        if name == "tack_shooter" and t[0] >= 3:
            return True
        if name == "sniper_monkey" and t[0] >= 1:
            return True
        if name == "dart_monkey" and (t[0] >= 4 or t[2] >= 4):
            return True
        if name == "spike_factory" and t[0] >= 2:
            return True
        if name == "super_monkey" and t[0] >= 2:
            return True
        if name == "monkey_buccaneer" and t[2] >= 1:
            return True
        if name == "monkey_sub" and (t[1] >= 2 or t[2] >= 2):
            return True
        if name == "monkey_ace" and t[1] >= 1:
            return True
        if name == "boomerang" and t[1] >= 3:
            return True
        if name == "druid" and t[1] >= 2:
            return True
        return False
    if threat == "Camo":
        if name == "ninja_monkey":
            return True
        if name == "sniper_monkey" and t[2] >= 1:
            return True
        if name == "wizard_monkey" and t[2] >= 2:
            return True
        if name == "super_monkey" and t[2] >= 2:
            return True
        if name == "monkey_ace" and t[2] >= 1:
            return True
        if name == "mortar" and t[1] >= 3:
            return True
        return False
    # Purple: sharp and explosion. Magic, fire and plasma do not.
    if name in ("dart_monkey", "boomerang", "bomb_shooter", "tack_shooter", "sniper_monkey",
                "glue_gunner", "ninja_monkey", "monkey_sub", "monkey_buccaneer", "monkey_ace",
                "heli_pilot", "spike_factory", "mortar", "desperado", "engineer",
                "beast_handler", "alchemist"):
        return True
    if name == "druid" and t[0] >= 1:
        return True
    return False


def _guilty(model, tw, threat):
    spec = model.towers_cfg[tw.t]
    if spec.get("income") or spec.get("no_pops"):
        return False
    if threat == "Camo" and spec.get("hero"):
        return False
    if _covers(model, tw, threat):
        return False
    return not _own(model.name(tw.t), tw.tiers, threat)
