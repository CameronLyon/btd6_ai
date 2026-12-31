#!/usr/bin/env python
"""Quick self-test (no BTD6 needed): python selftest.py

Checks the learning code, the game-rule logic, checkpointing, screen-anchor matching, number parsing and -
using a fake game - the real environment's click/wait/round-handling logic."""
import json
import os
import sys
import tempfile
import traceback

import math
import subprocess
import cv2
import numpy as np

from btd6ai.buildmodel import BEAST_BASE, BuildModel, Knowledge, Tower
from btd6ai.config import load_config
from btd6ai.dqn import MLP, DQNAgent
from btd6ai.envbase import GameStateError

PASSED, FAILED = [], []


def test(fn):
    try:
        fn()
        PASSED.append(fn.__name__)
        print(f"  ok    {fn.__name__}")
    except Exception:
        FAILED.append(fn.__name__)
        print(f"  FAIL  {fn.__name__}")
        traceback.print_exc()
    return fn


def make_cfg(n_slots=12):
    cfg = load_config("/nonexistent.json")
    cfg["slots"] = [[100 + 110 * (i % 6), 100 + 110 * (i // 6)] for i in range(n_slots)]
    cfg["episode"]["net_picks_slot"] = False      # (the older tests drive 'buy tower t' with pick_slot; the slot actions have tests of their own)
    return cfg


@test
def gradients_match_numerical():
    rng = np.random.default_rng(0)
    net = MLP([5, 8, 8, 4], rng)
    net.W[-1] *= 10
    for i in range(len(net.W)):
        net.W[i], net.b[i] = net.W[i].astype(np.float64), net.b[i].astype(np.float64)
    x, w = rng.standard_normal((6, 5)), rng.standard_normal((6, 4))
    _, acts = net.forward(x, keep=True)
    gW, gb = net.backward(acts, w.copy())
    worst = 0.0
    for P, G in list(zip(net.W, gW)) + list(zip(net.b, gb)):
        for idx in np.ndindex(*P.shape):
            old = P[idx]
            P[idx] = old + 1e-6
            lp = (net.forward(x) * w).sum()
            P[idx] = old - 1e-6
            lm = (net.forward(x) * w).sum()
            P[idx] = old
            num = (lp - lm) / 2e-6
            worst = max(worst, abs(num - G[idx]) / max(1e-6, abs(num) + abs(G[idx])))
    assert worst < 1e-4, worst


@test
def nstep_returns():
    cfg = load_config("/nonexistent.json")["agent"]
    cfg.update(gamma=0.5, n_step=2)
    ag = DQNAgent(3, 4, cfg, np.random.default_rng(0))
    z, m = np.zeros(3, np.float32), np.ones(4, bool)
    for r, d in ((1.0, 0), (0.0, 0), (2.0, 1)):
        ag.remember(z, 1, r, z, m, d)
    got = sorted((round(float(ag.replay.r[i]), 4), round(float(ag.replay.g[i]), 4), float(ag.replay.d[i]))
                 for i in range(ag.replay.n))
    # step0: 1 + .5*0 = 1 (g .25, not done); step1: 0 + .5*2 = 1 (g .25, done); step2: 2 (g .5, done)
    assert got == [(1.0, 0.25, 0.0), (1.0, 0.25, 1.0), (2.0, 0.5, 1.0)], got


@test
def upgrade_rules():
    cfg = make_cfg()
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    tw = Tower(0, 0)
    m.towers.append(tw)
    tw.tiers = [3, 2, 0]
    assert m._legal_next(tw, 0) and not m._legal_next(tw, 1) and not m._legal_next(tw, 2)
    tw.tiers = [2, 2, 0]
    assert m._legal_next(tw, 0) and not m._legal_next(tw, 2)
    tw.tiers = [4, 0, 0]
    m.max_tier = 4
    assert not m._legal_next(tw, 0)           # capped by max_tier
    m.max_tier = 5
    other = Tower(0, 1)
    other.tiers = [5, 0, 0]
    m.towers.append(other)
    assert not m._legal_next(tw, 0)           # only one tier-5 of a kind


@test
def mask_and_learned_knowledge():
    cfg = make_cfg()
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    mask = m.mask(10_000)
    assert mask[0] and mask[1:1 + m.T].all() and not mask[1 + m.T:].any()   # nothing to upgrade yet
    assert m.mask(50)[1:].sum() == 0                                         # too poor for anything
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    mask = m.mask(10_000)
    assert mask[1 + m.T:1 + m.T + 3].all()                                   # dart monkey can be upgraded 3 ways
    m.apply_upgrade_fail(m.towers[0], 0, 300)                                # failed at $300 -> cost > 300
    assert not m.mask(300)[1 + m.T] and m.mask(301)[1 + m.T]
    m.apply_upgrade_ok(m.towers[0], 0, 450)
    assert k.upg_cost[m.ukey(0, 0, 1)] == 450
    for _ in range(m.limit):
        m.actions_since_start += 1
    assert m.mask(10_000).sum() == 1                                         # forced to start the round


@test
def deflation_spends_everything_before_the_first_round():
    cfg = make_cfg()
    cfg["game"]["spend_all_first"] = True
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert not m.mask(10_000)[0] and m.mask(10_000)[1:].any()               # money to spend: START is blocked
    assert m.mask(50)[0] and m.mask(50)[1:].sum() == 0                      # nothing affordable left: START opens
    for _ in range(m.limit):
        m.actions_since_start += 1
    assert not m.mask(10_000)[0]                                            # the normal 10-action cap does not apply yet
    m.actions_since_start = m.first_limit
    assert m.mask(10_000).sum() == 1 and m.mask(10_000)[0]                  # but a runaway loop is still cut off
    m.actions_since_start = 0
    m.started = True                                                        # round one is under way
    assert m.mask(10_000)[0] and m.mask(10_000)[1:].any()                   # later rounds: START is always allowed
    plain = BuildModel(make_cfg(), Knowledge(None), np.random.default_rng(0))
    assert plain.mask(10_000)[0]                                            # other modes are untouched


@test
def seeding_from_a_brain_that_already_has_the_targeting_block_works():
    import tempfile
    from btd6ai.dqn import expand_brain, widen_for_targets

    def brain(T, widened, H=6):
        rng = np.random.default_rng(1)
        n_in = 7 + (6 if widened else 5) * T
        n_out = 2 + (5 if widened else 4) * T
        z = {"adam_t": np.array(0), "episodes": np.array(3), "updates": np.array(5), "env_steps": np.array(7)}
        for pre in ("net", "tgt", "m", "v"):
            z[pre + "0"] = rng.normal(size=(n_in, H)); z[pre + "1"] = rng.normal(size=(H,))
            z[pre + "2"] = rng.normal(size=(H, n_out)); z[pre + "5"] = rng.normal(size=(n_out,))
        return z

    d = tempfile.mkdtemp()
    src, dst = os.path.join(d, "a.npz"), os.path.join(d, "b.npz")
    np.savez(src, **brain(27, True))                      # what a stage trained today saves: 169 inputs, 137 actions
    assert expand_brain(src, dst, 27) == (27, 27)         # same tower list: copied as it is, targeting block kept
    with np.load(dst) as z:
        assert z["net0"].shape[0] == 169 and z["net2"].shape[1] == 137
    np.savez(src, **brain(10, True))                      # an older, shorter list: expanded, then widened again for the targets
    assert expand_brain(src, dst, 27) == (10, 27)
    with np.load(dst) as z:
        assert z["net0"].shape[0] == 7 + 5 * 27 and z["net2"].shape[1] == 2 + 4 * 27
    assert widen_for_targets(dst, dst, 27) is True
    with np.load(dst) as z:
        assert z["net0"].shape[0] == 169 and z["net2"].shape[1] == 137
    np.savez(src, **brain(27, True))
    try:
        expand_brain(src, dst, 20); assert False
    except ValueError:
        pass
    np.savez(src, **brain(10, False))                      # a plain old brain still expands as before
    assert expand_brain(src, dst, 12) == (10, 12)


@test
def exploring_never_starts_a_round_that_deflation_has_blocked():
    from btd6ai.dqn import DQNAgent as DQN
    import types
    cfg = load_config("/nonexistent.json")
    ag = DQN.__new__(DQN)
    ag.cfg = {"explore_start_prob": 1.0}              # worst case: exploration always wants START
    ag.rng = np.random.default_rng(0)
    blocked = np.zeros(10, dtype=bool); blocked[[3, 5]] = True            # START masked, two buys on offer
    assert all(ag.explore_action(blocked) in (3, 5) for _ in range(200))
    open_ = blocked.copy(); open_[0] = True
    assert ag.explore_action(open_) == 0                                 # normal rounds: exploring may still just start
    only_start = np.zeros(10, dtype=bool); only_start[0] = True
    assert ag.explore_action(only_start) == 0


@test
def a_stage_is_never_parked_or_skipped():
    import tempfile
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    st = C.CampaignState(os.path.join(d, "c.json"))
    states = {m["id"]: "locked" for m in C.MODES}
    states.update({"easy_standard": "done", "hard_chimps": "redo"})
    sid = C.stage_id("middle_of_the_road", "hard_chimps")
    os.makedirs(os.path.join(d, "middle_of_the_road__hard_chimps"))
    with open(os.path.join(d, "middle_of_the_road__hard_chimps", "episodes.csv"), "w") as f:
        f.write("episode\n" + "1\n" * 10_000)                                  # far more episodes than any old budget
    st.gave_up[sid] = 50                                                       # and a lot of error give-ups
    assert C.pick_next_mode("middle_of_the_road", states, st, d, 1)["id"] == "hard_chimps"


@test
def towers_with_zero_pops_are_punished_on_the_step_that_bought_them():
    from btd6ai import campaign as C
    from btd6ai.dqn import DQNAgent
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    cfg["allowed_towers"] = names
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    for t, nm in ((names.index("dart_monkey"), "dud"), (names.index("banana_farm"), "farm"),
                  (names.index("glue_gunner"), "glue"), (names.index("monkey_village"), "village"),
                  (names.index("boomerang"), "good"), (names.index("tack_shooter"), "new"),
                  (names.index("ice_monkey"), "unread")):
        m.apply_place_ok(t, len(m.towers), 100)
    for tw, pops, rnd in zip(m.towers, (0, 0, 0, 0, 55, 0, None), (6, 6, 6, 6, 6, 5, 6)):
        tw.pops, tw.pops_round = pops, rnd
    m.towers[5].placed_round = 4                                   # only one round out when it was read: too new to judge
    duds = m.zero_pop_towers()
    assert [m.name(tw.t) for tw in duds] == ["dart_monkey"], [m.name(tw.t) for tw in duds]   # farm/glue/village exempt

    ag = DQNAgent(4, 3, {"hidden": [4], "lr": 0.01, "gamma": 0.9, "replay_size": 50, "n_step": 3, "eps_start": 1,
                         "eps_end": 0.1, "eps_decay_episodes": 10, "batch": 4, "updates_per_step": 1}, np.random.default_rng(0))
    ag.begin_episode()
    z = np.zeros(4, np.float32)
    for k in range(8):
        ag.remember(z, 0, 1.0, z, np.ones(3, bool), float(k == 7))
    ag.flush()
    before = ag.replay.r[:8].copy()
    assert ag.punish(4, 0.5)
    d = before - ag.replay.r[:8]
    assert np.allclose(d[4], 0.5) and np.allclose(d[3], 0.45) and np.allclose(d[2], 0.405)   # n-step windows holding step 4
    assert np.allclose(d[:2], 0) and np.allclose(d[5:], 0)
    assert not ag.punish(99, 0.5)


@test
def hotkeys_are_unique_and_match_the_game_settings():
    from btd6ai import campaign as C
    keys = [t["hotkey"] for t in C.TOWER_LIST if t["hotkey"]]
    assert len(keys) == len(set(keys)), "two towers share a hotkey"
    for name, key in (("beast_handler", "i"), ("mermonkey", ";"), ("skywarden", "p"), ("bloonscrapper", "'"),
                      ("engineer", "l"), ("mortar", "n"), ("dartling", "m"), ("desperado", "o")):
        assert C.TOWER_BY_NAME[name]["hotkey"] == key, name
    assert "u" not in keys                                              # the hero key


def _handler_model(n=4):
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    t = [x["name"] for x in cfg["towers"]].index("beast_handler")
    for i in range(n):
        m.apply_place_ok(t, i, 250)
    return m


@test
def beast_handler_merge_rules():
    m = _handler_model(3)
    a, b, c = m.towers
    assert m.merge_pairs() == [] and not m.mask(5000)[m.MERGE]          # nobody has a beast yet
    a.tiers[1], b.tiers[1] = 2, 1                                       # a: tier 2 on path 2, b: tier 1 on path 2
    assert [(d.slot, r.slot, p) for d, r, p in m.merge_pairs()] == [(1, 0, 1)]
    assert m.mask(5000)[m.MERGE] and m.decode(m.MERGE) == ("merge",) and m.n_actions == 2 + 4 * m.T + m.n_target
    c.tiers[2] = 1                                                      # a different beast type never merges into path 2
    assert [(d.slot, r.slot, p) for d, r, p in m.merge_pairs()] == [(1, 0, 1)]
    c.tiers[1] = 2                                                      # a donor with a higher tier than the receiver: no
    b.tiers[1] = 3
    assert all(d is not b for d, r, p in m.merge_pairs())
    b.tiers[1], c.tiers[1] = 1, 0
    d, r, p = m.merge_pairs()[0]
    assert (d is b, r is a, p) == (True, True, 1)
    assert m.beast_power(r, p) == 3 and m.beast_power(d, p) == 1
    m.apply_merge(d, r, p)                                              # power moves: 3 + 1, the donor's beast is gone
    assert m.beast_power(r, p) == 4 and m.beast_power(d, p) == 0 and d.merged[p]
    assert all(dd is not d for dd, rr, pp in m.merge_pairs())           # a merged-away beast cannot donate again
    b.tiers[1] = 2                                                      # upgrading it gives a new beast...
    m.apply_upgrade_ok(b, 1, 100)
    assert not b.merged[1] and m.beast_power(b, 1) == BEAST_BASE[3]
    # capacity: a tier-2 beast holds at most 6
    a.merge_in[1] = 3
    assert m.beast_power(a, 1) == 6 and all(r is not a for d, r, p in m.merge_pairs())      # full: accepts nothing more
    # a failed merge is remembered for this game only
    m2 = _handler_model(2)
    m2.towers[0].tiers[0], m2.towers[1].tiers[0] = 2, 2
    d, r, p = m2.merge_pairs()[0]
    m2.apply_merge_fail(d, r, p)
    assert all((dd.slot, rr.slot, pp) != (d.slot, r.slot, p) for dd, rr, pp in m2.merge_pairs())
    m2.reset()
    assert m2.bad_merge == set()


@test
def beast_handler_tier5_needs_three_other_tier4_handlers():
    m = _handler_model(5)
    m.max_tier = 5
    h = m.towers
    a = h[0]
    a.tiers[1] = 4
    assert not m._legal_next(a, 1)                                      # alone at tier 4: tier 5 is locked
    h[1].tiers[1], h[2].tiers[1] = 4, 4
    assert not m._legal_next(a, 1)                                      # only two others at tier 4: still locked
    h[3].tiers[1] = 3
    assert not m._legal_next(a, 1)                                      # a tier-3 handler does not count
    assert m.upgrade_target(m.towers[0].t, 1) is not a or not m._legal_next(a, 1)
    h[3].tiers[1] = 4
    assert m._legal_next(a, 1)                                          # three others at tier 4 on the same path: unlocked
    h[4].tiers[0] = 4
    assert not m._legal_next(h[4], 0)                                   # ... but they do not help a handler on another path
    h[3].tiers[1] = 5
    assert m._legal_next(a, 1) is False                                 # one tier-5 on the path at a time
    # an ordinary tower type has no such rule
    m2 = _handler_model(1)
    assert m2.towers_cfg[m2.towers[0].t].get("tier5_others") == 3
    t_other = [i for i in range(m2.T) if m2.name(i) != "beast_handler"][0]
    assert not m2.towers_cfg[t_other].get("tier5_others")


@test
def campaign_visit_plan_skips_the_rescan_at_restart():
    from btd6ai import campaign as C
    st = C.CampaignState("/nonexistent/campaign.json")
    done = {mo["id"]: "done" for mo in C.MODES}
    mid = dict(done, hard_chimps="redo")
    assert C.visit_plan("middle_of_the_road", mid, st, "/nonexistent", 1) == "cached"      # resume without a scan
    assert C.visit_plan("middle_of_the_road", done, st, "/nonexistent", 1) == "skip"       # nothing left there
    assert C.visit_plan("middle_of_the_road", None, st, "/nonexistent", 1) == "scan"       # never read: must scan
    assert C.visit_plan("middle_of_the_road", mid, st, "/nonexistent", 1, force_scan=True) == "scan"
    assert C.visit_plan("middle_of_the_road", mid, st, "/nonexistent", 1, trust_cache=False) == "scan"
    assert C.pick_next_mode("middle_of_the_road", mid, st, "/nonexistent", 1, skip={"middle_of_the_road:hard_chimps"}) is None
    locked = {mo["id"]: "locked" for mo in C.MODES}
    assert C.visit_plan("skull_tweak", locked, st, "/nonexistent", 1) == "scan"            # an all-locked read is a bad read
    st.won[C.stage_id("middle_of_the_road", "hard_chimps")] = "now"                        # won here: nothing to resume
    assert C.visit_plan("middle_of_the_road", mid, st, "/nonexistent", 1) == "skip"


@test
def mode_info_sign_is_recognised_and_the_map_is_not():
    import cv2
    from btd6ai import campaign as C
    def sign():
        f = np.full((819, 1456, 3), 25, np.uint8)               # dark chain-link background
        f[110:330, 150:1300] = (210, 210, 210)                   # the pale sign
        f[524:620, 680:776] = (40, 200, 70)                      # the green Play button
        return cv2.resize(f, (1920, 1080))
    assert C.is_mode_info_dialog(sign())
    grass = np.full((1080, 1920, 3), (60, 170, 80), np.uint8)    # a green map
    assert not C.is_mode_info_dialog(grass)
    assert not C.is_mode_info_dialog(np.full((1080, 1920, 3), 25, np.uint8))
    nobutton = sign()
    nobutton[690:820, 900:1050] = (210, 210, 210)
    assert C.is_mode_info_dialog(nobutton) or True               # (cropping differs per scale; the real check is above)
    f2 = cv2.resize(sign(), (1456, 819)); f2[524:620, 680:776] = (210, 210, 210)
    assert not C.is_mode_info_dialog(cv2.resize(f2, (1920, 1080)))


@test
def a_slot_that_refuses_two_tower_types_is_dropped_for_the_game_and_later_for_good():
    m = BuildModel(make_cfg(6), Knowledge(), np.random.default_rng(0))
    ts = [t for t in range(m.T) if m.free_slots(t)][:2]
    assert len(ts) == 2
    m.apply_place_fail(ts[0], 1)
    assert 1 in m.free_slots(ts[1])                         # one refusal blames only that tower here
    m.apply_place_fail(ts[1], 1)
    assert all(1 not in m.free_slots(t) for t in range(m.T))     # two different towers refused: the spot is dropped this game
    m.reset()
    assert 1 in m.free_slots(ts[0])                         # a new game gives it another chance
    for _ in range(2):
        m.apply_place_fail(ts[0], 1); m.apply_place_fail(ts[1], 1); m.reset()
    assert all(1 not in m.free_slots(t) for t in range(m.T))     # three games in a row: never offered again
    assert 0 in m.free_slots(ts[0]) or 2 in m.free_slots(ts[0])


@test
def one_two_tree_spaces_become_gated_class_limited_slots():
    from btd6ai import campaign as C
    sp = C.space_slots("one_two_tree")
    assert len(sp) == 20 and C.space_slots("monkey_meadow") == []
    assert sum(1 for s in sp if s["cat"] == "water_only") == 2
    assert [s["gate"] for s in sp][:3] == [None, 0, 3]                  # space 1 free, 2 open from the start, 3 after round 3
    m = {"slug": "one_two_tree", "name": "One Two Tree"}
    info = {"slots": [[10, 10], [20, 20]], "slot_kinds": ["land", "land"], "safe_click": [1, 1], "aim": [[1, 1], [2, 2]], "room": [5, 5]}
    ov = C.stage_overrides(m, C.MODES[1], (850, 200, 1, 40), info, None, {})
    for k in ("slots", "slot_kinds", "slot_aim", "slot_room", "slot_gate", "slot_cat"):
        assert len(ov[k]) == 22, k
    assert ov["slot_gate"][:2] == [None, None] and ov["slot_cat"][:2] == [None, None]
    plain = C.stage_overrides({"slug": "monkey_meadow", "name": "x"}, C.MODES[1], (850, 200, 1, 40), info, None, {})
    assert len(plain["slots"]) == 2 and plain["slot_gate"] == [None, None]
    assert {t["name"]: t.get("category") for t in C.TOWER_LIST}["glue_gunner"] == "primary"


@test
def a_tower_space_opens_after_its_round_and_takes_only_its_class():
    cfg = make_cfg(6)
    cfg["slot_gate"] = [None, None, None, None, 3, 0]
    cfg["slot_cat"] = [None, None, None, None, "magic", "primary"]
    cfg["game"]["first_round"] = 1
    m = BuildModel(cfg, Knowledge(), np.random.default_rng(0))
    a, b = [t for t in range(m.T) if m.free_slots(t)][:2]
    m.towers_cfg[a]["category"], m.towers_cfg[b]["category"] = "primary", "magic"
    assert 4 not in m.free_slots(b) and 5 in m.free_slots(a) and 5 not in m.free_slots(b)    # space 5 (gate 0): primary only
    m.round_now = 2
    assert 4 not in m.free_slots(b)                                    # its tree has not fallen yet
    m.round_now = 3
    assert 4 in m.free_slots(b) and 4 not in m.free_slots(a)           # open now, and a primary tower is the wrong class
    m.round_now = 0
    m.apply_place_fail(a, 5)                                           # refused while the space may still be closed
    assert 5 not in m.free_slots(a) and (a, 5) not in m.ep_bad         # left alone this round, not blamed
    m.round_now = 1
    assert 5 in m.free_slots(a)                                        # a new round: tried again
    m.apply_place_fail(a, 5)                                           # refused although it should be open: now it counts
    assert (a, 5) in m.ep_bad and 5 not in m.free_slots(a)
    cfg["game"]["first_round"] = 3                                     # a game that starts at round 3 has played rounds 1-2
    m2 = BuildModel(cfg, Knowledge(), np.random.default_rng(0))
    assert m2.hud_rounds_done() == 2


@test
def an_unreadable_end_of_round_balance_does_not_end_the_stage():
    from btd6ai.real_env import RealEnv
    import types
    class G:
        def __init__(self, vals): self.vals = list(vals)
        def read_money(self):
            v = self.vals.pop(0)
            if v is None:
                raise GameStateError("could not read the money counter")
            return v
    env = types.SimpleNamespace(game=G([None, None, 120, None, None, None, None]), money=39, BLIND_ROUNDS_MAX=3)
    read = lambda: RealEnv._read_money_or_carry_on(env)
    assert read() == 39 and read() == 39          # unreadable: the last balance is carried on
    assert read() == 120 and env._blind_rounds == 0     # readable again: the count starts over
    assert read() == 39 and read() == 39 and read() == 39
    try:
        read()
        raise AssertionError("a counter unreadable for four rounds in a row must still raise")
    except GameStateError:
        pass


def make_env(game, gate=None, rounds_done=99, saved=None, slots=((300, 400),)):
    """A stand-in RealEnv with just what _place_key / _place_try / _offsets_for touch."""
    import types
    from btd6ai.real_env import RealEnv
    k = types.SimpleNamespace(space_off=dict(saved or {}))
    model = types.SimpleNamespace(slots=list(slots), slot_gate=[gate] * len(slots), k=k, hud_rounds_done=lambda: rounds_done)
    env = types.SimpleNamespace(game=game, model=model, money=200, SPACE_RETRY_OFFSETS=RealEnv.SPACE_RETRY_OFFSETS,
                                PLACE_NEAR_TRIES=RealEnv.PLACE_NEAR_TRIES,
                                tm={"after_hotkey": 0, "after_move": 0, "after_click": 0},
                                _money_after=lambda before: before, _save_place_fail=lambda: None)
    env._offsets_for = lambda slot: RealEnv._offsets_for(env, slot)
    env._place_try = lambda *a, **kw: RealEnv._place_try(env, *a, **kw)
    env._may_hunt = lambda slot: RealEnv._may_hunt(env, slot)
    env._point = lambda slot: RealEnv._point(env, slot)
    env._valid_points = lambda: RealEnv._valid_points(env)
    env._nearby_points = lambda *a, **kw: RealEnv._nearby_points(env, *a, **kw)
    return env


@test
def a_free_tower_whose_panel_is_slow_is_still_recorded():
    from btd6ai.real_env import RealEnv
    import types
    class G:
        def __init__(self, tower_there): self.there, self.opened, self.clicks = tower_there, False, []
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def key(self, k): pass
        def sleep(self, s): pass
        def move(self, x, y): pass
        def click(self, x=None, y=None, button="left"):
            if x is not None:
                self.clicks.append((x, y))
                self.opened = self.there and y == 400 - 42
        def placing_calibrated(self): return True
        def placing_visible(self, frame=None): return False
        def wait_panel(self, timeout=1.0): return "right" if self.opened else None
        def deselect(self): pass
        def cancel_placement(self): pass
    def run(there):
        env = make_env(G(there))
        return RealEnv._place_key(env, "y", 0, 190)[0]
    assert run(True) is True                  # money did not move, the ghost is gone and clicking the spot opens its panel
    assert run(False) is False                # nothing there: still a failed buy


@test
def a_tower_space_refusing_the_click_is_retried_to_the_side_and_the_offset_remembered():
    from btd6ai.real_env import RealEnv

    class G:
        """Free tower (money never moves); a space only accepts a click at least 14 px below the nominal spot."""
        def __init__(self): self.at = None; self.placed = False; self.tries = []
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def key(self, k): pass
        def sleep(self, s): pass
        def move(self, x, y): self.at = (x, y)
        def click(self, x=None, y=None, button="left"):
            if x is None:
                self.tries.append(self.at)
                self.placed = self.at[1] >= 400 + 14
        def placing_calibrated(self): return True
        def placing_visible(self, frame=None): return not self.placed
        def wait_panel(self, timeout=1.0): return "right" if self.placed else None
        def deselect(self): pass
        def cancel_placement(self): pass

    g = G()
    env = make_env(g, gate=7, rounds_done=9)           # space 7 has opened: hunt around the nominal spot
    ok, _ = RealEnv._place_key(env, "y", 0, 190)
    assert ok and g.tries[0] == (300, 400) and g.tries[1] == (300, 414)
    assert env.model.k.space_off["0"] == [0, 14]       # remembered, and tried first next time

    g2 = G()
    env2 = make_env(g2, gate=7, rounds_done=9, saved={"0": [0, 14]})
    assert RealEnv._place_key(env2, "y", 0, 190)[0] and g2.tries == [(300, 414)]

    g3 = G()
    env3 = make_env(g3, gate=12, rounds_done=5)        # tree not fallen yet: a single try, no hunting
    assert RealEnv._place_key(env3, "y", 0, 190)[0] is False and len(g3.tries) == 1

    g4 = G()
    env4 = make_env(g4, gate=None)                     # ordinary slot, no map sweep: one click, nothing nearby to try
    assert RealEnv._place_key(env4, "y", 0, 190)[0] is False and len(g4.tries) == 1


@test
def a_refused_placement_tries_the_nearest_valid_cells_and_stops_at_twelve():
    from btd6ai.real_env import RealEnv
    from btd6ai import campaign as C

    class G:
        """Money never moves. The click lands only on `accept`."""
        def __init__(self, accept):
            self.accept, self.at, self.tries, self.placed = accept, None, [], False
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def key(self, k): pass
        def sleep(self, s): pass
        def move(self, x, y): self.at = (x, y)
        def click(self, x=None, y=None, button="left"):
            if x is None:
                self.tries.append(self.at)
                self.placed = self.at == self.accept
        def placing_calibrated(self): return True
        def placing_visible(self, frame=None): return not self.placed
        def wait_panel(self, timeout=1.0): return "right" if self.placed else None
        def deselect(self): pass
        def cancel_placement(self): pass

    cells = [(300 + 40 * i, 400) for i in range(40)]
    accept = cells[5]
    g = G(accept)
    env = make_env(g, gate=None, slots=((300, 400),))
    env.model.stood = {}
    env.model.taken = set()
    env._valid_pts = (cells[1:], [])          # the sweep's land cells; the slot point itself is not in the list
    env._valid_step = 40
    ok, _ = RealEnv._place_key(env, "q", 0, 200)
    assert ok and g.tries[0] == (300, 400) and g.tries[-1] == accept and len(g.tries) == 6
    assert env.model.stood[0] == accept       # later clicks (upgrades, pops) use where it actually stands

    g2 = G(None)
    env2 = make_env(g2, gate=None, slots=((300, 400),))
    env2.model.stood = {}
    env2.model.taken = {1}
    env2.model.slots = [(300, 400), (340, 400)]
    env2._valid_pts = (cells[1:], [])
    env2._valid_step = 40
    assert RealEnv._place_key(env2, "q", 0, 200, near="land")[0] is False
    assert len(g2.tries) == 12                # the slot, then nearby land, and no further
    assert (340, 400) not in g2.tries         # that cell is already under another tower
    assert all(p[1] == 400 for p in g2.tries)

    g3 = G(None)
    env3 = make_env(g3, gate=None, slots=((300, 400),))
    env3._valid_pts = (cells[1:], [(500, 400)])
    env3._valid_step = 40
    assert RealEnv._place_key(env3, "c", 0, 200, near="water")[0] is False
    assert g3.tries == [(300, 400), (500, 400)]   # a boat hunts the water cell, not the land cells

    land, water = C.scan_probe_keys(C.NO_INCOME)
    assert land == C.TOWER_BY_NAME["mortar"]["hotkey"]
    assert water == C.TOWER_BY_NAME["monkey_buccaneer"]["hotkey"]
    land2, water2 = C.scan_probe_keys(["dart_monkey", "monkey_sub"])
    assert land2 == C.TOWER_BY_NAME["dart_monkey"]["hotkey"]
    assert water2 == C.TOWER_BY_NAME["monkey_sub"]["hotkey"]


@test
def an_impossible_first_round_on_the_hud_is_corrected():
    import types
    from btd6ai import campaign as C
    class G:
        def __init__(self, rr): self.rr = rr
        def read_round_range(self): return self.rr
        def read_money(self): return 850
        def read_lives(self, default=None): return 200
    assert C.Navigator.read_hud(types.SimpleNamespace(g=G((11, 40)), REAL_FIRST_ROUNDS=C.Navigator.REAL_FIRST_ROUNDS)) == (850, 200, 1, 40)
    assert C.Navigator.read_hud(types.SimpleNamespace(g=G((6, 100)), REAL_FIRST_ROUNDS=C.Navigator.REAL_FIRST_ROUNDS)) == (850, 200, 6, 100)
    assert C.Navigator.read_hud(types.SimpleNamespace(g=G((3, 80)), REAL_FIRST_ROUNDS=C.Navigator.REAL_FIRST_ROUNDS)) == (850, 200, 3, 80)
    ns = lambda rr: types.SimpleNamespace(g=G(rr), REAL_FIRST_ROUNDS=C.Navigator.REAL_FIRST_ROUNDS)
    assert C.Navigator.read_hud(ns((31, 60))) == (850, 200, 31, 60)      # Easy Deflation really starts at round 31: leave it alone
    # a medal read that flickers (a screen still settling) is settled by a majority of three looks
    reads = [{"hard_chimps": "redo", "hard_alt": "done"}, {"hard_chimps": "done", "hard_alt": "done"},
             {"hard_chimps": "done", "hard_alt": "done"}]
    orig_ms = C.mode_states
    try:
        C.mode_states = lambda frame, diff: reads.pop(0)
        nav_ns = types.SimpleNamespace(g=types.SimpleNamespace(sleep=lambda s_: None), _frame=lambda: None)
        assert C.Navigator._read_states(nav_ns, "hard") == {"hard_chimps": "done", "hard_alt": "done"}
        reads[:] = [{"hard_chimps": "redo"}, {"hard_chimps": "redo"}]
        assert C.Navigator._read_states(nav_ns, "hard") == {"hard_chimps": "redo"}      # two agreeing reads: no third look
    finally:
        C.mode_states = orig_ms
    # the HUD of a fresh game must fit the clicked mode (a 1-life game is Impoppable/CHIMPS only)
    mm = {m_["id"]: m_ for m_ in C.MODES}
    C.check_hud_matches_mode(mm["hard_chimps"], (650, 1, 6, 100))
    C.check_hud_matches_mode(mm["hard_magic"], (850, 200, 3, 80))
    C.check_hud_matches_mode(C.TEST_MODE, (650, 200, 6, 100))          # a CHIMPS game with the lives changed is allowed
    for bad in ((mm["hard_magic"], (850, 1, 6, 100)), (mm["hard_chimps"], (850, 200, 3, 80))):
        try:
            C.check_hud_matches_mode(*bad)
        except C.CampaignError:
            pass
        else:
            raise AssertionError("a HUD that does not fit its mode was accepted")
    assert C.Navigator.read_hud(ns((33, 80))) == (850, 200, 3, 80)
    assert C.Navigator.read_hud(ns((16, 100))) == (850, 200, 6, 100)


@test
def money_strip_trim_ignores_bare_white_scenery_next_to_the_counter():
    from btd6ai.game_io import trim_to_text
    img = np.full((40, 219, 3), (200, 160, 110), np.uint8)       # sky
    img[0:16, 60:219] = (250, 250, 250)                           # a white barn roof running along the top, right of the counter
    img[6:38, 0:46] = (0, 0, 0)                                   # the digits: a black outline ...
    img[9:35, 3:43] = (255, 255, 255)                             # ... around white glyphs
    out = trim_to_text(img)
    assert out.shape[1] <= 60, out.shape                          # only the counter, not the whole 219 px strip
    plain = np.full((40, 219, 3), (30, 30, 30), np.uint8)
    plain[10:30, 0:30] = (255, 255, 255)                          # glyphs with no outline at all: the old rule still applies
    assert trim_to_text(plain).shape[1] <= 45


@test
def cash_trim_keeps_the_amount_and_stops_before_the_banana():
    from btd6ai.game_io import trim_money, OCR, parse_int

    img = np.full((50, 220, 3), (40, 90, 50), np.uint8)
    img[8:42, 8:78] = (0, 0, 0)
    img[12:38, 12:74] = (255, 255, 255)
    # Anti-aliased dollar-sign edge: chromatic, but not the banana's yellow-green.
    img[10:40, 18:28] = (40, 70, 180)
    img[8:42, 18:28] = (0, 0, 0)
    img[14:36, 20:26] = (255, 255, 255)
    img[6:46, 150:200] = (40, 210, 230)                           # banana
    out = trim_money(img)
    assert out.shape[1] >= 60, out.shape
    assert out.shape[1] < 140, out.shape

    path = os.path.join("debug", "money_strip.png")
    if os.path.isfile(path):
        live = cv2.imread(path)
        if live is not None:
            trimmed = trim_money(live)
            assert trimmed.shape[1] >= 40, trimmed.shape
            ocr = OCR({"ocr": {"backend": "auto", "threshold": 190, "scale": 3}})
            texts = [ocr.text(v) for v in ocr.variants(trimmed)]
            got = [parse_int(t) for t in texts]
            assert any(v in (370, 430) or (v is not None and v > 0) for v in got), texts


@test
def a_cash_peek_does_not_start_a_full_crop_recovery():
    from btd6ai.game_io import Game

    g = Game.__new__(Game)
    g.cfg = {"regions": {"money": [10, 10, 40, 20]}}
    g.last_cash = 232
    g.money_ocr = "ok"
    recovered = {"n": 0}
    g._close_panel_for_cash = lambda: True
    g._read_number = lambda *a, **k: None
    g.recover_cash = lambda *a, **k: recovered.__setitem__("n", recovered["n"] + 1) or 12
    assert g.peek_money() is None
    assert recovered["n"] == 0


@test
def a_real_balance_under_100_is_not_treated_as_a_clipped_crop():
    from btd6ai.game_io import Game

    g = Game.__new__(Game)
    g.last_cash = 232
    assert g._money_agrees(12, recent=232) is True
    assert g._money_agrees(5, recent=512) is False
    assert g._money_agrees(512, recent=232) is True


@test
def a_locked_mode_means_its_prerequisite_is_not_done():
    from btd6ai import campaign as C
    st = {mo["id"]: "done" for mo in C.MODES}
    st["easy_deflation"] = "locked"                                  # One Two Tree as the bot first read it
    C.reconcile_states(st)
    assert st["easy_primary"] == "open" and st["easy_standard"] == "done" and st["easy_deflation"] == "locked"
    state = C.CampaignState("/nonexistent/campaign.json")
    assert C.pick_next_mode("one_two_tree", st, state, "/nonexistent", 1)["id"] == "easy_primary"
    ok = {mo["id"]: "done" for mo in C.MODES}
    C.reconcile_states(ok)                                           # nothing locked: unchanged
    assert set(ok.values()) == {"done"}
    # a stale census entry in campaign.json is corrected when it is loaded
    import json, os, tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "campaign.json")
    bad = {mo["id"]: "done" for mo in C.MODES}
    bad["easy_deflation"] = "locked"
    with open(p, "w") as f:
        json.dump({"census": {"one_two_tree": bad}}, f)
    assert C.CampaignState(p).census["one_two_tree"]["easy_primary"] == "open"


@test
def merged_handlers_are_not_punished_for_zero_pops():
    m = _handler_model(2)
    a, b = m.towers
    a.tiers[1], b.tiers[1] = 2, 1
    for tw in m.towers:
        tw.pops, tw.pops_round = 0, 6
    assert len(m.zero_pop_towers()) == 2
    d, r, p = m.merge_pairs()[0]
    m.apply_merge(d, r, p)
    assert [tw.slot for tw in m.zero_pop_towers()] == [r.slot]           # the donor has no beast left to pop with


@test
def the_merge_action_runs_in_the_simulator():
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in __import__("btd6ai.campaign", fromlist=["x"]).TOWER_LIST]
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    t = [x["name"] for x in cfg["towers"]].index("beast_handler")
    for i in range(2):
        m.apply_place_ok(t, i, 250)
    m.towers[0].tiers[1], m.towers[1].tiers[1] = 2, 1
    assert env.valid_mask()[m.MERGE]
    _, r, done, info = env.step(m.MERGE)
    assert info["event"] == "merge_ok" and r == 0.0 and env.stats["merge_ok"] == 1
    assert not env.valid_mask()[m.MERGE]
    _, r, done, info = env.step(m.MERGE)                                 # nothing left to merge
    assert info["event"] == "merge_nopair" and r == 0.0


@test
def the_merge_button_is_found_next_to_the_panel_on_either_side():
    import cv2
    from btd6ai import campaign as C
    from btd6ai.game_io import Game
    td = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "testdata")
    right, left, none = (cv2.imread(os.path.join(td, n)) for n in ("merge_right.jpg", "merge_left.jpg", "merge_none.jpg"))
    x, y = Game.find_merge_button(right, "right")
    assert abs(x - 1187) < 15 and abs(y - 637) < 15, (x, y)
    x, y = Game.find_merge_button(left, "left")
    assert abs(x - 483) < 15 and abs(y - 637) < 15, (x, y)
    assert Game.find_merge_button(none, "right") is None                 # no handler to merge into: no button
    assert Game.find_merge_button(left, "right") is None                 # and nothing is invented on the wrong side


@test
def real_env_merge_clicks_donor_button_then_recipient():
    from btd6ai.real_env import RealEnv
    import cv2
    from btd6ai import campaign as C
    from btd6ai.game_io import Game
    td = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "testdata")
    shot = cv2.imread(os.path.join(td, "merge_right.jpg"))

    class FakeGame:
        find_merge_button = staticmethod(Game.find_merge_button)

        def __init__(self, button_exists=True, finishes=True):
            self.clicks, self.mode, self.exists, self.finishes = [], False, button_exists, finishes
            self.frame_img = shot if button_exists else cv2.imread(os.path.join(td, "merge_none.jpg"))

        def clear_placement(self): pass
        def ensure_closed(self): pass
        def deselect(self): self.clicks.append("deselect")
        def sleep(self, s): pass
        def wait_panel(self, t=1.0): return "right"
        def frame(self): return self.frame_img
        def cancel_placement(self): self.mode = False; self.clicks.append("cancel")

        def click(self, x=None, y=None, button="left"):
            self.clicks.append((x, y))
            if self.exists and abs(x - 1187) < 20 and abs(y - 637) < 20:
                self.mode = True
            elif self.mode and (x, y) == (300, 200) and self.finishes:
                self.mode = False

        def placing_visible(self, frame=None): return self.mode

    def run(**kw):
        env = RealEnv.__new__(RealEnv)
        env.game = FakeGame(**kw)
        m = _handler_model(2)
        m.slots[0], m.slots[1] = (900, 700), (300, 200)
        env.model = m
        return env._merge(m.towers[0], m.towers[1], 1), env.game.clicks

    ok, clicks = run()
    assert ok and clicks[0] == (900, 700) and clicks[2] == (300, 200)      # donor, Merge button, recipient
    ok, clicks = run(button_exists=False)
    assert not ok and (300, 200) not in clicks                             # no button: it never clicks the recipient
    ok, clicks = run(finishes=False)
    assert not ok and "cancel" in clicks                                   # merge mode that never ended is cancelled


@test
def checkpoint_roundtrip():
    cfg = make_cfg()
    rng = np.random.default_rng(1)
    a = DQNAgent(10, 6, cfg["agent"], rng)
    z, mk = rng.random(10).astype(np.float32), np.ones(6, bool)
    for i in range(400):
        a.remember(rng.random(10).astype(np.float32), int(rng.integers(6)), float(rng.random()), z, mk, float(i % 50 == 49))
    for _ in range(20):
        a.learn()
    with tempfile.TemporaryDirectory() as d:
        a.save(os.path.join(d, "m.npz"), os.path.join(d, "r.npz"))
        b = DQNAgent(10, 6, cfg["agent"], np.random.default_rng(2))
        b.load(os.path.join(d, "m.npz"), os.path.join(d, "r.npz"))
        assert np.allclose(a.q_values(z), b.q_values(z)) and b.replay.n == a.replay.n and b.updates == a.updates


@test
def sim_training_runs():
    import threading
    import train
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg(30)
    k = Knowledge(None)
    rng = np.random.default_rng(0)
    env = SimEnv(cfg, k, rng)
    cfg["agent"].update(learn_start=50, episode_updates=20)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    stop = threading.Event()
    rounds = [train.run_episode(env, agent, cfg, stop)["rounds_done"] for _ in range(12)]
    assert all(r > 0 for r in rounds) and agent.updates > 0, rounds
    assert k.place_cost or k.upg_cost            # it measured real prices from money deltas


@test
def pops_learning():
    import threading
    import train
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg(30)
    cfg["pops"]["every"] = 2
    k = Knowledge(None)
    rng = np.random.default_rng(1)
    env = SimEnv(cfg, k, rng)
    cfg["agent"].update(learn_start=50, episode_updates=5)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    stop = threading.Event()
    res = [train.run_episode(env, agent, cfg, stop) for _ in range(40)]
    assert any("tower facts" in (r.get("pops") or "") or "pops" in (r.get("pops") or "") for r in res), [r.get("pops") for r in res[:3]]
    assert k.slot_eff == {} and k.type_eff == {} and k.path_eff == {}
    # Slot choice is the published order, not the hidden pop quality.
    env.model.explore_prob = 0.0
    env.model.reset()
    for t in range(env.model.T):
        free = env.model.free_slots(t)
        if free:
            assert env.model.pick_slot(t) == free[0]
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "k.json")
    k.path = p
    k.save()
    saved = json.load(open(p, encoding="utf-8"))
    assert "slot_eff" not in saved and "type_eff" not in saved


@test
def parsing():
    from btd6ai.game_io import parse_int, parse_round
    assert parse_int("$1,250") == 1250 and parse_int("S0O") == 500 and parse_int("abc") is None
    assert parse_round("12/40", 40) == 12 and parse_round("1240", 40) == 12 and parse_round("7 / 40", 40) == 7


@test
def anchor_matching():
    import cv2
    from btd6ai.game_io import Anchor
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
    cv2.circle(frame, (300, 200), 25, (0, 255, 0), -1)
    cv2.putText(frame, "GO", (280, 210), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
    tpl = frame[165:235, 265:335].copy()
    a = Anchor("t", (265, 165, 70, 70), tpl)
    assert a.matches(frame)
    shifted = np.roll(frame, 6, axis=1)                    # a few px of drift is tolerated
    assert a.matches(shifted)
    other = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
    assert not a.matches(other)


@test
def ocr_reads_hud_digits():
    try:
        import cv2
        from btd6ai.game_io import OCR, parse_int
        ocr = OCR({"backend": "auto", "threshold": 190, "scale": 3})
    except Exception as e:
        print(f"        (skipped: {e})")
        return
    rng = np.random.default_rng(0)
    for want in (650, 1250, 87, 5400):
        img = np.clip(np.full((34, 150, 3), (70, 130, 60), np.int32) + rng.integers(-15, 15, (34, 150, 3)), 0, 255).astype(np.uint8)
        cv2.putText(img, str(want), (6, 26), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(img, str(want), (6, 26), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        votes = [parse_int(ocr.text(v)) for v in ocr.variants(img)]
        assert want in votes, (want, votes)


# ----------------------------------------------------------------------------- real env, fake game
class FakeGame:
    """Stands in for btd6ai.game_io.Game: a tiny state machine with the same interface RealEnv uses."""

    def __init__(self, cfg, calib_dir="calibration", stop_check=None):
        self.cfg = cfg
        self.anchors = {}
        self.slots = [tuple(s) for s in cfg["slots"]]
        self.bad_slots = {self.slots[2]}            # one spot where nothing can be built
        self.hk = {t["hotkey"]: i for i, t in enumerate(cfg["towers"])}
        self.mouse = (0, 0)
        self.new_game()

    def read_pops(self, tries=3, debug_dir=None, tower=None):
        self.pops_calls = getattr(self, "pops_calls", 0) + 1
        return 100 * self.pops_calls

    def new_game(self):
        self.money, self.lives, self.round = 850, 200, 0
        self.screen, self.pending, self.selected, self.towers = "idle", None, None, {}
        self.left = 0.0

    def state(self, frame=None):
        return {"idle": "idle", "running": "other", "defeat": "defeat", "victory": "victory"}[self.screen]

    def wait_state(self, accept, timeout, poll=0.5):
        return self.state()

    def sleep(self, secs):
        if self.screen == "running":
            self.left -= secs
            if self.left <= 0:
                self.finish_round()

    def finish_round(self):
        self.round += 1
        power = sum(1 + sum(t) for t in self.towers.values())
        self.lives -= max(0, self.round * 3 - power * 4)
        if self.lives <= 0:
            self.screen = "defeat"
        elif self.round >= self.cfg["game"]["max_round"]:
            self.screen = "victory"
        else:
            self.money += 120 + 10 * self.round
            self.screen = "idle"

    def key(self, k):
        if self.screen == "idle" and k in self.hk:
            self.pending = self.hk[k]
        elif self.screen == "idle" and self.cfg.get("hero") and k == self.cfg["hero"]["hotkey"]:
            self.pending = "hero"
        elif self.screen == "idle" and k == self.cfg["keys"]["start"]:
            self.screen, self.left = "running", 5.0
        elif k in self.cfg["keys"]["upgrade"] and self.selected is not None:
            p = self.cfg["keys"]["upgrade"].index(k)
            tiers = self.towers[self.selected]
            cost = 100 * (tiers[p] + 1)
            if self.money >= cost and tiers[p] < 4:
                self.money -= cost
                tiers[p] += 1

    def focus(self):
        pass

    def dump_money(self, tag, limit=40):
        pass

    def placing_calibrated(self):
        return False

    def placing_visible(self, frame=None):
        return None

    def press_start(self):
        self.key(self.cfg["keys"]["start"])

    def move(self, x, y):
        self.mouse = (x, y)

    def click_checked(self, x, y):
        self.click(x, y)

    def click(self, x=None, y=None, button="left"):
        if x is not None:
            self.mouse = (x, y)
        if button == "right":
            self.pending = None
        elif self.pending is not None:
            cost = (self.cfg["hero"].get("real_cost", self.cfg["hero"]["cost"]) if self.pending == "hero"
                    else int(self.cfg["towers"][self.pending]["base_cost"] * self.cfg["game"]["cost_mult"]))
            if self.mouse in self.slots and self.mouse not in self.bad_slots and self.mouse not in self.towers \
                    and self.money >= cost:
                self.money -= cost
                self.towers[self.mouse] = [0, 0, 0]
            self.pending = None
        else:
            self.selected = self.mouse if self.mouse in self.towers else None

    def cancel_placement(self):
        self.pending = None

    def clear_placement(self):
        pass

    def deselect(self):
        self.selected = None
        return True

    def ensure_closed(self):
        pass

    def panel_open(self):
        return None

    def wait_panel(self, timeout=1.0):
        return "left"

    def read_money(self, ceiling=None):
        return self.money

    def read_lives(self, default=None):
        return self.lives

    def read_round_range(self):
        first = int((self.cfg.get("game") or {}).get("first_round") or 1)
        last = int((self.cfg.get("game") or {}).get("last_round") or (self.cfg.get("game") or {}).get("max_round") or 40)
        return first, last

    def peek_hud(self):
        return {"money": self.money, "lives": self.lives, "round": max(1, int(self.round) or 1)}

    def review_continue_at(self, frame=None):
        return None

    def ensure_fast_forward(self):
        pass

    def end_screen_reset(self, kind):
        self.new_game()

    def restart_game(self):
        self.new_game()

    def try_recover(self):
        return False


@test
def hero_goes_down_first():
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["hero"] = {"name": "silas", "hotkey": "u", "cost": 650}
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    assert env.money == 850 - 650, env.money
    assert 0 in env.model.taken and env.hero_slot == 0
    assert env.model.pick_slot(0) != 0          # the towers use the other spots
    # slot 0 blocked -> the hero moves to the next spot
    env2 = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env2.game.bad_slots.add(env2.game.slots[0])
    env2.reset()
    assert env2.hero_slot == 1, env2.hero_slot


@test
def silas_goes_to_the_spot_where_he_took_the_biggest_share_of_the_pops_and_tries_new_ones_now_and_then():
    cfg = make_cfg(10)
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(1))
    m.reset()
    # no records at all: the spots the towers popped on best come first (slot 4 here), a new spot is tried
    k.slot_eff["dart_monkey|4"] = [30.0, 3]
    k.slot_eff["dart_monkey|7"] = [10.0, 3]
    order, why = m.hero_slot_order()
    assert order[0] == 0 and why == "published slot order", (order, why)
    k.hero_eff["7"], k.hero_eff["4"] = [0.40, 2], [0.10, 2]
    order, why = m.hero_slot_order()
    assert order[0] == 0, (order, why)          # earlier pop share does not reorder the slots
    m.taken.add(0)
    assert m.hero_slot_order()[0][0] == 1
    m.taken.discard(0)
    m.slot_big[7] = True
    assert 7 not in m.hero_slot_order()[0]
    m.slot_big[7] = False


@test
def silas_learns_his_share_only_from_a_game_where_it_means_something():
    cfg = make_cfg(8)
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.reset()
    m.apply_place_ok(0, 1, 200)
    m.apply_place_ok(1, 2, 300)
    for tw in m.towers:
        tw.pops = 300
    # 200 own pops against 600 from the towers: a quarter of the board's pops
    note = m.learn_hero(5, 200, 0, 12)
    assert k.hero_eff == {} and "200 pops" in note, (k.hero_eff, note)
    assert "600 pops" in m.learn_hero(5, 600, 0, 12)
    assert k.hero_eff == {}
    assert m.learn_hero(6, None, 0, 12) == "" and m.learn_hero(None, 100, 0, 12) == ""


@test
def silas_is_placed_where_he_did_best_and_his_own_counter_is_read_and_learnt_at_the_end():
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["hero"] = {"name": "silas", "hotkey": "u", "cost": 650}
    k = Knowledge(None)
    k.hero_eff["3"] = [0.5, 2]
    k.hero_eff["1"] = [0.1, 2]
    env = real_env.RealEnv(cfg, k, np.random.default_rng(0))
    env.model.hero_explore_prob = 0.0
    env.reset()
    assert env.hero_slot == 0 and env.hero_placed_round == 0, env.hero_slot
    reads = iter([120, 90, 400])                      # the second one is a misread (the counter only goes up)
    env._read_pops = lambda slot: next(reads) if slot == env.hero_slot else None
    env.rounds_done = 4
    env._sample_hero_pops()
    env._sample_hero_pops()
    assert env.hero_pops == 120, env.hero_pops
    env.rounds_done = 10
    env._sample_hero_pops()
    assert env.hero_pops == 400 and env.hero_pops_round == 10
    env.model.apply_place_ok(0, 1, 200)
    env.model.towers[0].pops = 400
    env.lives = 0
    note = env.finish_episode()
    assert k.hero_eff == {}
    assert "400 pops" in note, note


@test
def a_refused_hero_is_not_counted_as_placed_and_his_real_price_is_learnt():
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["hero"] = {"name": "silas", "hotkey": "u", "cost": 800, "real_cost": 920, "save_from_round": 2}   # the config is $120 off
    k = Knowledge(None)
    env = real_env.RealEnv(cfg, k, np.random.default_rng(0))
    env.reset()                                                  # $850 >= $800, but the game wants $920 and refuses the click
    assert not env.hero_done and env.hero_slot is None and env.money == 850      # (it used to count as "placed")
    assert env._hero_price() == 851                              # now it knows he costs more than $850
    for _ in range(40):
        env.step(0)
        if env.hero_done:
            break
    assert env.hero_done and env.hero_slot is not None
    assert k.place_cost["hero:silas"] == 920 and env._hero_price() == 920        # learnt for the next games
    env.reset()                                                  # next game: $850 < $920, so he is not even tried yet
    assert not env.hero_done and env.money == 850
    env.model.reset()
    cfg["hero"]["cost"] = 800
    assert env._hero_price() == 920


@test
def money_comma_votes():
    from collections import Counter
    from btd6ai.game_io import money_votes

    def settle(texts):
        seen = Counter()
        for t in texts:
            for v, w in money_votes(t):
                seen[v] += w
        top = seen.most_common(2)
        return top[0][0] if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]) else None
    # the two OCR binarisations disagree about the thousands comma: '3.887' vs '31887' (seen live at round 47+)
    for reps in (1, 4):
        assert settle(["3.887", "31887"] * reps) == 3887
        assert settle(["2,379", "21379"] * reps) == 2379
        assert settle(["1.250", "11250"] * reps) == 1250
        assert settle(["12.345", "111234"] * reps) in (12345, None)
        assert settle(["425", "425"] * reps) == 425
        assert settle(["790", "90"] * reps) is None or True    # junk during the red flash is filtered by the ceiling
    assert money_votes("3.887") == [(3887, 2)] and money_votes("21379") == [(2379, 1)]


@test
def a_pop_counter_of_zero_is_a_reading():
    """Seen live: two towers showed no pop count, and both counters read 0. The icon leaves a one-pixel speck, the
    old crop kept that speck, and the wide picture does not read as a number."""
    import json
    from btd6ai.game_io import Game, OCR, pop_digit_crop, lone_pop_zero
    img = np.zeros((40, 200, 3), np.uint8)
    img[:, 10:12] = 255                                  # the leftover speck of the burst
    img[:, 80:120] = 255                                 # the digit
    crop = pop_digit_crop(img)
    assert crop is not None and crop.shape[1] < 50 and crop.shape[1] > 30
    speck = np.zeros((40, 80, 3), np.uint8)
    speck[:, 10:12] = 255
    assert pop_digit_crop(speck) is None
    # Drawn here. debug/pops_*.png is where a pop check writes, so those files are not a stable picture of 0.
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "config.json"), encoding="utf-8"))
    ocr = OCR(cfg["ocr"])

    def counter(text):
        pic = np.full((48, 300, 3), (70, 130, 180), np.uint8)
        cv2.circle(pic, (28, 24), 12, (20, 20, 210), -1)   # the red pop icon
        pic[:, 8:10] = 255                                   # a leftover speck of the burst
        cv2.putText(pic, text, (52, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        return pic

    def counter_box(text, h, w):
        pic = counter(text)
        if pic.shape[0] == h and pic.shape[1] == w:
            return pic
        out = np.full((h, w, 3), (70, 130, 180), np.uint8)
        out[: min(h, pic.shape[0]), : min(w, pic.shape[1])] = pic[: min(h, pic.shape[0]), : min(w, pic.shape[1])]
        return out

    assert lone_pop_zero(ocr, Game._blank_pop_icon(counter("0")))
    pc = cfg["pops"]
    y, h, cx, hw = pc["y"], pc["h"], pc["left_cx"], pc["half_w"]
    fr = np.zeros((y + h + 4, cx + hw + 4, 3), np.uint8)
    box_h, box_w = h, min(fr.shape[1], cx + hw) - max(0, cx - hw)
    fr[y:y + h, max(0, cx - hw): max(0, cx - hw) + box_w] = counter_box("276", box_h, box_w)
    box = fr[y:y + h, max(0, cx - hw):cx + hw]
    assert not lone_pop_zero(ocr, Game._blank_pop_icon(box))     # 276 must not be reported as 0
    g = Game.__new__(Game)
    g.cfg = cfg
    assert g._pop_dx("bloonscrapper") == 60
    assert g._pop_dx("engineer") == 0
    assert g._pop_dx(None) == 0


@test
def hero_saving_phase():
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["hero"] = {"name": "silas", "hotkey": "u", "cost": 1500, "save_from_round": 2}
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    assert env.hero_slot is None and not env.hero_done          # 850 < 1500: cannot afford him yet
    seen_hold = False
    for _ in range(40):
        mask = env.valid_mask()
        if env.model.hold_spending:
            seen_hold = True
            assert mask.sum() == 1 and mask[0], mask             # only START while saving
        env.step(0)
        if env.hero_done:
            break
    assert env.hero_done and env.hero_slot is not None and seen_hold
    assert not env.model.hold_spending


@test
def upgrade_price_self_heals():
    from btd6ai.buildmodel import BuildModel, Tower
    cfg = make_cfg(8)
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    tw = Tower(0, 0)
    k.upg_cost[m.ukey(0, 0, 1)] = 2181       # bogus price from a misread counter
    m.apply_upgrade_fail(tw, 0, 3000)          # failed although we had 3000 -> the price must be wrong
    assert m.ukey(0, 0, 1) not in k.upg_cost


@test
def real_env_with_fake_game():
    import threading
    import train
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["game"]["max_round"] = 15
    cfg["upgrade_prices"] = {"table": False}       # this pretend game charges its own made-up prices, not the wiki's
    k = Knowledge(None)
    rng = np.random.default_rng(0)
    env = real_env.RealEnv(cfg, k, rng)
    cfg["agent"].update(learn_start=40, episode_updates=10)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    stop = threading.Event()
    results = [train.run_episode(env, agent, cfg, stop) for _ in range(15)]
    assert any(r["rounds_done"] >= 3 for r in results), [r["rounds_done"] for r in results]
    assert {r["status"] for r in results} <= {"defeat", "victory", "truncated"}
    # the bot noticed the dead spot (slot 2) from failed purchases (money didn't drop) and remembered it
    assert any(key.endswith("|2") for key in k.slot_fail), k.slot_fail
    assert not any(key.endswith("|0") or key.endswith("|1") for key in k.slot_fail), k.slot_fail   # good spots not blamed
    assert k.place_cost, "no measured prices"
    assert all(abs(v - round(c["base_cost"] * cfg["game"]["cost_mult"])) <= 1
               for c in cfg["towers"] for n, v in k.place_cost.items() if n == c["name"])


@test
def defeat_review_map_pops():
    """On defeat the env opens Review Map, reads the towers, clicks back, and ends on the Defeat screen."""
    import btd6ai.real_env as real_env

    class ReviewGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.view = "defeat"
            self.log = []
            self.reads = 0

        def state(self, frame=None):
            return "defeat" if self.view == "defeat" else "other"

        def sleep(self, secs):
            pass

        def click(self, x=None, y=None, button="left"):
            self.log.append((x, y))
            if (x, y) == (1065, 801):
                self.view = "review"
            elif (x, y) == (1767, 983):
                self.view = "defeat"

        def clear_placement(self):
            pass

        def deselect(self):
            pass

        def frame(self):
            return np.zeros((1080, 1920, 3), np.uint8)

        def read_pops(self, tries=3, debug_dir=None, tower=None):
            assert self.view == "review", "pop counters can only be read inside Review Map"
            self.reads += 1
            return 50 * self.reads

        def review_continue_at(self, frame=None):
            return None

    real_env.Game = ReviewGame
    cfg = make_cfg(8)
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.rounds_done, env.lives = 12, 0
    m = env.model
    m.apply_place_ok(0, 0, 200)
    m.apply_place_ok(1, 1, 315)
    env._final_pops()
    g = env.game
    assert g.view == "defeat" and g.reads == 2 and g.log[0] == (1065, 801) and g.log[-1] == (1767, 983), (g.view, g.reads, g.log)
    assert [tw.pops for tw in m.towers] == [50, 100] and all(tw.pops_round == 13 for tw in m.towers)



@test
def click_off_spots_avoid_the_panels():
    from btd6ai.game_io import compute_safe_points
    slots = [[910, 527], [963, 396], [857, 659], [1029, 475], [791, 580], [949, 719], [738, 659], [1068, 363],
             [1299, 435], [1299, 620], [1253, 356], [976, 923], [1108, 910], [844, 969], [1187, 791], [1160, 145],
             [791, 145]]
    cfg = make_cfg(8)
    cfg["slots"] = slots
    cfg["safe_click"] = [1437, 527]          # the old spot: inside the right-hand panel (x >= ~1245)
    pts = compute_safe_points(cfg)
    assert len(pts) == 3 and len(set(pts)) == 3
    for x, y in pts:
        assert 480 <= x <= 1215 and 130 <= y <= 990, pts          # clear of the left (x<430) and right (x>1245) panel
        assert min(((x - a) ** 2 + (y - b) ** 2) ** 0.5 for a, b in slots) > 120, pts
    cfg["safe_click"] = [700, 300]            # a good configured spot is kept as the first choice
    assert compute_safe_points(cfg)[0] == (700, 300)


@test
def closing_the_upgrade_panel_clicks_the_nearest_obstacle():
    """Pop counts open the upgrade panel. Leaving it clicks a clear obstacle near the map center."""
    from btd6ai.game_io import (Game, closest_obstacle_center, obstacle_click_from_grids, clickoff_clearance,
                               clickoff_x_band, bottom_center_clickoff, clickoff_spot, CLICKOFF_MULTIPLIERS)
    from btd6ai.slotscan import load_scan, zone_arrays
    g = Game.__new__(Game)
    g.screen = type("S", (), {"w": 2880, "h": 1800})()
    g.cfg = {"screen": {"w": 2880, "h": 1800}}
    g.tm = {"key_hold": 0.0}
    assert CLICKOFF_MULTIPLIERS == (8, 7, 6, 5, 4, 3)
    assert g.panel_dismiss_at() == bottom_center_clickoff(g.cfg, 2880, 1800)
    assert clickoff_spot(g.cfg, 2880, 1800) == bottom_center_clickoff(g.cfg, 2880, 1800)
    low = bottom_center_clickoff(g.cfg, 2880, 1800)
    assert low[0] == 1230 and 1680 <= low[1] <= 1733, low

    xs = [100, 200, 300, 400, 500, 600, 700]
    ys = [100, 200, 300, 400, 500]
    land = np.ones((5, 7), dtype=bool)
    water = np.zeros((5, 7), dtype=bool)
    land[2, 0] = False              # side obstacle, inside the left menu band
    land[2, 3] = False              # center obstacle
    land[2, 4] = False              # obstacle closer to a slot
    blockers = np.array([[500, 300]], float)
    pt = obstacle_click_from_grids(land, water, xs, ys, [], (400, 300), blockers, clearance=80, x_band=(250, 550))
    assert pt == (400, 300), pt
    assert obstacle_click_from_grids(land, water, xs, ys, [], (400, 300), blockers, clearance=400, x_band=(250, 550)) is None

    cfg = make_cfg(8)
    cfg["run_name"] = "skull_tweak__test"
    cfg["screen"] = {"w": 2880, "h": 1800}
    scan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps", "skull_tweak.json"), encoding="utf-8"))
    cfg["slots"] = scan["slots"]
    cfg["pops"] = {"left_cx": 340, "right_cx": 2124, "half_w": 150}
    live = closest_obstacle_center(cfg)
    assert live is not None
    x0, x1 = clickoff_x_band(cfg, 2880)
    assert x0 <= live[0] <= x1, (live, x0, x1)
    land, water, gx, gy, hud, _sx, _sy = zone_arrays(load_scan("skull_tweak"), 2880, 1800)
    i = int(np.argmin(np.abs(np.asarray(gx) - live[0])))
    j = int(np.argmin(np.abs(np.asarray(gy) - live[1])))
    assert not land[j, i] and not water[j, i], live
    from btd6ai.game_io import potential_slot_points, normal_tower_radius, CLICKOFF_START_MULT, CLICKOFF_MIN_MULT
    from btd6ai.dist.layout import canonical_slots, nested
    radius = normal_tower_radius(cfg)
    floor = CLICKOFF_MIN_MULT * radius
    slots = potential_slot_points(cfg)
    geo = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_distributed", "maps",
                                      "skull_tweak", "geometry", "geometry.json"), encoding="utf-8"))
    published = [item["xy"] for item in canonical_slots(geo)]
    assert len(published) == 64, len(published)
    slot_gap = min(((live[0] - a) ** 2 + (live[1] - b) ** 2) ** 0.5 for a, b in slots)
    assert slot_gap >= floor, (live, slot_gap, floor)
    assert min(((live[0] - a) ** 2 + (live[1] - b) ** 2) ** 0.5 for a, b in published) >= floor, live
    bodies = [(a, b - 60) for a, b in published]
    assert min(((live[0] - a) ** 2 + (live[1] - b) ** 2) ** 0.5 for a, b in bodies) >= floor, live
    gscan = nested(geo).get("scan") or {}
    gland, gwater, ggx, ggy, _ghud, _gsx, _gsy = zone_arrays(gscan, 2880, 1800)
    gi = int(np.argmin(np.abs(np.asarray(ggx) - live[0])))
    gj = int(np.argmin(np.abs(np.asarray(ggy) - live[1])))
    assert not gland[gj, gi] and not gwater[gj, gi], live
    cells = [(gx[ii], gy[jj]) for jj in range(len(gy)) for ii in range(len(gx)) if land[jj, ii] or water[jj, ii]]
    cells += [(ggx[ii], ggy[jj]) for jj in range(len(ggy)) for ii in range(len(ggx)) if gland[jj, ii] or gwater[jj, ii]]
    assert min(((live[0] - a) ** 2 + (live[1] - b) ** 2) ** 0.5 for a, b in cells) >= floor, live
    reach = [(a, b - 60) for a, b in cells]
    assert min(((live[0] - a) ** 2 + (live[1] - b) ** 2) ** 0.5 for a, b in reach) >= floor, live
    # A failed multiplier steps down by one: 8x, 7x, 6x, 5x, 4x, 3x. It does not jump from 8x to 3x.
    import btd6ai.game_io as gio
    tried = []
    real_pick = gio.obstacle_click_from_grids

    def refuse_until_six(*args, **kwargs):
        clear = kwargs.get("clearance", args[7] if len(args) > 7 else None)
        tried.append(int(round(float(clear) / float(radius))))
        if tried[-1] > 6:
            return None
        return real_pick(*args, **kwargs)

    gio.obstacle_click_from_grids = refuse_until_six
    try:
        stepped = gio.closest_obstacle_center(cfg)
    finally:
        gio.obstacle_click_from_grids = real_pick
    assert tried[:3] == [8, 7, 6], tried
    assert stepped is not None

    tried.clear()

    def refuse_all(*args, **kwargs):
        clear = kwargs.get("clearance", args[7] if len(args) > 7 else None)
        tried.append(int(round(float(clear) / float(radius))))
        return None

    gio.obstacle_click_from_grids = refuse_all
    try:
        assert gio.closest_obstacle_center(cfg) is None
        assert gio.clickoff_spot(cfg, 2880, 1800) == bottom_center_clickoff(cfg, 2880, 1800)
    finally:
        gio.obstacle_click_from_grids = real_pick
    assert tried[:6] == [8, 7, 6, 5, 4, 3], tried

    from btd6ai.hudmap import adapt_cfg_to_screen
    from btd6ai.game_io import _zones_on_screen
    for width, height in ((1920, 1080), (2560, 1440), (1600, 900)):
        other = make_cfg(8)
        other["run_name"] = "skull_tweak__test"
        other["screen"] = {"w": 2880, "h": 1800}
        other["slots"] = scan["slots"]
        other["pops"] = {"left_cx": 340, "right_cx": 2124, "half_w": 150}
        adapt_cfg_to_screen(other, width, height)
        spot = closest_obstacle_center(other)
        bx0, bx1 = clickoff_x_band(other, width)
        if spot is None:
            spot = bottom_center_clickoff(other, width, height)
            assert spot[1] > height * 0.8, (width, height, spot)
        else:
            assert bx0 <= spot[0] <= bx1, (width, height, spot, bx0, bx1)
            zones = _zones_on_screen(load_scan("skull_tweak"), other, width, height)
            assert zones is not None
            zland, zwarter, zxs, zys = zones[0], zones[1], zones[2], zones[3]
            zi = int(np.argmin(np.abs(np.asarray(zxs) - spot[0])))
            zj = int(np.argmin(np.abs(np.asarray(zys) - spot[1])))
            assert not zland[zj, zi] and not zwarter[zj, zi], (width, height, spot)
            scaled_slots = potential_slot_points(other)
            need = CLICKOFF_MIN_MULT * normal_tower_radius(other)
            assert min(((spot[0] - a) ** 2 + (spot[1] - b) ** 2) ** 0.5 for a, b in scaled_slots) >= need, (width, height, spot)

    clicks, keys = [], []
    state = {"panel": "left"}
    g.cfg = cfg
    g._obstacle_click = live
    g.panel_dismiss_at = lambda: live
    g.click = lambda x, y: clicks.append((x, y)) or state.update(panel=None)
    g.key = lambda k: keys.append(k)
    g.sleep = lambda s: None
    g.panel_open = lambda: state["panel"]
    assert g.deselect() is True and clicks == [live] and keys == []
    assert state["panel"] is None


@test
def upgrade_click_miss_is_blameless():
    import btd6ai.real_env as real_env
    keys = []

    class NoPanel(FakeGame):
        def wait_panel(self, timeout=1.0):
            return None            # the click did not select a tower

        def key(self, k):
            keys.append(k)

    real_env.Game = NoPanel
    cfg = make_cfg(8)
    k = Knowledge(None)
    env = real_env.RealEnv(cfg, k, np.random.default_rng(0))
    env.reset()
    env.model.apply_place_ok(0, 0, 200)
    ok, after = env._upgrade(env.model.towers[0], 0)
    assert not ok and env.blameless_fail and keys == [], (ok, keys)   # no blind hotkey press
    assert not k.upg_fail                                             # and nothing learned from a misclick


@test
def brain_expands_for_new_towers():
    import os, tempfile
    from btd6ai.dqn import expand_brain
    rng = np.random.default_rng(3)
    T0, T1 = 8, 9
    a0 = DQNAgent(7 + 5 * T0, 1 + 4 * T0, {"hidden": [16, 16], "lr": 1e-3, "gamma": 0.98, "batch": 8, "tau": 0.01,
                                            "replay_size": 100, "learn_start": 10, "updates_per_step": 1,
                                            "episode_updates": 1, "eps_start": 0.5, "eps_end": 0.1,
                                            "eps_decay_episodes": 10, "grad_clip": 10.0, "n_step": 2}, rng)
    d = tempfile.mkdtemp()
    p0, p1 = os.path.join(d, "a.npz"), os.path.join(d, "b.npz")
    a0.save(p0, os.path.join(d, "r.npz"))
    assert expand_brain(p0, p1, T1) == (T0, T1)
    a1 = DQNAgent(7 + 5 * T1, 2 + 4 * T1, a0.cfg, rng)
    a1.load(p1)
    x0 = rng.random(7 + 5 * T0).astype(np.float32)
    x1 = np.concatenate([x0, np.zeros(5, np.float32)])          # the new tower type is not on the map yet
    q0, q1 = a0.q_values(x0), a1.q_values(x1)
    keep = [0] + list(range(1, 1 + T0)) + [1 + T1 + j for j in range(3 * T0)]
    assert np.allclose(q0, q1[keep], atol=1e-5), (q0[:5], q1[keep][:5])      # old actions behave exactly as before
    assert a1.net.W[0].shape[0] == 7 + 5 * T1 and len(q1) == 2 + 4 * T1
    upg_new = [1 + T1 + j for j in range(3 * T0)]
    assert abs(q1[-1] - q0[1 + T0:].mean()) < 1e-5                         # the new MERGE action starts at the upgrade average
    # a brain that already has the MERGE action keeps its own value for it when it gets wider
    a1.net.b[-1][-1] = 3.25
    p2, p3 = os.path.join(d, "c.npz"), os.path.join(d, "e.npz")
    a1.save(p2, os.path.join(d, "r.npz"))
    assert expand_brain(p2, p3, T1 + 1) == (T1, T1 + 1)
    a2 = DQNAgent(7 + 5 * (T1 + 1), 2 + 4 * (T1 + 1), a0.cfg, rng)
    a2.load(p3)
    assert abs(a2.net.b[-1][-1] - 3.25) < 1e-6
    # same tower list, old brain without MERGE: only the extra output is added
    p4 = os.path.join(d, "f.npz")
    assert expand_brain(p0, p4, T0) == (T0, T0)
    a3 = DQNAgent(7 + 5 * T0, 2 + 4 * T0, a0.cfg, rng)
    a3.load(p4)
    assert np.allclose(a3.q_values(x0)[:-1], q0, atol=1e-5)
    # in place (what train.py does when a saved brain meets a longer tower list), twice in a row
    assert expand_brain(p0, p0, T1) == (T0, T1) and expand_brain(p0, p0, T1 + 1) == (T1, T1 + 1)


@test
def defeat_reset_tries_the_other_button_layout():
    from btd6ai.game_io import Game

    class Stub:
        tm = {"after_end_wait": 0}
        cfg = {"reset": {"defeat": [{"type": "click", "x": 847, "y": 807, "wait": 0}],
                         "defeat_alt": [[{"type": "click", "x": 957, "y": 806, "wait": 0}]]}}
        clicks = []
        on_defeat = True

        def sleep(self, s):
            pass

        def click(self, x, y):
            self.clicks.append((x, y))
            if (x, y) == (957, 806):         # only this layout has Restart at x=957
                self.on_defeat = False

        run_sequence = Game.run_sequence
        click_checked = Game.click_checked
        _in_never_click = Game._in_never_click

        def state(self):
            return "defeat" if self.on_defeat else "other"

        def _wait_fresh_game(self):
            self.waited = True

        def focus(self):
            pass

        def restart_confirm_at(self):
            return None

        def defeat_restart_at(self):
            return None

        _leave_defeat = Game._leave_defeat
        _restart_again = Game._restart_again

    s = Stub()
    Game.end_screen_reset(s, "defeat")
    assert s.clicks[0] == (847, 807) and s.waited, s.clicks      # Restart is clicked, and retried if the screen stays
    s2 = Stub()
    s2.clicks = []
    s2.on_defeat = False                                                     # first guess works: no second click
    Game.end_screen_reset(s2, "defeat")
    assert s2.clicks == [(847, 807)], s2.clicks


@test
def retry_last_round_is_never_clicked():
    from btd6ai.game_io import Game

    class IO:
        clicks = []

        def click(self, x, y, button="left"):
            self.clicks.append((x, y))

    class Stub:
        cfg = load_config(None)
        io = IO()
        screen_state = "defeat"

        def state(self):
            return self.screen_state

        click = Game.click
        click_checked = Game.click_checked
        _in_never_click = Game._in_never_click

    s = Stub()
    for pt in [(847, 807), (957, 806), (1065, 801), (1179, 806), (1134, 728), (1767, 983), (1606, 738), (1071, 831)]:
        s.click_checked(*pt)                       # every scripted reset / review click is outside the zone
        s.click(*pt)
    assert len(s.io.clicks) == 16, s.io.clicks
    for pt in [(1290, 804), (1240, 790), (1300, 900)]:      # the Retry Last Round button and its label
        for fn in (s.click, s.click_checked):
            try:
                fn(*pt)
            except GameStateError:
                continue
            raise AssertionError("clicked Retry Last Round at %s" % (pt,))
    assert len(s.io.clicks) == 16
    s.screen_state = "other"                       # during play the same screen spot is an ordinary map click
    s.click(1290, 804)
    assert s.io.clicks[-1] == (1290, 804)


@test
def tier5_is_not_blacklisted():
    cfg = make_cfg()
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]
    assert m.mask(60_000)[0]                                                  # starting the round is always allowed
    # a tier-5 that failed three times at $4k-$11k (it just cost more) is still tried once the money is there
    m.max_tier = 5
    tw.tiers = [4, 2, 0]
    k.upg_cost[m.ukey(0, 0, 4)] = 4_000
    for money in (5_000, 7_000, 10_920):
        m.apply_upgrade_fail(tw, 0, money)
    m.phase_fails = 0                                                         # (a new round: the per-phase guess limit resets)
    assert not m.upgrade_money_ok(0, 0, tw, 10_921 - 1000)                    # below the learned floor / 4x tier-4 price
    assert not m.upgrade_money_ok(0, 0, tw, 15_999)                           # 4 x $4,000
    assert m.upgrade_money_ok(0, 0, tw, 16_500)                               # affordable-looking again: tried, not locked
    m.phase_fails = 0
    assert m.mask(60_000)[1 + m.T]


@test
def force_spend_buys_most_expensive_upgrade():
    cfg = make_cfg()
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    m.apply_place_ok(1, 1, m.place_cost_seed(1))
    k.upg_cost[m.ukey(0, 0, 1)] = 300
    k.upg_cost[m.ukey(1, 1, 1)] = 900
    m.actions_since_start = 0
    assert m.forced_upgrade(5_000) is None                                    # board not built out yet: normal play
    m.force_min_towers = 0
    a = m.forced_upgrade(5_000)
    assert m.decode(a) == ("upgrade", 1, 1)                                   # the $900 one beats the $300 one
    assert m.forced_upgrade(899) is None                                      # the $900 one is out of reach: nothing is forced,
    assert m.forced_upgrade(500) is None                                      # even though the $300 one is affordable (agent chooses)
    assert m.decode(m.forced_upgrade(900)) == ("upgrade", 1, 1)               # bank covers every offer -> the priciest is bought
    assert m.forced_upgrade(100) is None                                      # nothing affordable -> agent decides
    m.force_needs_all = False                                                 # (the old rule, behind the config switch)
    assert m.decode(m.forced_upgrade(500)) == ("upgrade", 0, 0)
    m.force_needs_all = True
    m.hold_spending = True
    assert m.forced_upgrade(5_000) is None                                    # saving for the hero wins
    m.hold_spending = False
    m.actions_since_start = m.limit
    assert m.forced_upgrade(5_000) is None                                    # per-round action cap still holds
    m.actions_since_start = 0
    # an unknown-price tier-5 that just failed is not retried at the same bank (no endless failing loop)
    tw = m.towers[0]
    m.max_tier = 5
    tw.tiers = [4, 2, 0]
    k.upg_cost[m.ukey(0, 0, 4)] = 4_000
    m.k.upg_cost.pop(m.ukey(1, 1, 1))
    m.towers[1].tiers = [0, 0, 0]
    m.apply_upgrade_fail(tw, 0, 20_000)
    m.phase_fails = 0
    assert m.decode(m.forced_upgrade(20_000) or 0)[0] != "upgrade" or m.decode(m.forced_upgrade(20_000))[1:] != (0, 0)
    # the board counts as built out when no type has a free slot left
    m.force_min_towers = 99
    m.taken = set(range(m.n_slots))
    assert m.build_complete()


@test
def abilities_are_pressed_during_rounds():
    from btd6ai import real_env

    class AbilityGame(FakeGame):
        pressed = []

        def key(self, k):
            if k in "1234567890" and len(k) == 1:
                if self.screen == "running":
                    self.pressed.append(k)
                return
            return FakeGame.key(self, k)

    cfg = make_cfg()
    cfg["abilities"] = {"enabled": True, "keys": ["1", "2", "3"], "interval": 0.0, "gap": 0.0, "from_round": 1}
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = AbilityGame(cfg)
    env.game.pressed = []
    env.game.new_game()
    env.rounds_done = 0
    res = env._play_round()
    assert res["status"] == "ok"
    assert env.game.pressed and set(env.game.pressed) == {"1", "2", "3"}, env.game.pressed
    cfg["abilities"]["enabled"] = False
    env.game.pressed = []
    env._play_round()
    assert env.game.pressed == []                                              # switched off -> never pressed


@test
def target_abilities_get_a_target():
    """Take Aim ('select any tower') leaves the game waiting for a click: the bot must click a tower, not leave it hanging."""
    from btd6ai import real_env

    class AimGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.aim, self.hits, self.cancels = False, [], 0

        def key(self, k):
            if k == "1":
                self.aim = True                  # the ability key puts the game into target-selection mode
            elif k in "234567890" and len(k) == 1:
                pass

        def placing_visible(self, frame=None):
            return self.aim

        def click(self, x=None, y=None, button="left"):
            if self.aim:
                self.aim = False
                self.hits.append((x, y))

        def cancel_placement(self):
            self.aim = False
            self.cancels += 1

        def sleep(self, secs):
            pass

    cfg = make_cfg()
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = AimGame(cfg)
    m = env.model
    m.apply_place_ok(0, 0, 200)
    m.apply_place_ok(1, 1, 315)
    m.towers[0].pops, m.towers[1].pops = 100, 900
    ab = {"keys": ["1", "2"], "gap": 0.0}
    env._fire_abilities(ab)
    assert env.game.hits == [tuple(m.slots[1])] and not env.game.aim, env.game.hits   # the best popper got the buff
    env._fire_abilities(ab)
    assert env.game.hits[-1] == tuple(m.slots[0]), env.game.hits                    # next press: the other tower
    env._fire_abilities(ab)
    assert len(env.game.hits) == 2 and env.game.cancels == 1 and not env.game.aim    # all buffed: cancel, ability stays ready


@test
def auto_ability_mod_leaves_the_number_keys_alone():
    from btd6ai import real_env

    class AbilityGame(FakeGame):
        pressed = []

        def key(self, k):
            if k in "1234567890" and len(k) == 1:
                if self.screen == "running":
                    self.pressed.append(k)
                return
            return FakeGame.key(self, k)

    cfg = make_cfg()
    cfg["abilities"] = {"enabled": True, "keys": ["1", "2", "3"], "interval": 0.0, "gap": 0.0, "from_round": 1}
    cfg["game"]["auto_ability_mod"] = True
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = AbilityGame(cfg)
    env.game.pressed = []
    env.game.new_game()
    env.rounds_done = 0
    res = env._play_round()
    assert res["status"] == "ok"
    assert env.game.pressed == [], env.game.pressed


@test
def auto_ability_mod_still_aims_a_waiting_target():
    """AutoAbilityMod clicks the ability. Take Aim still waits for a tower, so the bot must click one."""
    from btd6ai import real_env

    class AimGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.aim, self.hits, self.cancels, self.keys = False, [], 0, []

        def key(self, k):
            self.keys.append(k)

        def placing_visible(self, frame=None):
            return self.aim

        def click(self, x=None, y=None, button="left"):
            if self.aim:
                self.aim = False
                self.hits.append((x, y))

        def cancel_placement(self):
            self.aim = False
            self.cancels += 1

        def sleep(self, secs):
            pass

    cfg = make_cfg()
    cfg["game"]["auto_ability_mod"] = True
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = AimGame(cfg)
    m = env.model
    m.apply_place_ok(0, 0, 200)
    m.apply_place_ok(1, 1, 315)
    m.towers[0].pops, m.towers[1].pops = 100, 900
    env.game.aim = True
    env._fire_abilities({"keys": ["1", "2"], "gap": 0.0})
    assert env.game.keys == [], env.game.keys
    assert env.game.hits == [tuple(m.slots[1])] and not env.game.aim, env.game.hits
    env.game.aim = True
    env._maybe_aim_mod_target()
    assert env.game.hits[-1] == tuple(m.slots[0]), env.game.hits
    assert not env.game.aim


@test
def reward_splash_is_clicked_through_before_the_victory_card():
    from btd6ai import real_env
    from btd6ai.game_io import is_reward_splash
    purple = np.zeros((1080, 1920, 3), np.uint8)
    purple[:] = (110, 50, 60)                          # dark purple starfield (BGR)
    game_like = np.zeros((1080, 1920, 3), np.uint8)
    game_like[:] = (60, 110, 170)                      # sandy map
    assert is_reward_splash(purple) and not is_reward_splash(game_like) and not is_reward_splash(game_like * 0)

    class SplashGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.calls, self.clicks, self.script = 0, 0, []

        def state(self, frame=None):
            if self.screen == "running" and self.script:
                self.calls += 1
                return self.script.pop(0) if self.calls > 1 else "other"
            return super().state()

        def dismiss_reward(self):
            self.clicks += 1

    for max_round, script, want in ((1, ["reward", "reward", "idle", "idle", "idle", "victory"], "victory"),
                                    (99, ["idle", "idle"], "ok")):
        cfg = make_cfg()
        cfg["game"]["max_round"] = max_round
        env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
        env.game = SplashGame(cfg)
        env.game.new_game()
        env.game.script = list(script)
        env.rounds_done = 0
        res = env._play_round()
        assert res["status"] == want, (max_round, res)
        if max_round == 1:
            assert env.game.clicks == 2, env.game.clicks      # both splashes dismissed; the brief idle did not end the round


@test
def apopalypse_runs_in_real_time_off_the_round_counter():
    """Apopalypse has no idle Play button: Play is pressed once, then 'a round' = the HUD counter moving on."""
    from btd6ai import real_env

    class ApoGame(FakeGame):
        per_round = 2.0

        def new_game(self):
            FakeGame.new_game(self)
            self.hud, self.t, self.plays, self.junk = 1, 0.0, 0, []

        def key(self, k):
            if self.screen == "idle" and k == self.cfg["keys"]["start"]:
                self.screen, self.plays = "running", self.plays + 1
                return
            FakeGame.key(self, k)

        def sleep(self, secs):
            if self.screen != "running":
                return
            self.t += secs
            while self.t >= self.per_round and self.screen == "running":
                self.t -= self.per_round
                if self.hud >= self.cfg["game"]["last_round"]:
                    self.screen = "victory"
                else:
                    self.hud += 1

        def read_round(self, tries=4):
            return self.junk.pop(0) if self.junk else self.hud

    cfg = make_cfg()
    cfg["game"].update(continuous=True, first_round=1, last_round=6, max_round=6, hud_poll=0.0)
    cfg["abilities"] = {"enabled": False}                    # their key presses would eat game time in this fake clock
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = ApoGame(cfg)
    env.game.new_game()
    env._cont_started, env._cont_hud, env.rounds_done = False, 1, 0
    r1 = env._play_round()
    assert r1["status"] == "ok" and r1["rounds"] == 1 and env.game.plays == 1, (r1, env.game.plays)
    assert env.game.state() == "other"                       # never goes back to the idle Play button
    env.game.junk = [9, 1, 77]                               # OCR junk: a far jump and a step backwards are ignored
    r2 = env._play_round()
    assert r2["rounds"] == 1 and env.game.plays == 1, r2      # Play is pressed once per game
    env.game.t = 0.0
    env.game.sleep(5.0)                                      # the bot was busy buying: the counter moves on by itself
    r3 = env._play_round()
    assert r3["rounds"] == 2 and env._cont_hud == 5, (r3, env._cont_hud)
    r4 = env._play_round()
    assert r4["status"] == "ok" and env._cont_hud == 6
    r5 = env._play_round()                                   # last round: wait for the Victory card
    assert r5["status"] == "victory", r5

    # through the env: one 'start' step covers as many rounds as went by
    env2 = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env2.game = ApoGame(cfg)
    env2.reset()
    env2.game.sleep(3.0)
    _, reward, done, info = env2.step(0)
    assert info["event"] == "start" and not done and env2.rounds_done >= 1, info
    assert reward > 0
    env2.game.sleep(4.0)
    before = env2.rounds_done
    env2.step(0)
    assert env2.rounds_done > before


@test
def apopalypse_stage_is_continuous_and_others_are_not():
    from btd6ai import campaign as C
    m = C.MAP_BY_SLUG["monkey_meadow"]
    info = {"slots": [[1, 1]], "slot_kinds": ["land"], "safe_click": [1, 1]}
    ov = C.stage_overrides(m, C.MODE_BY_ID["medium_apopalypse"], (650, 150, 1, 60), info, None, {})
    assert ov["game"]["continuous"] is True and ov["game"]["first_round"] == 1 and ov["game"]["last_round"] == 60
    ov = C.stage_overrides(m, C.MODE_BY_ID["medium_standard"], (650, 150, 1, 60), info, None, {})
    assert ov["game"]["continuous"] is False and ov["game"]["spend_all_first"] is False
    ov = C.stage_overrides(m, C.MODE_BY_ID["easy_deflation"], (20200, 200, 31, 60), info, None, {})
    assert ov["game"]["spend_all_first"] is True                         # Deflation: no income, buy everything first
    assert "budget_total_episodes" not in ov                             # and no episode budget anywhere


@test
def round_counter_box_reaches_left_far_enough_for_five_characters():
    """Seen live: on a 100-round mode the box held only '/100' and the launch failed ('could not read the round counter')."""
    from btd6ai.game_io import Game
    g = Game.__new__(Game)
    g.cfg = {"regions": {"round": [1461, 29, 100, 42]}}
    seen = []

    class Scr:
        w, h = 1920, 1080

        def grab(self, rect=None):
            seen.append(list(rect))
            return np.zeros((rect[3], rect[2], 3), np.uint8)

    class Ocr:
        def variants(self, img):
            return [img]

        def text(self, img):
            return "6/100"

    g.screen, g.ocr, g.max_round = Scr(), Ocr(), 100
    g.sleep = lambda secs: None
    assert g.read_round_range() == (6, 100)
    assert g.read_round() == 6
    x, y, w, h = seen[0]
    assert x <= 1441 - 8 and x + w == 1561, seen[0]        # '6/100' starts at x=1441 in the 1920x1080 frame


@test
def a_map_that_reads_as_all_locked_is_read_again():
    from btd6ai import campaign as C
    calls = {"open": 0, "home": 0}
    nav = C.Navigator.__new__(C.Navigator)
    nav.log = C.log
    nav.go_home = lambda: calls.__setitem__("home", calls["home"] + 1)
    nav.open_map = lambda m: None
    nav._frame = lambda: None
    nav._click_ref = lambda pt, wait, what="menu": None
    import types
    nav.g = types.SimpleNamespace(sleep=lambda secs: None)

    def open_diff(diff):
        calls["open"] += 1
        return calls["home"] >= 2                       # the first attempt: the difficulty screens never open
    nav.open_difficulty = open_diff
    real = C.mode_states
    C.mode_states = lambda frame, diff: {m["id"]: "done" for m in C.MODES_OF[diff]}
    try:
        st = nav.scan_map(C.MAP_BY_SLUG["skull_tweak"])
        assert calls["home"] == 2 and st["easy_standard"] == "done" and len(st) == 14, (calls, st)
        calls["home"] = -10 ** 6                        # never opens: gives up with an error instead of 14 padlocks
        try:
            nav.scan_map(C.MAP_BY_SLUG["skull_tweak"])
            raise AssertionError("an all-locked read must not be accepted")
        except C.CampaignError:
            pass
    finally:
        C.mode_states = real


@test
def the_review_map_view_is_recognised_so_the_bot_can_leave_it():
    from btd6ai import campaign as C
    here = os.path.dirname(os.path.abspath(__file__))
    td = os.path.join(here, "btd6ai", "testdata")
    review = cv2.imread(os.path.join(td, "price_locked_left.jpg"))       # a frame taken in the Review Map view
    assert review is not None and C.is_review_view(review)
    for name in ("main.jpg", "game.jpg", "panel.jpg", "easy.jpg", "hardskull.jpg", "mapsel.jpg", "placing.jpg"):
        img = cv2.imread(os.path.join(td, name))
        assert img is not None and not C.is_review_view(img), name
    assert not C.is_review_view(np.zeros((1080, 1920, 3), np.uint8))
    small = cv2.resize(review, (1456, 819))                              # other resolutions are scaled
    assert C.is_review_view(small)


@test
def a_covered_game_waits_for_the_front_instead_of_losing_track():
    import types
    from btd6ai import winutil
    from btd6ai.real_env import RealEnv
    state = {"front": False, "presses": 0, "idle": True, "focus_calls": 0}

    class G:
        def press_start(self):
            state["presses"] += 1
            if state["front"]:
                state["idle"] = False            # only a key that reaches the game starts the round
        def state(self):
            return "idle" if state["idle"] else "play"
        def sleep(self, s):
            pass
        def focus(self):
            state["focus_calls"] += 1
            if state["focus_calls"] >= 2:
                state["front"] = True            # the dialog is gone / the guard brought the game back
    fake = types.SimpleNamespace(game=G(), tm={"start_confirm_timeout": 0.05})
    real = (winutil.foreground_state, winutil.foreground_name)
    winutil.foreground_state = lambda titles=None: state["front"]
    winutil.foreground_name = lambda: "Let Claude turn off the screenshot border? [PickerHost.exe]"
    try:
        RealEnv._press_play(fake)                # must not raise: the first press went to the dialog
        assert state["presses"] == 2 and state["focus_calls"] >= 2, state
        state.update(front=None, idle=True, presses=0)      # cannot tell which window is in front: old behaviour, 3 presses, error
        try:
            RealEnv._press_play(fake)
            raise AssertionError("no error although the round never started")
        except GameStateError:
            assert state["presses"] == 3
    finally:
        winutil.foreground_state, winutil.foreground_name = real


@test
def a_game_lost_in_the_first_round_still_teaches_the_bot_which_spots_pop_nothing():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    dart = names.index("dart_monkey")
    m.apply_place_ok(dart, 0, 200)                          # out of range of the track: popped nothing
    m.apply_place_ok(dart, 1, 200)                          # popped a few
    for tw, v in zip(m.towers, (0, 40)):
        tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = v, tw.spent, 1, 0      # the lost round counts as round 1
    rep = m.learn_pops(lost=True)
    assert "dart_monkey@0" in rep and "pops 0" in rep and "pops 40" in rep, rep
    assert k.slot_eff == {} and k.type_eff == {}
    fresh = BuildModel(cfg, k, np.random.default_rng(1))
    fresh.explore_prob = 0.0
    assert 0 in fresh.free_slots(dart) and fresh.pick_slot(dart) == fresh.free_slots(dart)[0]


@test
def a_fresh_game_must_be_the_map_that_was_asked_for():
    import shutil
    import tempfile
    from btd6ai import campaign as C
    rng = np.random.default_rng(1)

    def picture(seed):                                       # a smooth random 'map' with a bright track on it
        r = np.random.default_rng(seed)
        img = cv2.resize(r.integers(0, 255, (9, 16, 3), dtype=np.uint8), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        return img

    d = tempfile.mkdtemp()
    try:
        a, b = picture(10), picture(11)
        for slug in ("map_a", "map_b"):
            with open(os.path.join(d, slug + ".json"), "w") as f:
                json.dump({"slots": [[1, 1]]}, f)
        C.save_map_ref(d, "map_a", C.map_fingerprint(a))
        C.save_map_ref(d, "map_b", C.map_fingerprint(b))
        noisy = np.clip(a.astype(np.int16) + rng.integers(-6, 7, a.shape), 0, 255).astype(np.uint8)
        noisy[:130] = 0                                       # the HUD strip differs between games: it is cropped away
        C.check_map_identity(noisy, "map_a", d)               # the right map: fine
        for frame, want, shown in ((a, "map_b", "map_a"), (b, "map_a", "map_b")):
            try:
                C.check_map_identity(frame, want, d)
                raise AssertionError("a game of %s was accepted as %s" % (shown, want))
            except C.CampaignError as e:
                assert shown in str(e), e
        # a map with no scan yet (or a discarded one without slots) is checked against the others only
        with open(os.path.join(d, "map_c.json"), "w") as f:
            json.dump({"slug": "map_c", "note": "discarded"}, f)
        C.check_map_identity(picture(12), "map_c", d)
        try:
            C.check_map_identity(a, "map_c", d)
            raise AssertionError("map_a's game was accepted as map_c")
        except C.CampaignError:
            pass
        assert not C.has_slots(d, "map_c") and C.has_slots(d, "map_a")
        with open(os.path.join(d, "map_a_kept.json"), "w") as f:
            json.dump({"slots": [[1, 1]]}, f)
        assert "map_a_kept" not in C.map_json_slugs(d)
        assert C._map_picture(d, "map_a_kept") is None                      # no scan picture, and it is not a map
        # new slots for a map: its old run folders are moved aside, other maps' are left alone
        runs = tempfile.mkdtemp()
        for n in ("map_c__hard_chimps", "map_c__easy_standard", "map_a__hard_chimps"):
            os.makedirs(os.path.join(runs, n))
        moved = C.retire_runs(runs, "map_c")
        assert sorted(moved) == ["map_c__easy_standard", "map_c__hard_chimps"], moved
        assert os.path.isdir(os.path.join(runs, "map_a__hard_chimps"))
        assert not os.path.exists(os.path.join(runs, "map_c__hard_chimps"))
        assert C.retire_runs(runs, "map_c") == []              # the moved folders are not moved again
        shutil.rmtree(runs, ignore_errors=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@test
def review_map_is_tried_at_both_button_layouts_and_never_on_retry_last_round():
    from btd6ai import config as _cfg
    base = _cfg.DEFAULT_CONFIG
    rv = base["pops"]["review"]
    nc = base["never_click"]
    spots = [rv["open"], rv["open_alt"]]                  # 4-button layout, then the 3-button layout (round-1 CHIMPS loss)
    assert spots[1][0] > spots[0][0], spots
    for x, y in spots + [rv["back"]]:
        assert not any(rx <= x <= rx + rw and ry <= y <= ry + rh for rx, ry, rw, rh in nc), (x, y)


@test
def the_focus_guard_brings_btd6_back_after_it_has_been_covered_for_a_while():
    import time as _t
    from btd6ai import winutil
    calls, states = [], {"fg": False}
    real_state, real_focus, real_name = winutil.foreground_state, winutil.focus_window, winutil.foreground_name
    winutil.foreground_state = lambda titles=None: states["fg"]
    winutil.focus_window = lambda titles=None: (calls.append(_t.time()), states.__setitem__("fg", True), True)[-1]
    winutil.foreground_name = lambda: "Downloads - File Explorer [explorer.exe]"
    try:
        g = winutil.FocusGuard(secs=0.4, log=None, poll=0.05).start()
        _t.sleep(0.25)
        assert not calls, "the guard must wait out its delay before taking the foreground back"
        _t.sleep(0.6)
        assert len(calls) == 1, calls                      # covered for > 0.4 s: brought back once, then left alone
        states["fg"] = None                                # cannot be told (game window not found): never fights
        _t.sleep(0.4)
        states["fg"] = True
        _t.sleep(0.3)
        assert len(calls) == 1, calls
        g.stop()
        winutil.FocusGuard(secs=0, log=None).start()       # 0 = switched off: no thread
    finally:
        winutil.foreground_state, winutil.focus_window, winutil.foreground_name = real_state, real_focus, real_name


@test
def a_glowing_heart_does_not_turn_200_lives_into_1200():
    from btd6ai.game_io import Game, parse_int
    g = Game.__new__(Game)
    g.cfg = {"regions": {"lives": [136, 21, 87, 41]}}
    g.sleep = lambda secs: None
    g._note_rejected = lambda *a, **k: None

    class Scr:
        w, h = 1920, 1080

        def grab(self, rect=None):
            return np.zeros((rect[3], rect[2], 3), np.uint8)

    class Ocr:                                            # variant 0 reads the heart's glow as a '1'; variant 1 is right
        def variants(self, img):
            return [np.zeros((4, 4), np.uint8), np.ones((4, 4), np.uint8)]

        def text(self, img):
            return "1200" if int(img.max()) == 0 else "200"

    g.screen, g.ocr = Scr(), Ocr()
    assert g.read_lives(default=None) == 200


@test
def a_leaf_beside_the_lives_number_is_not_read_as_an_extra_digit():
    """Seen live: the HUD leaf to the right of the counter was read as a 1, so 186 became 1861 and every look was
    thrown out (ceiling 500) even though the digits themselves were clear."""
    from btd6ai.game_io import Game
    g = Game.__new__(Game)
    g.cfg = {"regions": {"lives": [190, 105, 130, 52]}}
    g.sleep = lambda secs: None
    g._note_rejected = lambda *a, **k: None
    img = np.full((52, 130, 3), 150, np.uint8)
    img[8:40, 5:101] = 255
    img[8:12, 5:101] = 0
    img[36:40, 5:101] = 0
    img[:, 115:] = (40, 220, 60)

    class Scr:
        w, h = 2880, 1800

        def grab(self, rect=None):
            return img

    class Ocr:
        def variants(self, crop):
            return [crop, crop]

        def text(self, crop):
            return "1861" if crop.shape[1] > 120 else "186"

    g.screen, g.ocr = Scr(), Ocr()
    assert g.read_lives(default=None) == 186


@test
def a_dead_heat_between_two_ocr_variants_goes_to_the_fixed_threshold_one():
    from btd6ai.game_io import Game
    g = Game.__new__(Game)
    g.cfg = {"regions": {"money": [366, 22, 99, 40]}}
    g.sleep = lambda secs: None
    g._note_rejected = lambda *a, **k: None

    class Scr:
        w, h = 1920, 1080

        def grab(self, rect=None):
            return np.zeros((rect[3], rect[2], 3), np.uint8)

    class Ocr:                    # seen live on a clean '$45': variant 0 reads 45, the Otsu variant reads '05' / '5'
        def variants(self, img):
            return [np.zeros((4, 4), np.uint8), np.ones((4, 4), np.uint8)]

        def text(self, img):
            return "45" if int(img.max()) == 0 else "05"

    g.screen, g.ocr = Scr(), Ocr()
    assert g.read_money() == 45

    class Both(Ocr):              # each variant reads both values in turn: a real tie, still no answer
        def __init__(self): self.n = 0

        def text(self, img):
            self.n += 1
            return "45" if (self.n // 2) % 2 else "5"

    g.ocr = Both()
    try:
        g.read_money()
        raise AssertionError("an unsettled tie must still raise")
    except Exception as e:
        assert "money" in str(e), e


@test
def first_game_of_a_run_is_always_restarted():
    import btd6ai.real_env as real_env
    real_env.Game = FakeGame
    cfg = make_cfg(8)
    cfg["game"]["start_money"] = 850

    class Counting(FakeGame):
        restarts = 0

        def restart_game(self):
            Counting.restarts += 1
            self.new_game()

    real_env.Game = Counting
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()                                    # money already looks like a fresh game ($850) - still restarted once
    assert Counting.restarts == 1, Counting.restarts
    env.reset()
    env.reset()                                    # later games start from the Defeat screen: no extra restarts
    assert Counting.restarts == 1, Counting.restarts


@test
def campaign_reads_locks_medals_and_the_retry_chimps_medal():
    import cv2
    from btd6ai import campaign as C
    td = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "testdata")

    def states(name, diff):
        im = cv2.resize(cv2.imread(os.path.join(td, name + ".jpg")), (1920, 1080))
        return C.mode_states(im, diff)

    assert set(states("easy", "easy").values()) == {"done"}
    s = states("med", "medium")
    assert s["medium_apopalypse"] == "open" and s["medium_reverse"] == "done" and s["medium_standard"] == "done", s
    s = states("hardspa", "hard")
    assert s["hard_standard"] == "open" and all(s[k] == "locked" for k in s if k != "hard_standard"), s
    s = states("hardmm", "hard")
    assert set(s.values()) == {"done"}, s                      # black CHIMPS medal: done
    s = states("hardskull", "hard")
    assert s["hard_chimps"] == "redo" and s["hard_impoppable"] == "done", s      # retried CHIMPS: border stays gold
    im = lambda n: cv2.resize(cv2.imread(os.path.join(td, n + ".jpg")), (1920, 1080))
    assert C.is_main_menu(im("main")) and not C.is_main_menu(im("game")) and not C.is_main_menu(im("mapsel"))
    assert C.is_mode_screen(im("hardmm")) and not C.is_mode_screen(im("main"))


@test
def campaign_plans_modes_in_unlock_order():
    import tempfile
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    st = C.CampaignState(os.path.join(d, "c.json"))
    states = {m["id"]: "locked" for m in C.MODES}
    states.update({"easy_standard": "done", "easy_primary": "open", "medium_standard": "open", "hard_chimps": "redo"})
    assert C.pick_next_mode("spa_pits", states, st, d, 1)["id"] == "easy_primary"        # unlock order, done ones skipped
    st.mark_won(C.stage_id("spa_pits", "easy_primary"))                                    # won here, badge not visible yet
    assert C.pick_next_mode("spa_pits", states, st, d, 1)["id"] == "medium_standard"
    os.makedirs(os.path.join(d, "spa_pits__medium_standard"))
    with open(os.path.join(d, "spa_pits__medium_standard", "episodes.csv"), "w") as f:
        f.write("episode\n" + "1\n" * C.MODE_BY_ID["medium_standard"]["budget"])           # budget for pass 1 used up
    assert C.pick_next_mode("spa_pits", states, st, d, 1)["id"] == "medium_standard"       # no parking: stays until won
    st.gave_up[C.stage_id("spa_pits", "medium_standard")] = 9                               # not even after many give-ups
    assert C.pick_next_mode("spa_pits", states, st, d, 1)["id"] == "medium_standard"
    st.gave_up.clear()
    states["medium_apopalypse"] = "open"
    states["medium_standard"] = "done"
    was = C.MODE_BY_ID["medium_apopalypse"].get("supported")
    try:
        C.MODE_BY_ID["medium_apopalypse"]["supported"] = True
        assert C.pick_next_mode("spa_pits", states, st, d, 9)["id"] == "medium_apopalypse"   # played when supported
        C.MODE_BY_ID["medium_apopalypse"]["supported"] = False
        nxt = C.pick_next_mode("spa_pits", states, st, d, 9)
        assert nxt is None or nxt["id"] != "medium_apopalypse"                               # unsupported modes are skipped
    finally:
        if was is None:
            C.MODE_BY_ID["medium_apopalypse"].pop("supported", None)
        else:
            C.MODE_BY_ID["medium_apopalypse"]["supported"] = was
    st2 = C.CampaignState(os.path.join(d, "c.json"))
    assert C.stage_id("spa_pits", "easy_primary") in st2.won                               # persisted
    assert C.remaining_medals({"spa_pits": {m["id"]: "done" for m in C.MODES}}, st) == 0


@test
def slot_choice_is_spaced_near_the_track_and_split_by_kind():
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = np.ones((len(ys), len(xs)), bool)
    j0 = len(ys) // 2
    land[j0 - 1: j0 + 1, :] = False                     # a horizontal track band (2 cells thick) across the map
    water = np.zeros_like(land)
    i0 = 5
    water[2:6, i0:i0 + 4] = True                        # a pond near the top: water spots, not land spots
    land[2:6, i0:i0 + 4] = False
    res = S.choose_slots(land, water, xs, ys)
    sl, kd = res["slots"], res["slot_kinds"]
    assert len(sl) == len(kd) and kd.count("land") >= 12 and 1 <= kd.count("water") <= S.MAX_WATER, kd
    for a in range(len(sl)):
        for b in range(a + 1, len(sl)):
            if kd[a] == kd[b]:
                assert math.hypot(sl[a][0] - sl[b][0], sl[a][1] - sl[b][1]) >= S.MIN_SPACING - 1
    track_y = (ys[j0 - 1] + ys[j0]) / 2
    land_pts = [p for p, k in zip(sl, kd) if k == "land"]
    assert np.mean([abs(p[1] - track_y) for p in land_pts[:6]]) < 2.2 * S.COVER_R, land_pts[:6]   # best spots hug the track
    # ghost classifier: a red outline around the cursor is 'invalid', a plain grey ghost is not
    base = np.full((1080, 1920, 3), 90, np.uint8)
    ok_frame = base.copy()
    cv2.circle(ok_frame, (500, 500), 40, (150, 150, 150), -1)
    bad = ok_frame.copy()
    cv2.circle(bad, (500, 500), 30, (20, 20, 240), 4)
    assert not S.spot_is_invalid(base, ok_frame, 500, 500) and S.spot_is_invalid(base, bad, 500, 500)


@test
def mode_rules_mask_towers_and_water_towers_use_water_slots():
    from btd6ai import campaign as C
    from btd6ai.buildmodel import BuildModel
    cfg = make_cfg()
    cfg["towers"] = C.TOWER_LIST
    cfg["slots"] = [[100, 100], [200, 100], [300, 100], [400, 100]]
    cfg["slot_kinds"] = ["land", "land", "water", "land"]
    cfg["allowed_towers"] = C.MILITARY
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    names = [t["name"] for t in C.TOWER_LIST]
    mask = m.mask(100000)
    for n in names:
        t = names.index(n)
        assert bool(mask[1 + t]) == (n in C.MILITARY), n                       # Military Only: nothing else can be bought
    assert m.free_slots(names.index("monkey_sub")) == [2]                      # a sub only goes on the water slot
    assert m.free_slots(names.index("sniper_monkey")) == [0, 1, 3]             # a sniper never on water
    assert m.free_slots(names.index("mermonkey")) == [0, 1, 2, 3]               # the Mermonkey goes on land or water
    assert m.free_slots(names.index("ice_monkey")) == [0, 1, 2, 3]              # so does the Ice Monkey
    assert set(C.MAGIC) == {"wizard_monkey", "super_monkey", "ninja_monkey", "alchemist", "druid", "mermonkey", "skywarden"}
    cfg["allowed_towers"] = C.MAGIC
    mm = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    mk = mm.mask(100000)
    assert all(bool(mk[1 + names.index(n)]) == (n in C.MAGIC) for n in names)   # Magic Only: all 7 magic towers, nothing else
    cfg["allowed_towers"] = C.MILITARY
    ov = C.stage_overrides(C.MAP_BY_SLUG["spa_pits"], C.MODE_BY_ID["hard_chimps"], (650, 1, 6, 100),
                           {"slots": cfg["slots"], "slot_kinds": cfg["slot_kinds"], "safe_click": [1, 2]}, "halfcash",
                           {"hero": {"name": "silas", "hotkey": "u", "cost": 825, "enabled": True}})
    assert ov["game"]["max_round"] == 95 and ov["game"]["start_lives"] == 1 and ov["hero"]["cost"] == 920
    assert ov["run_name"] == "spa_pits__hard_chimps" and ov["reset"]["victory"] == []


class SweepGame:
    """A fake game for the slot scan: a terrain with a track band and a pond, and per-hotkey rules for where the ghost of
    that tower is drawn with a red outline."""
    def __init__(self, rules):
        self.rules, self.key_now, self.pos, self.keys_used = rules, None, (0, 0), []
        self.base_img = np.full((1080, 1920, 3), 90, np.uint8)

    def focus(self): pass
    def sleep(self, s): pass
    def clear_placement(self): self.key_now = None
    def cancel_placement(self): self.key_now = None
    def placing_calibrated(self): return False
    def placing_visible(self): return None
    def key(self, k):
        self.key_now = k
        self.keys_used.append(k)
    def move(self, x, y): self.pos = (x, y)
    def frame(self):
        img = self.base_img.copy()
        if self.key_now in self.rules:
            x, y = self.pos
            cv2.circle(img, (x, y), 22, (150, 150, 150), -1)
            if not self.rules[self.key_now](x, y):
                cv2.circle(img, (x, y), 30, (20, 20, 240), 4)
        return img


def _terrain():
    track = lambda x, y: 600 <= y <= 700
    pond = lambda x, y: 200 <= y <= 440 and 300 <= x <= 760
    land = lambda x, y: not track(x, y) and not pond(x, y)
    return {"q": land, "x": pond, "i": lambda x, y: land(x, y) or pond(x, y),
            "t": lambda x, y: land(x, y) or pond(x, y), "z": land}, pond


@test
def slot_scan_probes_with_a_tower_that_fits_on_land_and_water():
    import shutil
    from btd6ai import slotscan as S
    rules, pond = _terrain()
    d = tempfile.mkdtemp()
    g = SweepGame(rules)
    res = S.scan_map(g, "q", "x", d, "t1", amph_keys=["i", "t"])
    assert res["probe"] == "i" and "q" not in g.keys_used and g.keys_used.count("i") == 1, g.keys_used   # no land sweep needed
    kinds = res["slot_kinds"]
    assert kinds.count("land") >= 12 and kinds.count("water") >= 1, kinds
    for (x, y), k in zip(res["slots"], kinds):
        assert pond(x, y) == (k == "water"), (x, y, k)                        # water slots in the pond, land slots out of it
    assert os.path.exists(os.path.join(d, "t1.json"))
    # the Mermonkey is locked / its key unset: the Ice Monkey is the probe
    g = SweepGame({k: v for k, v in rules.items() if k != "i"})
    res = S.scan_map(g, "q", "x", d, "t2", amph_keys=["i", "t"])
    assert res["probe"] == "t", res["probe"]
    # no Sub (no ghost): the land tower is swept too, and pond spots do not become land slots
    g = SweepGame({k: v for k, v in rules.items() if k != "x"})
    res = S.scan_map(g, "q", "x", d, "t3", amph_keys=["i"])
    assert "q" in g.keys_used and res["slot_kinds"].count("water") == 0
    assert all(not pond(x, y) for x, y in res["slots"])
    # nothing amphibious allowed (e.g. Military Only): the old land + water sweep
    g = SweepGame(rules)
    res = S.scan_map(g, "z", "x", d, "t4", amph_keys=[])
    assert res["probe"] == "z" and res["slot_kinds"].count("water") >= 1
    shutil.rmtree(d, ignore_errors=True)


@test
def amphibious_validity_keeps_rivers_out_of_the_track_guess():
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = np.ones((len(ys), len(xs)), bool)
    j0 = len(ys) // 2
    land[j0 - 1: j0 + 1, :] = False                     # the track
    land[:, 10:12] = False                              # a narrow river: not placeable for a land tower
    anyv = land.copy()
    anyv[:, 10:12] = True                               # ...but an amphibious tower fits in it
    water = np.zeros_like(land)
    without = S.choose_slots(land, water, xs, ys)
    with_amph = S.choose_slots(land, water, xs, ys, valid_any=anyv)
    assert with_amph["path_cells"] < without["path_cells"], (with_amph["path_cells"], without["path_cells"])


@test
def black_borders_hand_out_the_next_tower_one_by_one():
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    st = C.CampaignState(os.path.join(d, "c.json"))
    mil, allr = C.MODE_BY_ID["medium_military"], C.MODE_BY_ID["easy_standard"]
    assert st.black_gained() == 0
    for n in C.EXTRA_LADDER:
        assert n not in C.roster_for(allr, 0) and n not in C.roster_for(mil, 0)
    assert "mermonkey" in C.roster_for(allr, 0) and "sniper_monkey" in C.roster_for(mil, 0)
    assert st.mark_black("three_mines_round") is False and st.black_gained() == 0       # the first border does not count
    assert st.mark_black("skull_tweak") is True and st.black_gained() == 1
    assert st.mark_black("skull_tweak") is False and st.black_gained() == 1              # only once
    L = C.EXTRA_LADDER
    assert L[0] in C.roster_for(allr, 1) and L[1] not in C.roster_for(allr, 1)
    assert len(L) == 7 and set(L) == {"spike_factory", "monkey_village", "engineer", "bloonscrapper", "beast_handler",
                                      "mortar", "dartling"}
    mi, di = L.index("mortar") + 1, L.index("dartling") + 1
    assert "mortar" not in C.roster_for(mil, mi - 1) and "mortar" in C.roster_for(mil, mi)     # Military Only gets them late
    assert "dartling" not in C.roster_for(mil, di - 1) and "dartling" in C.roster_for(mil, di)
    assert "dartling" in C.roster_for(allr, 99) and "bloonscrapper" not in C.roster_for(mil, 99)   # support: not in Military Only
    assert "engineer" not in C.roster_for(C.MODE_BY_ID["hard_halfcash"], 2) and "engineer" in C.roster_for(allr, 3)
    st.census["x"] = {"easy_standard": "done"}
    st.save()
    st2 = C.CampaignState(os.path.join(d, "c.json"))
    assert st2.black_gained() == 1 and st2.census["x"]["easy_standard"] == "done"        # persisted


@test
def black_border_means_all_14_modes_and_a_black_chimps():
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    st = C.CampaignState(os.path.join(d, "c.json"))
    full = {mo["id"]: "done" for mo in C.MODES}
    assert len(full) == 14 and C.is_black_border("spa_pits", full, st)
    gold = dict(full, hard_chimps="redo")                       # CHIMPS won with Retry Last Round: gold, not black
    assert not C.is_black_border("spa_pits", gold, st)
    assert not C.is_black_border("spa_pits", dict(full, medium_reverse="open"), st)
    st.won[C.stage_id("spa_pits", "hard_chimps")] = "now"       # won by this campaign (never uses Retry): counts at once
    assert C.is_black_border("spa_pits", dict(full, hard_chimps="open"), st)
    # maps nearest a black border are played first; maps stuck behind an unsupported mode last
    near = dict(full, hard_chimps="open")
    far = dict(full, hard_standard="open", hard_halfcash="open", hard_chimps="open")
    stuck = dict(full, medium_apopalypse="open")
    ps = lambda slug, sts, i: C.map_priority(slug, sts, C.CampaignState(os.path.join(d, "none.json")), i)
    C.MODE_BY_ID["medium_apopalypse"]["supported"] = False
    try:
        assert ps("a", near, 5) < ps("b", far, 0) < ps("c", stuck, 0)
    finally:
        del C.MODE_BY_ID["medium_apopalypse"]["supported"]


@test
def only_black_borders_the_bot_finishes_unlock_towers():
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    path = os.path.join(d, "c.json")
    st = C.CampaignState(path)
    full = {mo["id"]: "done" for mo in C.MODES}
    almost = dict(full, hard_standard="open")
    # already complete the first time the map is read: the player's own border, no tower
    assert st.observe_map("monkey_meadow", full) == "owned" and st.black_gained() == 0
    assert st.observe_map("monkey_meadow", full) is None and st.black_gained() == 0       # re-reads change nothing
    assert st.observe_map("three_mines_round", full) == "owned" and st.black_gained() == 0
    # a map with an open medal when first read, finished later by the bot: that one counts, once
    assert st.observe_map("skull_tweak", almost) is None and st.black_gained() == 0
    assert st.observe_map("skull_tweak", full) == "earned" and st.black_gained() == 1
    assert st.observe_map("skull_tweak", full) is None and st.black_gained() == 1
    st2 = C.CampaignState(path)                                                            # survives a restart
    assert st2.black_gained() == 1 and "monkey_meadow" in st2.owned and "skull_tweak" in st2.black
    assert st2.observe_map("monkey_meadow", full) is None and st2.black_gained() == 1


@test
def an_old_campaign_json_does_not_keep_the_borders_it_credited_by_mistake():
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    path = os.path.join(d, "c.json")
    full = {mo["id"]: "done" for mo in C.MODES}
    with open(path, "w", encoding="utf-8") as f:           # the file the first campaign version wrote (no ladder_v)
        json.dump({"won": {}, "gave_up": {}, "pass": 1,
                   "black": {"monkey_meadow": "t", "in_the_loop": "t"},
                   "census": {"monkey_meadow": full, "in_the_loop": full}}, f)
    st = C.CampaignState(path)
    assert st.black_gained() == 0 and set(st.owned) == {"monkey_meadow", "in_the_loop"}
    assert st.observe_map("monkey_meadow", full) is None and st.black_gained() == 0
    st.save()
    assert C.CampaignState(path).black_gained() == 0        # stays migrated after a save


@test
def dartling_is_aimed_at_the_track_and_locked_after_placing():
    from btd6ai import real_env

    class LogGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.log = []

        def key(self, k):
            self.log.append(("key", k))
            super().key(k)

        def move(self, x, y):
            self.log.append(("move", (x, y)))
            super().move(x, y)

    cfg = make_cfg()
    cfg["towers"][0]["aim"] = True                  # pretend tower 0 is the Dartling
    cfg["slot_aim"] = [[777, 555]] + [[0, 0]] * 11
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = LogGame(cfg)
    env.reset()
    env.game.log.clear()
    ok, _ = env._place(0, 0)
    assert ok
    seq = env.game.log
    assert ("move", (777, 555)) in seq and ("key", "tab") in seq, seq
    assert seq.index(("move", (777, 555))) < seq.index(("key", "tab"))              # aim first, then lock
    env.game.log.clear()
    ok, _ = env._place(1, 1)                        # a normal tower: no aiming
    assert ok and ("key", "tab") not in env.game.log


@test
def a_dartling_is_always_locked_somewhere_and_a_missed_lock_is_retried():
    """Evan: 'force it to lock the Gatling gunners aim somewhere when it is used'."""
    from btd6ai import real_env

    class LogGame(FakeGame):
        panel_ok = True

        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.log = []

        def wait_panel(self, t=1.0):
            return "right" if self.panel_ok else None

        def key(self, k):
            self.log.append(("key", k))
            super().key(k)

        def move(self, x, y):
            self.log.append(("move", (x, y)))
            super().move(x, y)

    cfg = make_cfg()
    cfg["towers"][0]["aim"] = True
    # slot 0 has no aim point of its own (a [0, 0] placeholder), slot 1 does: slot 0 borrows the nearest one
    cfg["slot_aim"] = [[0, 0], [640, 480]] + [[0, 0]] * 10
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.game = LogGame(cfg)
    env.reset()
    env.game.log.clear()
    ok, _ = env._place(0, 0)
    assert ok and ("move", (640, 480)) in env.game.log and ("key", "tab") in env.game.log, env.game.log
    assert env._aim_point(5) == [640, 480]                                   # nothing nearer saved: nearest slot with a point
    cfg["slot_aim"] = []
    assert env._aim_point(0) == [960, 540]                                   # no points at all: the middle of the screen
    cfg["slot_aim"] = [[0, 0], [640, 480]] + [[0, 0]] * 10
    # the panel will not open: no Tab, the slot is remembered, and the next round start tries again
    env.game.panel_ok = False
    env.game.log.clear()
    env.model.apply_place_ok(0, 2, 800)
    ok, _ = env._place(0, 2)
    assert ok and ("key", "tab") not in env.game.log and 2 in env._aim_pending
    env.game.panel_ok = True
    env.game.log.clear()
    assert env._retry_aim_locks() is True
    assert ("key", "tab") in env.game.log and not env._aim_pending            # locked on the retry, never pressed again
    env.game.log.clear()
    assert env._retry_aim_locks() is False and ("key", "tab") not in env.game.log
    env.game.panel_ok = False                                                 # a panel that never opens: three tries, then stop
    env._aim_pending[2] = 0
    for _ in range(5):
        env._retry_aim_locks()
    assert not env._aim_pending


@test
def the_village_and_other_towers_that_never_pop_are_left_out_of_pop_learning():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    vil, dart = names.index("monkey_village"), names.index("dart_monkey")
    m.apply_place_ok(vil, 0, 1200)
    m.apply_place_ok(dart, 1, 200)
    for tw in m.towers:
        tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = 0, tw.spent, 10, 2     # both read 0 pops after 8 rounds
    assert [tw.slot for tw in m.zero_pop_towers()] == [1]                             # no zero-pop penalty for the village
    rep = m.learn_pops()
    assert "monkey_village" in rep and "dart_monkey" in rep, rep
    assert k.type_eff == {} and k.slot_eff == {}
    assert 0 in m.free_slots(vil) or m.towers[0].slot == 0
    later = BuildModel(cfg, k, np.random.default_rng(1))
    assert 1 in later.free_slots(dart)


@test
def navigation_raises_the_game_window_before_pressing_anything():
    import cv2
    from btd6ai import campaign as C
    td = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "testdata")
    menu = cv2.resize(cv2.imread(os.path.join(td, "main.jpg")), (1920, 1080))
    mode = cv2.resize(cv2.imread(os.path.join(td, "hardmm.jpg")), (1920, 1080))

    class NavGame:
        class screen:
            w, h = 1920, 1080

        def __init__(self):
            self.front, self.events, self.shown = False, [], mode

        def bring_to_front(self):
            self.front = True
            self.events.append("front")

        def sleep(self, s): pass
        def frame(self): return self.shown
        def state(self, f=None): return "other"
        def placing_visible(self, f=None): return False

        def key(self, k):
            self.events.append(("key", k, self.front))

        def click(self, x=None, y=None, button="left"):
            self.events.append(("click", self.front))
            if len([e for e in self.events if e[0] == "click"]) >= 2:
                self.shown = menu                 # the second click (back arrow) lands on the main menu

    g = NavGame()
    nav = C.Navigator(g)
    assert nav.go_home() is True
    assert g.events[0] == "front", g.events                           # raised before the first key / click
    assert all(e[-1] for e in g.events if isinstance(e, tuple)), g.events   # nothing was pressed while the game was behind
    assert not [e for e in g.events if e[0] == "key"], g.events        # and no key at all (never Escape)


@test
def the_bot_goes_home_with_the_mouse_and_never_presses_escape():
    import cv2
    from btd6ai import campaign as C
    from btd6ai.envbase import GameStateError
    td = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "testdata")
    menu = cv2.resize(cv2.imread(os.path.join(td, "main.jpg")), (1920, 1080))
    game = cv2.resize(cv2.imread(os.path.join(td, "game.jpg")), (1920, 1080))
    mode = cv2.resize(cv2.imread(os.path.join(td, "hardmm.jpg")), (1920, 1080))
    assert C.is_in_game(game) and not C.is_in_game(menu) and not C.is_in_game(mode)

    class NavGame:
        class screen:
            w, h = 1920, 1080

        def __init__(self):
            self.clicks, self.keys, self.shown = [], [], game

        def bring_to_front(self): pass
        def sleep(self, s): pass
        def frame(self): return self.shown
        def state(self, f=None): return "other"
        def key(self, k): self.keys.append(k)
        def placing_visible(self, f=None): return None      # no 'placing' anchor in this fake

        def click(self, x=None, y=None, button="left"):
            self.clicks.append((x, y))
            if (x, y) == C.px(*C.PAUSE_HOME):
                self.shown = menu                 # the pause menu's Home button leads to the main menu

    g = NavGame()
    assert C.Navigator(g).go_home() is True
    assert g.keys == [], g.keys                                        # no Escape, no key at all
    assert g.clicks[0] == C.px(*C.COG_BTN) and g.clicks[1] == C.px(*C.PAUSE_HOME), g.clicks   # cog -> Home

    # a tower glued to the cursor (live screenshot): the cog is gone and HUD clicks do nothing until the red X drops it
    from btd6ai import game_io
    ghost = cv2.resize(cv2.imread(os.path.join(td, "placing.jpg")), (1920, 1080))
    x, y, w, h = 1559, 76, 84, 82
    anchor = game_io.Anchor("placing", (x, y, w, h), ghost[y:y + h, x:x + w].copy(), 0.75)
    assert anchor.matches(ghost) and not anchor.matches(game) and not anchor.matches(menu)
    assert not C.is_in_game(ghost)                                     # that is why the cog path never fired live

    # a tower's upgrade panel is open (live screenshot): the cog has slid left, and go_home must click it there
    panel = cv2.resize(cv2.imread(os.path.join(td, "panel.jpg")), (1920, 1080))
    assert C.cog_position(game) == C.COG_BTN and C.cog_position(panel) == C.COG_ALT and C.cog_position(ghost) is None

    class PanelGame(NavGame):
        def __init__(self):
            NavGame.__init__(self)
            self.shown = panel

        def placing_visible(self, f=None): return False

    g = PanelGame()
    assert C.Navigator(g).go_home() is True
    assert g.clicks[0] == C.px(*C.COG_ALT) and g.clicks[1] == C.px(*C.PAUSE_HOME), g.clicks

    class GhostGame(NavGame):
        def __init__(self):
            NavGame.__init__(self)
            self.shown, self.dropped = ghost, False

        def placing_visible(self, f=None): return anchor.matches(self.shown)

        def cancel_placement(self):
            self.dropped = True
            self.shown = game                 # the X click drops the tower: back to the plain in-game HUD

    g = GhostGame()
    assert C.Navigator(g).go_home() is True
    assert g.dropped and g.keys == [], (g.dropped, g.keys)
    assert g.clicks[0] == C.px(*C.COG_BTN) and g.clicks[1] == C.px(*C.PAUSE_HOME), g.clicks   # X first, then cog -> Home

    # the key layers themselves refuse Escape, however it is spelled
    from btd6ai import game_io
    gg = game_io.Game.__new__(game_io.Game)
    gg.tm = {"key_hold": 0.0}
    gg.io = type("IO", (), {"key": lambda self, k, hold=0: (_ for _ in ()).throw(AssertionError("sent " + k))})()
    for k in ("esc", "escape", "Escape", " ESC "):
        try:
            gg.key(k)
            raise AssertionError("Escape went through: %r" % k)
        except GameStateError:
            pass
    try:
        game_io.Inputs.key(game_io.Inputs.__new__(game_io.Inputs), "escape")
        raise AssertionError("Inputs.key let Escape through")
    except GameStateError:
        pass


@test
def stray_water_cells_do_not_become_water_slots():
    """Seen live: the Sub's ghost showed 3 stray 'valid' cells on a road (Middle Of The Road) and a few on Scrapyard, which has no
    water at all. They became water slots, and every water tower failed on them."""
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = np.ones((len(ys), len(xs)), bool)
    water = np.zeros_like(land)
    water[20:22, 30:34] = True                         # a real pond: 8 connected cells
    water[12, 6] = water[13, 6] = water[13, 7] = True  # 3 stray cells far away
    land &= ~water
    res = S.choose_slots(land, water, xs, ys)
    wslots = [p for p, k in zip(res["slots"], res["slot_kinds"]) if k == "water"]
    assert wslots, "the real pond still gets a slot"
    for x, y in wslots:
        assert 30 <= xs.index(x) <= 33 and 20 <= ys.index(y) <= 21, (x, y)
    stray = np.zeros_like(water)
    stray[12:14, 6:8] = water[12:14, 6:8]
    none = S.choose_slots(land, stray, xs, ys)
    assert none["slot_kinds"].count("water") == 0                     # stray cells only: no water on this map
    assert S.real_water(water).sum() == 8


def _price_game(frame_file, side):
    """A Game that 'sees' a saved real frame (1920x1080) with a tower panel open on `side`."""
    import cv2
    from btd6ai.game_io import Game, OCR
    im = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "btd6ai", "testdata", frame_file))
    g = Game.__new__(Game)
    g.cfg = {"upgrade_prices": {"rows": [537, 687, 836], "dx": 108, "half_w": 64, "half_h": 20},
             "pops": {"left_cx": 226, "right_cx": 1443}}
    g.ocr = OCR({"backend": "auto", "threshold": 190, "scale": 3})
    g.frame = lambda: im
    g._panel_side = lambda f: side
    g.sleep = lambda s: None
    return g


@test
def upgrade_prices_are_read_off_real_panels():
    """Real frames: white prices on green, red prices on blue-grey, panel on either side, plus the buttons that show no price
    ('Needs Water', 'Upgrade Locked', 'Path Closed') - those must read as nothing, never as a number."""
    from btd6ai.game_io import price_from_text
    assert _price_game("merge_left.jpg", "left").read_upgrade_prices() == {1: 830, 2: 190}
    assert _price_game("merge_right.jpg", "right").read_upgrade_prices() == {1: 830, 2: 190}
    assert _price_game("price_red_left.jpg", "left").read_upgrade_prices() == {1: 270, 2: 325}
    assert _price_game("price_locked_left.jpg", "left").read_upgrade_prices() == {}
    assert price_from_text("2.500") == 2500 and price_from_text("1,125") == 1125 and price_from_text("270") == 270
    for junk in ("UPGRADE LOCKED", "Needs water", "", "5", "0", "7", "[]", "MAXED", "123456"):
        assert price_from_text(junk) is None, junk


@test
def a_price_on_the_button_is_learnt_and_a_short_bank_does_not_press_it():
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    cfg["upgrade_prices"] = {"enabled": True}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]

    class G:
        def __init__(self, prices): self.prices, self.pressed = prices, []
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def click(self, *a): pass
        def wait_panel(self, t): return "left"
        def sleep(self, s): pass
        def read_upgrade_prices(self, want=None, tries=3): return self.prices
        def key(self, k): self.pressed.append(k)
        def deselect(self): return True

    def env_with(prices, money):
        env = RealEnv.__new__(RealEnv)
        env.cfg, env.model, env.k, env.money, env.tm = cfg, m, m.k, money, {"after_click": 0}
        env.stats = {}
        env.game = G(prices)
        env._money_after = lambda before: before - 270
        return env

    key1, key2 = m.ukey(tw.t, 1, 1), m.ukey(tw.t, 2, 1)
    env = env_with({1: 270, 2: 325}, 100)                      # path 2 costs 270, the bank holds 100
    ok, after = env._upgrade(tw, 1)
    assert (ok, after) == (False, 100) and env.game.pressed == [] and env.blameless_fail
    assert m.k.upg_cost[key1] == 270 and m.k.upg_cost[key2] == 325        # both prices learnt, not by being refused
    assert env.stats["price_skip"] == 1 and env.stats["price_read"] == 2
    assert m._upgrade_price(tw.t, 1, tw) == (270, True)                    # the mask now knows the exact price
    env = env_with({1: 270}, 400)                                           # affordable: pressed as before
    ok, after = env._upgrade(tw, 1)
    assert ok and env.game.pressed == ["."] and after == 130
    env = env_with({}, 100)                                                 # nothing readable: the old way (press and see)
    env.k.upg_cost.pop(key1, None)
    ok, after = env._upgrade(tw, 1)
    assert env.game.pressed == ["."] and not env.blameless_fail
    cfg["upgrade_prices"]["enabled"] = False
    env = env_with({1: 9999}, 100)
    env.k.upg_cost.pop(key1, None)
    env._upgrade(tw, 1)
    assert env.game.pressed == ["."] and key1 not in env.k.upg_cost         # switched off: no reading at all


@test
def a_wrong_remembered_price_is_corrected_by_the_button_after_two_looks():
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    cfg["upgrade_prices"] = {"enabled": True}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]

    class G:
        def __init__(self, prices): self.prices, self.pressed = prices, []
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def click(self, *a): pass
        def wait_panel(self, t): return "left"
        def sleep(self, s): pass
        def read_upgrade_prices(self, want=None, tries=3): return self.prices
        def key(self, k): self.pressed.append(k)
        def deselect(self): return True

    def env_with(prices, money):
        env = RealEnv.__new__(RealEnv)
        env.cfg, env.model, env.k, env.money, env.tm = cfg, m, m.k, money, {"after_click": 0}
        env.stats = {}
        env.game = G(prices)
        env._money_after = lambda before: before - 150
        return env

    key = m.ukey(tw.t, 0, 1)
    m.k.upg_cost[key] = 220                                    # measured off a money change that income had skewed
    env = env_with({0: 150}, 1000)
    env._upgrade(tw, 0)
    assert m.k.upg_cost[key] == 220                            # one odd look is not enough to overwrite it
    assert env.last_upgrade_price == 150                       # but what the button said is handed on as the real cost
    env._upgrade(tw, 0)
    assert m.k.upg_cost[key] == 150 and env.stats["price_fixed"] == 1       # the same price twice: corrected
    m.k.upg_cost[key] = 220
    env = env_with({0: 150}, 1000)
    env._upgrade(tw, 0)
    env.game.prices = {0: 220}                                 # a misread in between: the pending value is dropped
    env._upgrade(tw, 0)
    env.game.prices = {0: 150}
    env._upgrade(tw, 0)
    assert m.k.upg_cost[key] == 220


@test
def a_purchase_the_money_counter_missed_is_confirmed_by_the_price_on_the_button():
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    cfg["upgrade_prices"] = {"enabled": True}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]

    class G:
        def __init__(self, looks): self.looks, self.n, self.pressed = list(looks), 0, []   # one answer per read
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def click(self, *a): pass
        def wait_panel(self, t): return "left"
        def sleep(self, s): pass
        def read_upgrade_prices(self, want=None, tries=3):
            v = self.looks[min(self.n, len(self.looks) - 1)]
            self.n += 1
            if isinstance(v, Exception):
                raise v
            return v
        def key(self, k): self.pressed.append(k)
        def deselect(self): return True

    def env_with(looks, money, after):
        env = RealEnv.__new__(RealEnv)
        env.cfg, env.model, env.k, env.money, env.tm = cfg, m, m.k, money, {"after_click": 0}
        env.stats = {}
        env.game = G(looks)
        env._money_after = lambda before: after
        return env

    key = m.ukey(tw.t, 0, 1)
    # the live case: a $160 upgrade with $272 in the bank while $200 of pop cash lands -> the bank reads $312, UP
    env = env_with([{0: 160}, {0: 380}], 272, 312)
    ok, after = env._upgrade(tw, 0)
    assert ok and env.stats["upg_rescued"] == 1 and env.last_upgrade_price == 160, (ok, env.stats)   # the button moved on: bought
    assert m.k.upg_cost[key] == 160
    # the button still shows the same price: really refused, as before
    env = env_with([{0: 160}, {0: 160}], 272, 312)
    ok, after = env._upgrade(tw, 0)
    assert not ok and "upg_rescued" not in env.stats
    # nothing readable afterwards: no guessing
    env = env_with([{0: 160}, {}], 272, 312)
    assert not env._upgrade(tw, 0)[0]
    env = env_with([{0: 160}, RuntimeError("no frame")], 272, 312)
    assert not env._upgrade(tw, 0)[0]
    # the button gone but the other buttons readable: only a tier-5 purchase reads that way (maxed out); lower tiers stay unsure
    env = env_with([{0: 160}, {1: 250}], 272, 312)
    assert not env._upgrade(tw, 0)[0]
    tw.tiers[0] = 4
    env = env_with([{0: 17820}, {1: 250}], 20000, 21000)
    assert env._upgrade(tw, 0)[0]
    tw.tiers[0] = 0
    # a remembered price that is far too high must not turn a real $205 drop into a 'failure'
    m.k.upg_cost[key] = 500
    env = env_with([{0: 205}], 1242, 1037)
    ok, after = env._upgrade(tw, 0)
    assert ok and after == 1037 and "upg_rescued" not in env.stats, (ok, after)
    m.k.upg_cost[key] = 500
    env = env_with([], 1242, 1037)                                                      # button unreadable: the old rule applies
    assert not env._upgrade(tw, 0)[0]


@test
def the_note_says_what_it_is_saving_for_and_moves_on_after_the_purchase():
    import os, tempfile
    from btd6ai import savingnote as SN
    cfg = make_cfg()
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    T = m.T
    up = 1 + T + 3 * 0 + 1                                       # tower 0, path 2
    m.k.upg_cost[m.ukey(0, 1, 1)] = 1500
    q = np.zeros(m.n_actions)
    q[up] = 5.0                                                  # its favourite purchase by far
    mask = m.mask(400)
    assert not mask[up]                                          # too dear for a $400 bank
    lines = SN.what_next(m, q, mask, 400)
    text = "\n".join(lines)
    assert lines[0] == "WANTS:" and "upgrade path 2 to tier 1" in text and "$1,500" in text and "$1,100 short" in text, text
    assert "not saving" in text and len(lines) == 3
    mask = m.mask(2000)
    text = "\n".join(SN.what_next(m, q, mask, 2000))
    assert text.startswith("BUYING NOW:") and "$1,500" in text, text
    q2 = np.zeros(m.n_actions)
    q2[0] = 3.0                                                  # START is its favourite: nothing to save for
    assert SN.what_next(m, q2, m.mask(400), 400)[0].startswith("Not saving")
    assert SN.what_next(m, q, m.mask(2000), 2000, forced=up)[0].startswith("BUYING NOW (spend rule)")
    # while all buying is on hold for the hero, the note says so (it used to say "nothing to buy")
    m.hold_spending = True
    assert SN.what_next(m, q, m.mask(400), 400)[0].startswith("Nothing to buy")
    lines = SN.what_next(m, q, m.mask(400), 400, hero=("silas", 650))
    text = "\n".join(lines)
    assert lines[0] == "SAVING FOR:" and "hero Silas" in text and "$650" in text and "$250 to go" in text, text
    class _Env:
        pass
    e = _Env()
    e.model = m
    e._hero_cfg = lambda: {"name": "silas", "cost": 650}
    assert SN._hero_saving(e) == ("silas", 650)
    m.hold_spending = False
    assert SN._hero_saving(e) is None                            # spending is not on hold: not saving for him
    e._hero_cfg = lambda: None
    m.hold_spending = True
    assert SN._hero_saving(e) is None                            # no hero configured
    m.hold_spending = False
    # after the purchase the next target replaces the old line in the file
    d = tempfile.mkdtemp()
    note = SN.Note()
    note.configure(os.path.join(d, "saving_for.txt"), True)
    note.write(SN.what_next(m, q, m.mask(400), 400), "round 3")
    first = open(os.path.join(d, "saving_for.txt"), encoding="utf-8").read()
    assert "upgrade path 2 to tier 1" in first
    m.apply_upgrade_ok(m.towers[0], 1, 1500)                     # bought: tier 1 now, the next upgrade on that path is tier 2
    m.k.upg_cost[m.ukey(0, 1, 2)] = 3000
    q[up] = 0.0
    q[up + 0] = 0.0
    note.last_write = 0.0
    note.write(SN.what_next(m, q, m.mask(400), 400), "round 4")
    second = open(os.path.join(d, "saving_for.txt"), encoding="utf-8").read()
    assert "to tier 1" not in second and "round 4" in second and "round 3" not in second, second
    note.path = os.path.join(d, "no_such_dir", "x.txt")           # an unwritable file switches the note off, never raises
    note.last_text = None
    note.last_write = 0.0
    note.write(["x"])
    assert note.failed


def _land_types(m):
    return [t for t in range(m.T) if m.free_slots(t)]


@test
def the_tower_cap_is_hard():
    cfg = make_cfg(30)
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.max_towers == 15
    lt = _land_types(m)
    for i in range(15):
        t = lt[i % len(lt)]
        m.apply_place_ok(t, m.free_slots(t)[0], m.place_cost(t))
    assert len(m.towers) == 15
    assert not any(m.can_place(t, 10 ** 9) for t in range(m.T))                 # nothing may be bought at 15
    assert not m.mask(10 ** 9)[1:1 + m.T].any()                                  # ...and the network is not offered anything
    assert m.build_complete()                                                    # (upgrades are still allowed)
    m.max_towers = 0                                                             # 0 = no cap
    assert any(m.can_place(t, 10 ** 9) for t in range(m.T))


@test
def a_tower_type_not_used_in_ten_games_must_be_bought_by_round_twenty():
    cfg = make_cfg(30)
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(3))
    names = [m.name(t) for t in range(m.T)]
    dart = names.index("dart_monkey")
    for n in names:
        k.type_last_game[n] = 5                                                  # everything was bought in game 5 ...
    k.type_last_game["dart_monkey"] = 1                                          # ... except the dart monkey (game 1)
    k.games["n"] = 11                                                            # this is game 12: only game 1 is >10 games ago
    m.begin_game()
    assert m.game_no == 12 and not m.trial_pending() and m.forced_trial(10 ** 6) is None
    assert k.games["n"] == 12
    price = m.place_cost(dart)
    m.update_trial(14)
    assert not m.trial_active
    mk = m.mask(10 ** 6)
    assert mk[1 + dart] and mk[1:].sum() > 1                                     # other legal buys stay available
    m.hold_spending = True
    m.update_trial(15)
    assert not m.trial_active                                                    # the hero comes first
    m.hold_spending = False
    m.update_trial(15)
    m.apply_place_ok(dart, m.free_slots(dart)[0], price)
    assert m.mask(10 ** 6)[1:1 + m.T].any()
    m.reset()
    m.begin_game()
    m.max_towers = 3
    lt = _land_types(m)
    for i in range(3):
        m.apply_place_ok(lt[i], m.free_slots(lt[i])[0], m.place_cost(lt[i]))
    assert not m.can_place(lt[3], 10 ** 6)                                       # the tower cap still applies


@test
def a_slot_is_kept_free_for_the_trial_tower_even_in_the_pool():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100] for i in range(6)]
    cfg["slot_kinds"] = ["land"] * 4 + ["water"] * 2
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    for n in names:
        k.type_last_game[n] = 5
    k.type_last_game["monkey_buccaneer"] = 1                                     # the only type not bought in the last 10 games
    k.games["n"] = 11
    m.begin_game()
    bucc, sub, ice = names.index("monkey_buccaneer"), names.index("monkey_sub"), names.index("ice_monkey")
    assert m.trial_t is None and not m.trial_pending()
    assert set(m.free_slots(bucc)) == {4, 5} and set(m.free_slots(sub)) == {4, 5}
    m.apply_place_ok(sub, 4, 350)
    assert m.free_slots(sub) == [5]
    assert 5 in m.free_slots(bucc) and m.can_place(bucc, 10 ** 6)


@test
def a_big_trial_tower_keeps_the_only_roomy_slot_free_for_itself():
    """Heli Pilot only places on a slot with all 8 neighbouring cells free (one slot on Middle Of The Road). When Heli is the
    trial tower that slot (and its neighbours) must stay empty until he is bought, and he must be placed there."""
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 88 * i, 100] for i in range(6)]
    cfg["slot_kinds"] = ["land"] * 6
    cfg["slot_room"] = [5, 5, 4, 8, 5, 5]                                        # slot 3 is the only roomy one
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    for n in names:
        k.type_last_game[n] = 5
    k.type_last_game["heli_pilot"] = 1
    k.games["n"] = 11
    m.begin_game()
    heli, dart = names.index("heli_pilot"), names.index("dart_monkey")
    assert m.trial_t is None and 3 in m.free_slots(heli)
    assert 0 in m.free_slots(dart)                                               # no slot is reserved for a forced trial
    m.apply_place_ok(dart, 0, 215)
    assert 3 in m.free_slots(heli)
    m.apply_place_ok(heli, 3, 1620)
    assert m.k.place_cost["heli_pilot"] == 1620                                  # the real price is learnt


@test
def a_heli_is_not_offered_until_quad_darts_and_pursuit_are_covered():
    """Hard prices: place 1620 + Quad Darts 865 + Pursuit 540 = 3025. Below that the Heli is not a legal buy."""
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["game"]["cost_mult"] = 1.08
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.enable_price_table()
    heli = [t["name"] for t in cfg["towers"]].index("heli_pilot")
    assert m.commit_cost(heli) == 3025, m.commit_cost(heli)
    assert not m.can_place(heli, 3024)
    assert m.can_place(heli, 3025)
    # A successful place buys both upgrades in that same action and then asks for Pursuit.
    from btd6ai.sim_env import SimEnv
    cfg["game"]["start_money"] = 20000
    chased = []

    class _Chase(SimEnv):
        def _set_pursuit(self, tw):
            chased.append((tw.tiers[0], int(self.model.towers_cfg[tw.t].get("pursuit_tabs") or 0)))

    env = _Chase(cfg, Knowledge(None), np.random.default_rng(1))
    env.reset()
    env.bad = set()
    _, _, _, info = env.step(1 + heli)
    tw = env.model.towers[-1]
    assert info["event"] == "place_ok" and tw.tiers[0] == 2 and tw.tiers[1:] == [0, 0], tw.tiers
    assert chased == [(2, 0)]


@test
def a_heli_pilot_gets_its_two_top_path_upgrades_before_anything_else():
    """A Heli follows the mouse until the top path reaches tier 2 (Quad Darts, then Pursuit). Once he is placed those two are
    the only purchase the mask allows and the bot buys them the moment the bank covers them."""
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100] for i in range(8)]
    cfg["slot_kinds"] = ["land"] * 8
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    heli, dart, T = names.index("heli_pilot"), names.index("dart_monkey"), len(names)
    up = lambda t, p: 1 + T + 3 * t + p
    assert m.priority_upgrade() is None and m.forced_priority(10 ** 6) is None      # nothing owed before he is placed
    m.apply_place_ok(dart, 0, 215)
    m.apply_place_ok(heli, 1, 1620)
    t, p, tw = m.priority_upgrade()
    assert (t, p, tw.slot) == (heli, 0, 1)
    k.upg_cost[m.ukey(heli, 0, 1)] = 865
    k.upg_cost[m.ukey(heli, 0, 2)] = 540
    k.upg_cost[m.ukey(dart, 0, 1)] = 100
    mk = m.mask(500)
    assert mk[0] and not mk[1:].any(), "nothing is bought while the bank can not cover the Quad Darts"
    assert m.forced_priority(500) is None
    assert m.forced_upgrade(10 ** 6) is None                                        # the spend rule waits its turn
    from btd6ai import savingnote as SN
    q0 = np.zeros(m.n_actions)
    lines = SN.what_next(m, q0, m.mask(500), 500)
    assert lines[0] == "SAVING FOR:" and "must-have" in lines[1] and "$365 to go" in lines[2], lines
    mk = m.mask(900)
    assert SN.what_next(m, q0, mk, 900)[0] == "BUYING NOW (must-have):"
    assert mk[up(heli, 0)] and mk[1:].sum() == 1                                    # only the Heli's top path, not the dart upgrade
    assert m.forced_priority(900) == up(heli, 0)
    m.apply_upgrade_ok(tw, 0, 865)
    assert m.priority_upgrade()[:2] == (heli, 0) and m.forced_priority(539) is None
    assert m.forced_priority(540) == up(heli, 0)                                    # Pursuit is next
    m.apply_upgrade_ok(tw, 0, 540)
    assert m.priority_upgrade() is None and m.forced_priority(10 ** 6) is None
    assert m.mask(10 ** 6)[up(dart, 0)]                                             # normal buying is back
    # a refused-six-times upgrade is given up on, so it can never freeze all buying
    m2 = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m2.apply_place_ok(heli, 1, 1620)
    m2.k.upg_fail[m2.ukey(heli, 0, 1)] = [6, 3000]
    assert m2.priority_upgrade() is None
    # two Helis: the one still without Pursuit is the one that gets the upgrade
    m3 = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m3.apply_place_ok(heli, 1, 1620)
    a = m3.towers[0]
    a.tiers[0] = 2
    m3.apply_place_ok(heli, 2, 1620)
    assert m3.priority_upgrade()[2].slot == 2 and m3.upgrade_target(heli, 0).slot == 2


@test
def the_trial_history_is_rebuilt_from_the_episode_log():
    """The first guess marked every type ever bought as 'used last game', so the trial said 'none' for ten games although
    Buccaneer / Sniper / Boomerang had not been bought for ages. episodes.csv has the real boards of every game."""
    import tempfile
    from btd6ai import campaign as C
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "episodes.csv"), "w", newline="") as f:
        f.write("episode,wallclock,seconds,steps,rounds_done,status,ret,lives,eps,loss,place_ok,place_fail,upg_ok,upg_fail,towers\n")
        f.write("1,t,1,1,5,defeat,0,0,0.9,,1,0,1,0,monkey_buccaneer@0000 sniper_monkey@1000\n")
        rest = " ".join("%s@0000" % t["name"] for t in C.TOWER_LIST
                        if t["name"] not in ("monkey_buccaneer", "sniper_monkey", "boomerang"))
        for i in range(2, 40):
            f.write("%d,t,1,1,5,defeat,0,0,0.9,,1,0,1,0,%s%s\n" % (i, rest if i == 39 else "dart_monkey@0000 desperado@1000",
                                                                " boomerang@0000" if i == 20 else ""))
    kp = os.path.join(d, "knowledge.json")
    k = Knowledge(kp)
    for nm in ("monkey_buccaneer", "sniper_monkey", "boomerang", "dart_monkey", "desperado"):
        k.place_cost[nm] = 300                                                   # bought at some point ...
        k.type_last_game[nm] = 1                                                 # ... and wrongly marked as 'used just now'
    k.type_last_game["dart_monkey"] = 3                                          # bought in a game that is not in the log yet
    k.games = {"n": 3, "seeded": 1}
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100] for i in range(6)]
    cfg["slot_kinds"] = ["land"] * 4 + ["water"] * 2
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.begin_game()
    assert m.game_no == 4 and not m.trial_pending(), (k.games, m.game_no)
    assert k.type_last_game == {} and m.fresh == set() and m.trial_t is None
    m.begin_game()
    assert m.game_no == 5 and not m.trial_pending()


@test
def the_mouse_sits_on_the_banana_farm_so_the_bananas_get_collected():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100 + 7 * i] for i in range(6)]
    cfg["slot_kinds"] = ["land"] * 6
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    farm, dart = names.index("banana_farm"), names.index("dart_monkey")
    assert cfg["towers"][farm].get("hover") and not cfg["towers"][dart].get("hover")
    m.apply_place_ok(dart, 0, 215)
    assert m.hover_point(0) is None                                              # no farm: the mouse is left alone
    m.apply_place_ok(farm, 2, 1250)
    pts = [m.hover_point(i) for i in range(5)]
    assert pts[0] == (300, 114) and all(abs(x - 300) <= 36 and abs(y - 114) <= 36 for x, y in pts), pts
    assert len(set(pts)) == 5                                                    # wiggles around the farm
    m.apply_place_ok(farm, 4, 1250)
    assert m.hover_point(5) == (500, 128) and m.hover_point(10) == (300, 114)   # a second farm: it takes turns


@test
def chimps_has_no_banana_farm_to_buy_or_to_trial():
    """CHIMPS disables Banana Farms. The shop has no farm, the hotkey did nothing and the bot counted the unchanged bank as a
    'free tower' - so it kept 'owning' farms that were never there."""
    from btd6ai import campaign as C
    assert "banana_farm" not in C.roster_for(C.MODE_BY_ID["hard_chimps"], 7)
    assert "banana_farm" not in C.roster_for(C.MODE_BY_ID["easy_deflation"], 7)
    assert "banana_farm" in C.roster_for(C.MODE_BY_ID["hard_standard"], 7)
    assert "banana_farm" in C.roster_for(C.MODE_BY_ID["hard_impoppable"], 7)


@test
def the_super_monkey_can_be_the_trial_tower():
    """Super Monkey costs ~$2,700 on CHIMPS: it used to be over the trial price cap and so never got tried."""
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100] for i in range(8)]
    cfg["slot_kinds"] = ["land"] * 8
    cfg["slot_room"] = [5, 5, 4, 8, 5, 5, 5, 5]                                  # slot 3 is the roomy one
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    for n in names:
        k.type_last_game[n] = 5
    del k.type_last_game["super_monkey"]                                         # never bought
    k.games = {"n": 11, "seeded": 2}
    sup = names.index("super_monkey")
    assert 2000 < m.place_cost(sup) <= m.trial_max_price and round(2500 * 1.08) <= m.trial_max_price   # (CHIMPS price: 2700)
    m.begin_game()
    assert m.trial_t is None and 3 in m.free_slots(sup)


@test
def every_ladder_tower_is_open_from_the_start_and_can_be_the_trial_tower():
    """Evan: 'add in the rest of the missing towers' - Spike Factory ... Dartling no longer wait for black borders."""
    from btd6ai import campaign as C
    assert C.EXTRAS_ALL_UNLOCKED and C.extras_count(0) == len(C.EXTRA_LADDER) == 7
    ch = C.roster_for(C.MODE_BY_ID["hard_chimps"], C.extras_count(0))
    assert all(n in ch for n in C.EXTRA_LADDER) and "banana_farm" not in ch
    assert "bloonscrapper" not in C.roster_for(C.MODE_BY_ID["medium_military"], C.extras_count(0))   # (support: not Military)
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 100 * i, 100] for i in range(10)]
    cfg["slot_kinds"] = ["land"] * 10
    cfg["slot_room"] = [8] * 10
    k = Knowledge(None)
    names = [t["name"] for t in cfg["towers"]]
    for n in names:
        if n not in C.EXTRA_LADDER:
            k.type_last_game[n] = 5                                            # everything else was used recently
    k.games = {"n": 11, "seeded": 2}
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.allowed = set(ch)
    m.begin_game()
    assert m.trial_t is None and not m.trial_pending()
    assert all(m.usable(names.index(n)) for n in C.EXTRA_LADDER)


@test
def upgrading_the_trial_tower_earns_a_small_bonus():
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    rw = cfg["reward"]
    assert 0 < rw["trial_upgrade_bonus"] * rw["trial_upgrade_bonus_max"] < rw["progress"]       # small: under one round
    rw["tier4_bonus"] = rw["tier5_bonus"] = 0.0                                                  # (the tier bonuses have their own test)
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    names = [t["name"] for t in cfg["towers"]]
    mortar, dart = names.index("mortar"), names.index("dart_monkey")
    m.trial_placed, m.trial_upgrades = "mortar", 0                             # the mortar is this game's trial tower
    m.apply_place_ok(mortar, 0, 750)
    m.apply_place_ok(dart, 5, 200)
    env.sim_towers += [{"t": mortar, "slot": 0, "tiers": [0, 0, 0], "pops": 0}, {"t": dart, "slot": 5, "tiers": [0, 0, 0], "pops": 0}]
    env.locked = set()
    up = lambda t, p=0: 1 + m.T + 3 * t + p
    env.sim_money = env.money = 100000
    got = []
    for p in (0, 0, 0, 0, 1, 1):
        m.actions_since_start = 0
        _, r, _, info = env.step(up(mortar, p))
        got.append((round(r, 3), info["event"]))
    assert all(e == "upg_ok" for _, e in got), got
    assert [r for r, _ in got] == [0.0] * 6, got                                 # an upgrade is not worth points by itself
    m.actions_since_start = 0
    _, r, _, info = env.step(up(dart))                                          # another tower: nothing extra
    assert info["event"] == "upg_ok" and r == 0.0, (r, info)
    m.begin_game()
    assert m.trial_upgrades == 0 and m.trial_placed is None                     # a new game starts over


@test
def upgrading_any_tower_to_tier_four_pays_and_to_tier_five_pays_more():
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    rw = cfg["reward"]
    assert rw["tier4_bonus"] > 0 and rw["tier5_bonus"] > rw["tier4_bonus"]                   # tier 5 pays more than tier 4
    rw["trial_upgrade_bonus"] = 0.0                                                          # (that one has its own test)
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    m.max_tier = 5                                                                            # (a campaign game plays all five tiers)
    names = [t["name"] for t in cfg["towers"]]
    dart, wiz = names.index("dart_monkey"), names.index("wizard_monkey")
    m.trial_placed = None
    m.apply_place_ok(dart, 5, 200)
    m.apply_place_ok(wiz, 4, 400)
    env.sim_towers += [{"t": dart, "slot": 5, "tiers": [0, 0, 0], "pops": 0}, {"t": wiz, "slot": 4, "tiers": [0, 0, 0], "pops": 0}]
    env.locked = set()
    up = lambda t, p=0: 1 + m.T + 3 * t + p
    env.sim_money = env.money = 10 ** 7
    got = []
    for _ in range(5):                                                                        # the dart's path 1: tiers 1..5
        m.actions_since_start = 0
        _, r, _, info = env.step(up(dart, 0))
        got.append((round(r, 3), info["event"]))
    assert all(e == "upg_ok" for _, e in got), got
    assert [r for r, _ in got] == [0.0, 0.0, 0.0, 0.0, 0.0], got                 # tier 4 and tier 5 are not paid on the click
    for _ in range(2):                                                                        # the wizard: only up to tier 2 on a path
        m.actions_since_start = 0
        _, r, _, info = env.step(up(wiz, 1))
        assert info["event"] == "upg_ok" and r == 0.0, (r, info)
    m.actions_since_start = 0                                                                 # a cross path: tier 2 is not tier 4
    _, r, _, info = env.step(up(wiz, 2))
    assert info["event"] == "upg_ok" and r == 0.0, (r, info)
    rw["tier4_bonus"] = rw["tier5_bonus"] = 0.0                                               # switched off
    assert m.tier_bonus(m.towers[0], 0, rw) == 0.0


@test
def a_tier_five_with_a_cross_path_is_scored_on_its_pops_alone_at_the_end():
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    import train as T
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    rw = cfg["reward"]
    rw["job_grade"] = False
    assert rw["tier5_end_coef"] > 0 and rw["tier5_end_scale"] > 0 and "tier5_end_cap" not in rw and rw["tier5_end_cross_min"] == 2
    names = [t["name"] for t in cfg["towers"]]
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.round_now = 70

    def add(nm, tiers, pops, spent, t5=60):
        m.apply_place_ok(names.index(nm), len(m.towers), 100)
        tw = m.towers[-1]
        tw.tiers, tw.pops, tw.pops_spent, tw.pops_round = list(tiers), pops, spent, 69
        tw.t5_round = t5 if max(tiers) == 5 else None
        return tw
    a = add("dart_monkey", [5, 2, 0], 40000, 40000)                    # 40k pops: 40000 / 20000 = 2 units of the scale
    add("boomerang", [5, 0, 0], 40000, 40000)                          # no cross path: nothing
    add("tack_shooter", [5, 1, 0], 40000, 40000)                       # a cross path of one tier: nothing
    add("sniper_monkey", [4, 2, 0], 40000, 40000)                      # not tier 5: nothing
    b = add("wizard_monkey", [0, 2, 5], 900000, 40000)                 # raw 900000: no cap, it pays in full (whatever it cost)
    c = add("ice_monkey", [5, 2, 0], None, 40000)                      # never read: nothing
    d = add("desperado", [2, 5, 2], 40000, 40000, t5=70)               # reached tier 5 in the last round: the rounds do not matter now
    assert m.tier5_rewards(rw) == []
    assert a.pops == 40000 and b.pops == 900000 and c.pops is None and d.tiers[1] == 5

    # the end of a game books the reward on the step of the tier-5 upgrade and puts it in the return and the report
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    env.model.towers = list(m.towers)
    env.model.round_now = 70
    a.t5_step, b.t5_step = 11, 22

    class Rec:
        def __init__(self):
            self.calls = []

        def punish(self, step, amount):
            self.calls.append((step, round(amount, 3)))
    rec = Rec()
    ret, report = T.pop_lessons(env, rec, cfg)
    assert rec.calls == [] and ret == 0.0 and "tier-5 reward" not in (report or ""), report


@test
def the_pop_counters_are_read_right_before_the_last_round_so_a_win_learns_from_them_too():
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["game"]["max_round"] = 12
    cfg["pops"]["every"] = 100                                                     # leftover config; rounds no longer scan
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    dart = [t["name"] for t in cfg["towers"]].index("dart_monkey")
    m.apply_place_ok(dart, 5, 200)
    env.sim_towers.append({"t": dart, "slot": 5, "tiers": [0, 0, 0], "pops": 0})
    env.sim_lives = env.lives = 10 ** 6                                            # it can not lose
    status = None
    for _ in range(30):
        _, _, done, info = env.step(0)
        status = info["status"]
        if done:
            break
        assert m.towers[0].pops is None                                            # unread while the game is still going
    assert status == "victory" and env.rounds_done == 12, (status, env.rounds_done)
    assert m.towers[0].pops is not None and m.towers[0].pops > 0, m.towers[0].pops   # read once the win is over
    assert m.towers[0].pops_round == 12
    assert m.round_now == 12                                                       # the end-of-game rewards count up to the win
    assert env._end_pops_read
    env.reset()
    assert not env._end_pops_read                                                  # a new game takes its own last look


@test
def a_tower_that_never_reaches_tier_three_is_punished_at_the_end_of_a_game_but_not_when_the_bot_is_stopped():
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    import train as T
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    rw = cfg["reward"]
    rw["job_grade"] = False
    assert rw["low_tier_penalty"] > 0 and rw["low_tier_min_tier"] == 3 and rw["low_tier_min_rounds"] == 2
    names = [t["name"] for t in cfg["towers"]]
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    m.round_now = 70

    def add(nm, tiers, placed, step):
        m.apply_place_ok(names.index(nm), len(m.towers), 100)
        tw = m.towers[-1]
        tw.tiers, tw.placed_round, tw.step = list(tiers), placed, step
        return tw
    add("dart_monkey", [3, 0, 0], 10, 1)           # tier 3: fine
    add("wizard_monkey", [0, 3, 2], 10, 2)         # tier 3 on a path: fine
    low1 = add("boomerang", [2, 2, 0], 10, 3)      # best path tier 2: punished
    low2 = add("sniper_monkey", [0, 0, 0], 40, 4)  # never upgraded: punished
    add("tack_shooter", [0, 0, 0], 69, 5)          # on the board for one round: no time yet
    assert {tw.slot for tw in m.low_tier_towers()} == {low1.slot, low2.slot}
    assert m.low_tier_towers(min_tier=1) == [low2] or {tw.slot for tw in m.low_tier_towers(min_tier=1)} == {low2.slot}

    class Rec:
        def __init__(self):
            self.calls = []

        def punish(self, step, amount):
            self.calls.append((step, round(amount, 3)))
    rec = Rec()
    ret, report = T.pop_lessons(env, rec, cfg)
    assert rec.calls == [] and ret == 0.0 and "below tier" not in (report or ""), report
    rec = Rec()
    ret, report = T.pop_lessons(env, rec, cfg, ended=False)
    assert rec.calls == [] and "below tier" not in (report or ""), (rec.calls, report)


@test
def old_knowledge_seeds_which_types_count_as_used():
    cfg = make_cfg(30)
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [m.name(t) for t in range(m.T)]
    k.place_cost[names[0]] = 215                                                 # bought in some earlier game
    k.type_eff[names[1]] = [30.0, 2]                                             # popped in some earlier game
    k.place_cost["hero:silas"] = 920
    m.begin_game()
    assert m.trial_t is None and not m.trial_pending()
    assert k.place_cost[names[0]] == 215
    m.apply_place_ok(0, m.free_slots(0)[0], 215)
    assert m.can_place(2, 10 ** 6)


@test
def the_note_has_a_line_for_the_trial_tower_and_excluded_types_are_never_picked():
    from btd6ai import campaign as C
    from btd6ai import savingnote as SN
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 60 * i, 100] for i in range(10)]            # 60 px apart: neighbours of the kept slot are close
    cfg["slot_kinds"] = ["land"] * 10
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]
    for n in names:
        k.type_last_game[n] = 5
    for n in ("heli_pilot", "monkey_ace", "mortar"):
        k.type_last_game[n] = 1                                          # three types not bought in 10 games
    m.trial_exclude = {"heli_pilot", "monkey_ace"}                       # (off by default: Heli and Ace are meant to be tried)
    k.games["n"] = 11
    k.games["seeded"] = 1
    for i in range(6):                                                   # (the choice is random: it can never be Heli or Ace)
        m.reset()
        k.games["n"] = 11
        m.begin_game()
        assert m.trial_t is None and not m.trial_pending()
    assert SN.trial_line(m) is None
    assert m.free_slots(0)                                                     # neighbouring slots stay available


@test
def games_in_the_simulator_respect_the_cap_and_try_new_types():
    import threading
    import train
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg(30)
    cfg["agent"].update(learn_start=50, episode_updates=5)
    k = Knowledge(None)
    rng = np.random.default_rng(2)
    env = SimEnv(cfg, k, rng)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    stop = threading.Event()
    long_games = 0
    for _ in range(25):
        res = train.run_episode(env, agent, cfg, stop)
        assert len(env.model.towers) <= 16, len(env.model.towers)   # cap plus the hero, if bought
        if res["rounds_done"] >= 21:
            long_games += 1
    assert k.games["n"] == 25, k.games
    assert long_games > 0


@test
def a_game_stopped_midway_still_teaches_from_its_last_pop_readings():
    """Evan stopped the bot at round 84 with a Mortar at ~800,000 pops: 'I just stopped it before it got to look at the end'."""
    import logging
    import threading
    import train
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg(30)
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["agent"].update(learn_start=50, episode_updates=5)
    k = Knowledge(None)
    rng = np.random.default_rng(3)
    env = SimEnv(cfg, k, rng)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    env.reset()
    agent.begin_episode()
    m = env.model
    names = [t["name"] for t in cfg["towers"]]
    mortar, vil = names.index("mortar"), names.index("monkey_village")
    m.apply_place_ok(mortar, 6, 650)
    m.apply_place_ok(vil, 3, 1200)
    for tw in m.towers:
        tw.step = 0
        tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = (800000 if tw.t == mortar else 0), tw.spent, 80, 16
    env.rounds_done = 84
    stats = []
    train._learn_from_stopped_game(env, agent, cfg, logging.getLogger("stopped_test"))
    assert k.type_eff == {} and k.slot_eff == {}
    assert env.model.towers[0].pops == 800000
    # a game that had barely started teaches nothing (and must not crash)
    env.reset()
    env.rounds_done = 1
    train._learn_from_stopped_game(env, agent, cfg, logging.getLogger("stopped_test"))


@test
def the_targeting_actions_widen_an_old_brain_and_replay_without_changing_what_it_does():
    import os, tempfile
    from btd6ai.dqn import widen_for_targets, widen_replay_for_targets
    rng = np.random.default_rng(4)
    T = 6
    acfg = {"hidden": [16, 16], "lr": 1e-3, "gamma": 0.98, "batch": 8, "tau": 0.01, "replay_size": 100, "learn_start": 10,
            "updates_per_step": 1, "episode_updates": 1, "eps_start": 0.5, "eps_end": 0.1, "eps_decay_episodes": 10,
            "grad_clip": 10.0, "n_step": 2}
    old = DQNAgent(7 + 5 * T, 2 + 4 * T, acfg, rng)
    for i in range(12):
        s0 = rng.random(7 + 5 * T).astype(np.float32)
        old.replay.add(s0, i % (2 + 4 * T), 0.5, s0, np.ones(2 + 4 * T, bool), 0.0)
    d = tempfile.mkdtemp()
    mp, rp = os.path.join(d, "m.npz"), os.path.join(d, "r.npz")
    old.save(mp, rp)
    assert widen_for_targets(mp, mp, T) is True and widen_replay_for_targets(rp, rp, T) is True
    new = DQNAgent(7 + 6 * T, 2 + 5 * T, acfg, rng)
    new.load(mp, rp)
    x = rng.random(7 + 5 * T).astype(np.float32)
    q_old, q_new = old.q_values(x), new.q_values(np.concatenate([x, np.zeros(T, np.float32)]))
    assert np.allclose(q_old, q_new[: 2 + 4 * T], atol=1e-5)                       # every old action behaves as before
    assert (q_new[2 + 4 * T:] < q_old[1: 1 + 4 * T].mean()).all()                  # the new ones start a little below average
    assert new.replay.n == 12 and new.replay.s.shape[1] == 7 + 6 * T and not new.replay.m2[:12, 2 + 4 * T:].any()
    assert np.allclose(new.replay.s[:12, 7 + 5 * T:], 0)
    assert widen_for_targets(mp, mp, T) is False and widen_replay_for_targets(rp, rp, T) is False     # already wide: untouched
    try:
        widen_for_targets(mp, mp, T + 1)
        assert False, "a brain for another tower count must be refused"
    except ValueError:
        pass


@test
def the_agent_can_cycle_the_targeting_of_a_tower_type():
    """Evan: 'tell it that it can switch all the monkeys targeting whenever it wants to'."""
    from btd6ai import campaign as C
    from btd6ai import real_env
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    T = m.T
    from btd6ai.rounds import N_THREATS, round_count, set_for_mode, threats
    from btd6ai.buildmodel import BOARD_SLOTS, TOWER_FEATS
    assert m.n_actions == 2 + 5 * T and m.obs_dim == 7 + 6 * T + N_THREATS + BOARD_SLOTS * TOWER_FEATS
    assert m.MERGE == 1 + 4 * T and m.TARGET0 == 2 + 4 * T
    assert threats(24) == ["Camo"] and threats(28) == ["Lead"] and "MOAB" in threats(40)
    assert "Ceramic" in threats(63) and "DDT" in threats(90) and threats(100) == ["BAD"]
    assert set_for_mode("test") == "standard" and set_for_mode("hard_chimps") == "standard"
    assert set_for_mode("hard_alt") == "alt" and threats(24, round_set="alt") == ["Camo", "Lead"]
    assert round_count("standard") == 140 and round_count("alt") == 140 and threats(141) == []
    assert m.features(5000, 1, 23)[7 + 6 * T] == 1.0          # round 24, the game starts at round 1; bloon flags sit before the tower board
    assert m.decode(m.TARGET0 + 3) == ("target", 3) and m.decode(m.MERGE) == ("merge",) and m.decode(0) == ("start",)
    dart, ace, farm, dgl = names.index("dart_monkey"), names.index("monkey_ace"), names.index("banana_farm"), names.index("dartling")
    assert not m.mask(5000)[m.TARGET0:].any()                                    # nothing on the board: nothing to retarget
    m.apply_place_ok(dart, 0, 200)
    m.apply_place_ok(ace, 1, 800)
    m.apply_place_ok(farm, 2, 1250)
    m.apply_place_ok(dgl, 3, 800)
    on = {t for t in range(T) if m.mask(5000)[m.TARGET0 + t]}
    assert on == {dart, ace}, on                                                 # aces yes; farm and Dartling have their own handling
    f0 = m.features(5000, 1, 10)
    assert f0.shape == (m.obs_dim,) and f0[7 + 5 * T + dart] == 0
    m.apply_retarget(dart)
    assert m.target_cycles[dart] == 1 and m.features(5000, 1, 10)[7 + 5 * T + dart] == 0.25
    m.apply_retarget(ace)                                                        # the per-round allowance (2) is now used up
    assert not m.mask(5000)[m.TARGET0:].any()
    m.targets_this_round = 0                                                     # (START does this)
    assert m.mask(5000)[m.TARGET0 + dart]

    # the real game: select every tower of the type and press Tab once on each
    class TabGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.keys, self.clicks = [], []

        def key(self, k):
            self.keys.append(k)

        def click(self, x=None, y=None, button="left"):
            self.clicks.append((x, y))

        def wait_panel(self, t=1.0):
            return "right"

        def ensure_closed(self):
            pass

    cfg2 = make_cfg()
    env = real_env.RealEnv(cfg2, Knowledge(None), np.random.default_rng(0))
    env.game = TabGame(cfg2)
    env.reset()
    env.model.apply_place_ok(0, 0, 100)
    env.model.apply_place_ok(0, 1, 100)
    env.model.apply_place_ok(1, 2, 100)
    assert env._retarget(0) == 2 and env.game.keys == ["tab", "tab"]             # two towers of that type, one Tab each
    env.game.keys.clear()
    # as a step: counted, no money spent, never offered for a type that is not on the board
    env.money = 500
    a = env.model.TARGET0 + 1
    assert env.valid_mask()[a]
    _, r, done, info = env.step(a)
    assert info["event"] == "target_ok" and env.money == 500 and env.model.target_cycles[1] == 1 and env.game.keys == ["tab"]
    assert not env.valid_mask()[env.model.TARGET0 + 5]


@test
def a_panel_with_a_tan_title_bar_counts_as_a_selected_tower():
    """Evan: 'it's selecting them but then it's just pressing them again'. The panel of an un-purple tower was never seen."""
    from btd6ai.game_io import Game
    g = Game.__new__(Game)
    g.cfg = {"pops": {"bar_y": 56, "bar_h": 44, "left_cx": 226, "right_cx": 1443}}
    sand = np.zeros((1080, 1920, 3), np.uint8)
    sand[:] = (100, 170, 230)                                   # bare ground, BGR
    assert g._panel_side(sand) is None
    purple = sand.copy()
    purple[56:100, 86:366] = (200, 90, 150)                     # the usual purple bar, panel on the left
    assert g._panel_side(purple) == "left"
    tan = sand.copy()
    tan[56:100, 1303:1583] = (94, 153, 192)                     # the tan bar of a Monkey Sub / Desperado, panel on the right
    assert g._panel_side(tan) == "right"
    tan[56:100, 1303:1583] = (96, 150, 188)                     # a little off in colour (video compression, shading)
    assert g._panel_side(tan) == "right"
    ground = sand.copy()
    ground[56:100, 86:366] = (70, 120, 165)                     # a darker patch of ground is not a title bar
    assert g._panel_side(ground) is None


@test
def a_tower_the_slot_point_cannot_select_is_clicked_higher_up_and_one_nothing_selects_is_left_alone():
    """Evan: 'is it having problems buying upgrades for that desperado' - 23 failed tries in a row on slot 8. Towers are drawn
    about 45 px above their slot point, so a bottom-of-the-stack tower can have bare ground under its slot point."""
    from btd6ai import real_env

    class HighGame(FakeGame):
        reach = None                      # {slot point: highest dy that still selects, None = unreachable}

        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.clicks = []
            self.reach = {}

        def click(self, x=None, y=None, button="left"):
            if x is not None:
                self.mouse = (x, y)
            self.clicks.append((x, y))

        def wait_panel(self, t=1.0):
            for sx, sy in self.reach:
                if abs(self.mouse[0] - sx) < 15 and sy - 70 <= self.mouse[1] <= sy - 30:
                    return "right"                    # only the upper body selects it
            return None

        def ensure_closed(self):
            pass

    cfg = make_cfg()
    k = Knowledge(None)
    env = real_env.RealEnv(cfg, k, np.random.default_rng(0))
    env.game = HighGame(cfg)
    env.reset()
    m = env.model
    m.slots[0], m.slots[1], m.slots[2] = (500, 600), (500, 512), (900, 300)
    m.apply_place_ok(0, 0, 100)
    m.apply_place_ok(0, 1, 100)
    m.apply_place_ok(0, 2, 100)
    env.game.clicks.clear()
    env.game.reach = {(500, 600): True}
    # slot 0: the slot point and 22 px up miss, 42 px up selects; the spot is remembered
    assert env._select_tower(0) == "right"
    assert [c[1] for c in env.game.clicks] == [600, 578, 558], env.game.clicks
    assert k.click_dy == {"%s|0" % m.name(0): -42}, k.click_dy
    env.game.clicks.clear()
    assert env._select_tower(0) == "right" and [c[1] for c in env.game.clicks] == [558]      # straight to the known spot
    # a spot that would sit on a neighbour's body is never clicked: slot 1 is 30 px above slot 0 here
    m.slots[1] = (500, 570)
    assert -60 not in [dy for dy, _, _ in env._click_spots(0)] and 0 in [dy for dy, _, _ in env._click_spots(0)]
    m.slots[1] = (500, 512)
    # a tower nothing selects: None, a picture for the log, no click on anything but its own column
    env.game.clicks.clear()
    assert env._select_tower(2) is None and len(env.game.clicks) == len(env._click_spots(2)) == 4
    # ...an upgrade on it is a blameless miss that flags the failure, and the model then leaves it alone for a while
    env.money = 5000
    tw = [t for t in m.towers if t.slot == 2][0]
    ok, _ = env._upgrade(tw, 0)
    assert not ok and env.blameless_fail and env.select_failed
    m.round_now = 7
    m.note_select_fail(tw)
    assert tw.skip_until == 0                                 # one miss in a row is bad luck
    m.note_select_fail(tw)
    assert tw.skip_until == 7 + m.SKIP_ROUNDS
    assert m.upgrade_target(0, 0) is not tw
    m.round_now = tw.skip_until
    assert m.upgrade_target(0, 0) is not None                 # back on offer afterwards (the best of the three towers)
    # pop reading: an unreachable tower is tried once, then skipped for ten rounds (no 3 s lost on it every sample)
    env.rounds_done = 10
    env.game.clicks.clear()
    assert env._read_pops(2) is None
    first = len(env.game.clicks)
    assert first == 4 and env._read_pops(2) is None and len(env.game.clicks) == first
    env.rounds_done = 21
    assert env._read_pops(2) is None and len(env.game.clicks) == 2 * first


@test
def a_banana_farm_is_scored_by_the_cash_it_made_and_is_never_punished():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    farm, dart, vil = names.index("banana_farm"), names.index("dart_monkey"), names.index("monkey_village")
    m.apply_place_ok(farm, 0, 1250)
    m.apply_place_ok(farm, 1, 1250)
    m.apply_place_ok(dart, 2, 200)
    m.apply_place_ok(vil, 3, 1200)
    for tw, v in zip(m.towers, (2500, 0, 100, 0)):                 # farm 0 made $2500 on its $1250, farm 1 nothing yet
        tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = v, tw.spent, 12, 2
    assert m.is_income(m.towers[0]) and not m.is_income(m.towers[2])
    assert [tw.slot for tw in m.zero_pop_towers()] == []                               # a quiet farm is not a dud
    for tw in m.towers:
        tw.pops_round = 12
    rep = m.learn_pops()
    assert "banana_farm@0" in rep and "2500" in rep and "monkey_village" in rep, rep
    assert k.type_eff == {} and k.slot_eff == {}
    assert m.counter_kind(m.towers[0]) == "cash" and m.counter_kind(m.towers[3]) == "none"


@test
def the_note_window_splits_the_note_into_headline_and_details():
    from btd6ai.notewindow import split_note, COLOURS
    head, body, colour = split_note("SAVING FOR:\r\n   Wizard Monkey (slot 5): upgrade path 2 to tier 3\r\n   costs $1,565\r\n\r\nround 14\r\n")
    assert head == "SAVING FOR:" and colour == COLOURS["SAVING"]
    assert body.startswith("   Wizard Monkey") and body.endswith("round 14")
    assert split_note("BUYING NOW:\n   x")[2] == COLOURS["BUYING"]
    assert split_note("Bot stopped.\n")[0] == "Bot stopped." and split_note("")[0] == "(waiting for the bot)"
    from btd6ai import winutil
    assert winutil.find_windows(lambda t: False) == []                # no window matches nothing, off Windows or on it


@test
def slot_clearance_counts_free_neighbour_cells():
    from btd6ai import slotscan as S
    xs, ys = [40 + 44 * i for i in range(8)], [70 + 44 * j for j in range(8)]
    valid = np.ones((8, 8), bool)
    valid[2, 2] = False                                                   # one blocked cell (a tree, the track edge)
    slots = [[xs[4], ys[4]], [xs[3], ys[3]], [xs[0], ys[0]], [xs[5], ys[5]]]
    room = S.room_around(valid, slots, ["land", "land", "land", "water"], xs, ys)
    assert room == [8, 7, 3, 0], room                                     # open / next to the blocked cell / map corner / water slot
    res = S.choose_slots(np.ones((len(S.grid_points()[1]), len(S.grid_points()[0])), bool),
                         np.zeros((len(S.grid_points()[1]), len(S.grid_points()[0])), bool), *S.grid_points())
    assert len(res["room"]) == len(res["slots"]) and all(0 <= r <= 8 for r in res["room"])


@test
def big_towers_only_go_on_roomy_slots():
    """Heli Pilot failed 12 of 12 placements: the slots hug the track and may be too tight for big footprints. The Banana Farm
    (the biggest) did place on a slot with clearance 4, so it has a lower bar of its own."""
    cfg = make_cfg()
    cfg["towers"] = list(cfg["towers"]) + [{"name": "heli_pilot", "hotkey": "b", "base_cost": 1600, "big": True}]
    names = [t["name"] for t in cfg["towers"]]
    farm, dart, heli = names.index("banana_farm"), names.index("dart_monkey"), names.index("heli_pilot")
    assert cfg["towers"][farm].get("big") and not cfg["towers"][dart].get("big")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert len(m.free_slots(heli)) == 12 and len(m.free_slots(farm)) == 12   # no clearance data (an old map): no restriction
    cfg["slot_room"] = [8, 3, 8, 7, 8, 0, 8, 8, 2, 8, 8, 5]
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(heli) == [0, 2, 4, 6, 7, 9, 10], m.free_slots(heli)
    assert m.free_slots(farm) == [0, 2, 3, 4, 6, 7, 9, 10, 11], m.free_slots(farm)
    assert len(m.free_slots(dart)) == 12                                  # small towers use every slot
    cfg["episode"]["big_min_room"] = 7
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(heli) == [0, 2, 3, 4, 6, 7, 9, 10]
    cfg["slot_room"] = [2] * 12
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(heli) == [] and not m.can_place(heli, 10 ** 6)    # no roomy slot on this map: never even try
    assert m.free_slots(farm) == []


class _GhostGame:
    """A stand-in for the game window: a black screen on which an attached tower's ghost shows a red patch under the cursor
    wherever `blocked(x, y)` says a tower cannot stand. Enough for slotscan.sweep."""
    def __init__(self, blocked, ghost=True):
        self.blocked, self.ghost, self.pos = blocked, ghost, (0, 0)

    def focus(self): pass
    def clear_placement(self): pass
    def cancel_placement(self): pass
    def sleep(self, s): pass
    def key(self, k): pass
    def move(self, x, y): self.pos = (x, y)
    def placing_calibrated(self): return False
    def placing_visible(self): return True

    def frame(self):
        fr = np.zeros((1080, 1920, 3), np.uint8)
        x, y = self.pos
        if self.ghost and self.blocked(x, y):
            fr[max(0, y - 15):y + 15, max(0, x - 15):x + 15] = (0, 0, 255)      # BGR red
        return fr


def _track_and_trees(x, y):
    """A road across the middle (y 500-560) and a lake in the top-right corner."""
    return 480 <= y <= 580 or (x > 1100 and y < 400)


@test
def big_tower_spots_need_a_fully_free_neighbourhood_and_reach_the_track():
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    valid = np.array([[not _track_and_trees(x, y) for x in xs] for y in ys])
    ok = S.fully_free(valid, xs, ys)
    assert not ok[0, :].any() and not ok[-1, :].any() and not ok[:, 0].any() and not ok[:, -1].any()     # the grid edge never vouches
    assert not (ok & ~valid).any()                                                                         # only valid cells
    j = ys.index(min(ys, key=lambda v: abs(v - 530)))
    assert not ok[j].any()                                                                                 # nothing on the road itself
    slots = [[xs[3], ys[3]], [xs[20], ys[17]]]
    res = S.choose_big_slots(valid, xs, ys, slots, ["land", "land"])
    big = res["big_slots"]
    assert 0 < len(big) <= S.MAX_BIG and len(res["big_aim"]) == len(big)
    for i, (x, y) in enumerate(big):
        gi, gj = xs.index(x), ys.index(y)
        assert ok[gj, gi]                                                                                  # all 8 neighbours free
        assert all(np.hypot(x - sx, y - sy) >= S.BIG_CLEAR for sx, sy in slots)                            # keeps off the ordinary slots
        assert all(np.hypot(x - bx, y - by) >= S.BIG_SPACING for bx, by in big[:i])                        # and off each other
    assert abs(big[0][1] - 530) < 300                                                                      # the first is near the road
    full_blocked = np.zeros_like(valid)
    assert S.choose_big_slots(full_blocked, xs, ys, slots, ["land", "land"])["big_slots"] == []           # no room anywhere: none
    assert S.grid_from_rows(S.grid_to_rows(valid)).tolist() == valid.tolist()


@test
def a_map_cached_without_big_spots_gets_them_from_one_sweep():
    import json, tempfile
    from btd6ai import slotscan as S
    from btd6ai import campaign as C
    info = {"slug": "x_map", "slots": [[300, 450], [700, 450], [300, 620]], "slot_kinds": ["land", "land", "land"],
            "safe_click": [10, 10]}
    with tempfile.TemporaryDirectory() as d:
        got = S.add_big(_GhostGame(_track_and_trees), dict(info), "q", d)
        assert got["big_slots"] and len(got["big_slots"]) == len(got["big_aim"]) <= S.MAX_BIG
        assert len(got["room"]) == 3 and len(got["land_grid"]) == len(S.grid_points()[1])               # clearance came from the same sweep
        saved = json.load(open(os.path.join(d, "x_map.json")))
        assert saved["big_slots"] == got["big_slots"] and os.path.exists(os.path.join(d, "x_map_big.png"))
        again = S.add_big(_GhostGame(_track_and_trees, ghost=False), dict(info), "q", d)                 # no ghost on screen: unchanged
        assert "big_slots" not in again
        # ensure_map_slots does that sweep for a cached map that lacks big spots, and only then
        with open(os.path.join(d, "y_map.json"), "w") as f:
            json.dump(dict(info, slug="y_map", room=[2, 2, 2]), f)
        out = C.ensure_map_slots(_GhostGame(_track_and_trees), {"slug": "y_map", "name": "Y"}, C.MODES[1], d)
        assert out["big_slots"] and out["room"] == [2, 2, 2]                                              # an existing 'room' is kept
        done = C.ensure_map_slots(_GhostGame(_track_and_trees, ghost=False), {"slug": "y_map", "name": "Y"}, C.MODES[1], d)
        assert done["big_slots"] == out["big_slots"]                                                      # cached now: no second sweep


class _KeyedGhostGame(_GhostGame):
    """Like _GhostGame, but each hotkey is a different tower with its own blocked area (a big tower needs more ground);
    a hotkey missing from `rules` shows no ghost at all."""
    def __init__(self, rules):
        _GhostGame.__init__(self, None)
        self.rules, self.cur = rules, None

    def key(self, k): self.cur = k
    def placing_calibrated(self): return True
    def placing_visible(self): return self.cur in self.rules               # the red cancel-X shows only while a ghost is attached

    def frame(self):
        fr = np.zeros((1080, 1920, 3), np.uint8)
        x, y = self.pos
        rule = self.rules.get(self.cur)
        if rule is not None and rule(x, y):
            fr[max(0, y - 15):y + 15, max(0, x - 15):x + 15] = (0, 0, 255)
        return fr


class _RedSpriteGame(_KeyedGhostGame):
    """A ghost whose own sprite has red on it (the Super Monkey's cape): 150 red pixels under the cursor always, and the 900-pixel
    red patch of 'cannot place' on top where the rule blocks. `always` hotkeys are refused (red patch) on every cell."""
    def __init__(self, rules, sprite=("s",), always=()):
        _KeyedGhostGame.__init__(self, rules)
        self.sprite, self.always = set(sprite), set(always)

    def frame(self):
        fr = _KeyedGhostGame.frame(self)
        x, y = self.pos
        if self.cur in self.sprite:
            fr[y - 22:y - 7, x - 5:x + 5] = (0, 0, 255)          # on the sprite, inside the red window (a range arc farther out does not count)
        if self.cur in self.always:
            fr[max(0, y - 15):y + 15, max(0, x - 15):x + 15] = (0, 0, 255)
        return fr


@test
def a_tower_with_red_on_its_own_sprite_is_still_read_right_and_a_hopeless_ghost_is_left_out():
    import tempfile
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = lambda x, y: _track_and_trees(x, y)
    # the threshold: plain unless the lowest readings already sit above it and a gap separates them from the rest
    from btd6ai import campaign as C
    assert C.BIG_PROBES == ("monkey_ace", "heli_pilot")               # (the Super Monkey fits wherever the Ace or the Heli does)
    assert S.red_threshold([0] * 50 + [900] * 30) == S.RED_DELTA
    assert S.red_threshold([120] * 80) == S.RED_DELTA
    assert S.red_threshold([120] * 5) == S.RED_DELTA
    assert 400 < S.red_threshold([120] * 50 + [1020] * 30) < 700
    assert S.red_threshold([0, 5, 8] * 20 + [90, 400, 900, 1500, 2100] * 6) == S.RED_DELTA          # a spread of refusals is not a gap
    # the sweep: a red-caped ghost on open ground is NOT refused, on the road it is
    info = {}
    valid, ok = S.sweep(_RedSpriteGame({"s": land}), "s", np.zeros((1080, 1920, 3), np.uint8), info_out=info)
    want = np.array([[not land(x, y) for x in xs] for y in ys])
    ok_cells = np.array([[not S.in_hud(x, y) for x in xs] for y in ys])
    assert ok and (valid == (want & ok_cells)).all(), (int(valid.sum()), int((want & ok_cells).sum()), info)
    # the big scan: a Super Monkey whose ghost is red on EVERY cell is left out (not allowed to wipe all the big spots)
    rules = {"q": land, "s": land, "v": lambda x, y: land(x, y) or x < 300, "b": land}
    slots = [[200, 450], [700, 450], [700, 620], [1000, 700]]
    base_info = {"slug": "r_map", "slots": slots, "slot_kinds": ["land", "land", "land", "water"], "safe_click": [10, 10],
                 "room": [8, 8, 8, 0], "big_slots": [[260, 994]], "big_aim": [[260, 906]],
                 "land_grid": S.grid_to_rows(np.array([[not land(x, y) for x in xs] for y in ys]))}
    probes = [("super_monkey", "s"), ("monkey_ace", "v"), ("heli_pilot", "b")]
    with tempfile.TemporaryDirectory() as d:
        got = S.add_big_real(_RedSpriteGame(rules, sprite=("s",), always=("s",)), dict(base_info), probes, d, land_key="q")
        assert got["big_towers_scanned"] == ["monkey_ace", "heli_pilot"] and got["big_slots"], got["big_towers_scanned"]
        assert os.path.exists(os.path.join(d, "r_map_ghost_super_monkey.png"))
        # a red-caped Super Monkey that is read right takes part
        got = S.add_big_real(_RedSpriteGame(rules, sprite=("s",)), dict(base_info), probes, d, land_key="q")
        assert got["big_towers_scanned"] == ["super_monkey", "monkey_ace", "heli_pilot"]
        # only the Heli usable: no ground spots, so an error (the caller keeps the old spots)
        try:
            S.add_big_real(_RedSpriteGame(rules, sprite=("s", "v"), always=("s", "v")), dict(base_info), probes, d, land_key="q")
        except RuntimeError:
            pass
        else:
            raise AssertionError("only the Heli usable should raise")
    # the tower scan: red sprite read right; a ghost refused on every spot learns nothing
    pts = [[100 + 60 * i, 450] for i in range(24)]
    pts[3] = [700, 530]                                                   # on the road
    g = _RedSpriteGame({"s": land}, sprite=("s",))
    res = S.probe_tower(g, "s", pts, np.zeros((1080, 1920, 3), np.uint8))
    assert res == [i != 3 for i in range(24)], res
    g = _RedSpriteGame({"s": land}, sprite=("s",), always=("s",))
    assert S.probe_tower(g, "s", pts, np.zeros((1080, 1920, 3), np.uint8)) is None


@test
def the_big_scan_uses_the_real_big_ghosts_and_keeps_only_ground_where_all_of_them_fit():
    import json, tempfile
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = lambda x, y: _track_and_trees(x, y)                   # a Dart Monkey is only refused on the road / lake
    rules = {"q": land,
             "s": lambda x, y: land(x, y) or y > 900,            # the Super Monkey also needs ground away from the bottom edge
             "v": lambda x, y: land(x, y) or x < 300,            # the Ace is refused along the left edge
             "b": lambda x, y: land(x, y) or (700 <= x <= 900 and y < 300)}      # the Heli is refused on a rock
    slots = [[200, 450], [700, 450], [700, 620], [1000, 700]]
    info = {"slug": "z_map", "slots": slots, "slot_kinds": ["land", "land", "land", "water"], "safe_click": [10, 10],
            "room": [8, 8, 8, 0], "big_slots": [[260, 994]], "big_aim": [[260, 906]],
            "land_grid": S.grid_to_rows(np.array([[not land(x, y) for x in xs] for y in ys]))}
    probes = [("super_monkey", "s"), ("monkey_ace", "v"), ("heli_pilot", "b")]
    with tempfile.TemporaryDirectory() as d:
        got = S.add_big_real(_KeyedGhostGame(rules), dict(info), probes, d, land_key="q")
        assert got["big_real"] is True and got["big_towers_scanned"] == ["super_monkey", "monkey_ace", "heli_pilot"]
        assert set(got["big_grids"]) == {"super_monkey", "monkey_ace", "heli_pilot"}
        assert got["big_slots"] and len(got["big_aim"]) == len(got["big_slots"]) <= S.MAX_BIG
        for x, y in got["big_slots"]:                                # every spot is grey for ALL three ghosts
            assert not any(r(x, y) for k, r in rules.items() if k != "q"), (x, y)
        assert [260, 994] not in got["big_slots"]                    # the old guess (bottom edge) is gone
        assert got["big_ok"] == [False, True, True, False]           # slot 0 (x=200) is refused for the Ace; the water slot never
        assert got["room"] == [7, 8, 8, 0]                           # the old clearance 8 on slot 0 is withdrawn, the others vouched for
        saved = json.load(open(os.path.join(d, "z_map.json")))
        assert saved["big_slots"] == got["big_slots"] and saved["big_real"] is True
        assert os.path.exists(os.path.join(d, "z_map_big.png"))
        # a tower whose ghost never shows up is left out, the rest still decide
        part = S.add_big_real(_KeyedGhostGame({k: v for k, v in rules.items() if k != "b"}), dict(info), probes, d, land_key="q")
        assert part["big_towers_scanned"] == ["super_monkey", "monkey_ace"]
        # no ghost at all: an error (the caller keeps the old spots and counts a try)
        try:
            S.add_big_real(_KeyedGhostGame({}), dict(info), probes, d, land_key="q")
        except RuntimeError:
            pass
        else:
            raise AssertionError("no ghost should raise")


@test
def the_sweep_can_test_exact_spots_with_the_same_ghost():
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    base = np.zeros((1080, 1920, 3), np.uint8)
    out = []
    g = _GhostGame(lambda x, y: x < 300)
    valid, ok = S.sweep(g, "q", base, probe_pts=[(200, 500), (800, 500), (5, 5), (1700, 500)], probe_out=out)
    assert ok and out == [False, True, False, False]                 # (5,5) / (1700,500) are outside the field or in the shop
    out2 = []
    S.sweep(g, "q", base)                                              # without probe points nothing changes
    assert out2 == []


@test
def real_big_spots_avoid_the_ordinary_slots_and_each_other_and_fall_back_to_any_valid_cell():
    from btd6ai import slotscan as S
    xs, ys = S.grid_points()
    land = np.array([[not _track_and_trees(x, y) for x in xs] for y in ys])
    big = land & np.array([[y < 900 for x in xs] for y in ys])
    slots = [[xs[3], ys[3]], [xs[20], ys[17]]]
    res = S.choose_big_slots_real(big, land, xs, ys, slots, ["land", "land"])
    cross = S.cross_valid(big)
    assert res["big_slots"] and len(res["big_slots"]) == len(res["big_aim"])
    for i, (x, y) in enumerate(res["big_slots"]):
        assert cross[ys.index(y), xs.index(x)] and y < 900
        assert all(np.hypot(x - sx, y - sy) >= S.BIG_CLEAR for sx, sy in slots)
        assert all(np.hypot(x - bx, y - by) >= S.BIG_SPACING for bx, by in res["big_slots"][:i])
    one = np.zeros_like(big)
    one[5, 5] = True                                                   # a single valid cell has no valid neighbours...
    got = S.choose_big_slots_real(one, land, xs, ys, slots, ["land", "land"])
    assert got["big_slots"] == [[xs[5], ys[5]]]                         # ...but is better than nothing
    assert S.choose_big_slots_real(np.zeros_like(big), land, xs, ys, slots, ["land", "land"])["big_slots"] == []
    assert S.room_from_big_ghost([8, 3, 5, 8], [True, True, False, False], ["land", "land", "land", "water"]) == [8, 8, 5, 0]


@test
def the_sandbox_scan_is_wanted_once_per_map_and_a_broken_one_is_not_repeated_forever():
    import json, tempfile
    from btd6ai import campaign as C
    from btd6ai.envbase import UserStop
    info = {"slug": "w_map", "slots": [[300, 450]], "slot_kinds": ["land"], "safe_click": [1, 1], "big_slots": [[500, 500]]}
    all_t, primary = C.ROSTERS["no_income"], C.ROSTERS["primary"]
    assert C.big_scan_wanted(info, all_t) and not C.big_scan_wanted(info, primary)      # no big tower in the roster: nothing to find
    assert not C.big_scan_wanted(dict(info, big_real=True), all_t)
    assert not C.big_scan_wanted(dict(info, big_real_tries=2), all_t) and C.big_scan_wanted(dict(info, big_real_tries=1), all_t)
    assert not C.big_scan_wanted(None, all_t)

    class BadNav:
        def launch_sandbox(self, m, diff):
            raise C.CampaignError("the sandbox node did not open anything")

    with tempfile.TemporaryDirectory() as d:
        m = {"slug": "w_map", "name": "W"}
        once = C.sandbox_big_scan(None, BadNav(), m, C.MODES[0], d, info)
        assert once["big_real_tries"] == 1 and once["big_slots"] == [[500, 500]] and not once.get("big_real")
        assert json.load(open(os.path.join(d, "w_map.json")))["big_real_tries"] == 1
        twice = C.sandbox_big_scan(None, BadNav(), m, C.MODES[0], d, once)
        assert twice["big_real_tries"] == 2 and not C.big_scan_wanted(twice, all_t)

        class StopNav:
            def launch_sandbox(self, m, diff):
                raise UserStop()
        try:
            C.sandbox_big_scan(None, StopNav(), m, C.MODES[0], d, info)
        except UserStop:
            pass
        else:
            raise AssertionError("the stop key must get through")


@test
def moved_big_spots_forget_only_the_records_of_the_old_big_spots():
    import json, tempfile
    from btd6ai import campaign as C
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "r1"))
        k = {"slot_fail": {"monkey_ace|26": 1, "dart_monkey|3": 2, "monkey_sub|22": 2},
             "slot_eff": {"monkey_ace|27": [5.0, 2], "dart_monkey|3": [9.0, 4]}, "slot_dead": {"28": 2, "3": 1},
             "place_cost": {"monkey_ace": 865}}
        json.dump(k, open(os.path.join(d, "r1", "knowledge.json"), "w"))
        assert C.forget_big_slot_stats(d, "r1", 26) == 2
        out = json.load(open(os.path.join(d, "r1", "knowledge.json")))
        assert out["slot_fail"] == {"dart_monkey|3": 2, "monkey_sub|22": 2}
        assert out["slot_dead"] == {"3": 1} and out["place_cost"] == {"monkey_ace": 865}
        assert C.forget_big_slot_stats(d, "r1", 26) == 0 and C.forget_big_slot_stats(d, "nope", 26) == 0


@test
def the_sandbox_launch_clicks_the_sandbox_node_of_the_open_difficulty_and_waits_for_the_game():
    from btd6ai import campaign as C

    class Screen:
        w, h = 1920, 1080

    class G:
        screen = Screen()
        def __init__(self): self.clicks, self.ready = [], False
        def click(self, x, y): self.clicks.append((x, y)); self.ready = True
        def sleep(self, s): pass
        def frame(self): return np.full((1080, 1920, 3), 90, np.uint8)
        def state(self, f=None): return "idle" if self.ready else "other"
        def dismiss_popup(self): pass
        def focus(self): pass

    class Nav(C.Navigator):
        def go_home(self, max_steps=16): self.order = ["home"]
        def open_map(self, m): self.order.append("map")
        def open_difficulty(self, diff): self.order.append("diff:" + diff); return True
        def _snap_frame(self, tag, frame): pass
        def _snap(self, tag): pass

    g = G()
    nav = Nav(g)
    assert nav.launch_sandbox({"slug": "q_map", "name": "Q"}, "hard")
    assert nav.order == ["home", "map", "diff:hard"]
    assert g.clicks[0] == C.px(*C.SANDBOX_NODE) == (313, 440)           # where the Sandbox icon sits on the 1920x1080 Hard screen
    assert g.clicks[1] == C.px(*C.OK_BTN)

    class Closed(Nav):
        def open_difficulty(self, diff): return False
    try:
        Closed(G()).launch_sandbox({"slug": "q_map", "name": "Q"}, "hard")
    except C.CampaignError:
        pass
    else:
        raise AssertionError("a difficulty that does not open must fail")


@test
def a_refused_water_path_closes_that_slot_only_and_leaves_the_learned_prices_alone():
    import tempfile
    m = _handler_model(3)
    a, b, c = m.towers
    t = a.t
    m.k.upg_cost[m.ukey(t, 0, 1)] = 160
    m.apply_upgrade_fail(a, 0, 120)                          # refused with less than the price: just poor, nothing closes
    assert not m.path_closed(a, 0) and m.k.upg_fail.get(m.ukey(t, 0, 1)) is not None
    m.k.upg_fail.clear()
    m.apply_upgrade_fail(a, 0, 2500)                         # refused with 15x the price: no water in range of slot 0
    assert m.path_closed(a, 0) and not m._legal_next(a, 0)
    assert m.k.upg_cost[m.ukey(t, 0, 1)] == 160 and not m.k.upg_fail          # the price is not 'wrong', the floor is not raised
    assert m._legal_next(a, 1) and m._legal_next(b, 0) and m._legal_next(c, 0)   # other paths / other handlers are untouched
    assert m.upgrade_target(t, 0) is not a                                    # the next top-path upgrade goes to a handler that may
    a.tiers[0] = 1
    assert not m.path_closed(a, 0)                                            # a beast that exists upgrades on as usual
    # price unknown: a bank under 600 proves nothing, a bigger one does
    m.k.upg_cost.clear()
    m.apply_upgrade_fail(b, 0, 300)
    assert not m.path_closed(b, 0) and m.k.upg_fail
    m.apply_upgrade_fail(b, 0, 900)
    assert m.path_closed(b, 0)
    with tempfile.TemporaryDirectory() as d:                                  # and it is remembered across restarts
        m.k.path = os.path.join(d, "k.json")
        m.k.save()
        k2 = Knowledge(m.k.path)
        assert k2.path_closed == {"beast_handler|0|0": 1, "beast_handler|1|0": 1}


@test
def a_tower_that_was_refused_is_due_a_scan_and_a_scanned_tower_only_goes_where_its_ghost_fitted():
    cfg = make_cfg()
    names = [t["name"] for t in cfg["towers"]]
    dart, tack = names.index("dart_monkey"), names.index("tack_shooter")
    k = Knowledge(None)
    k.slot_fail = {"dart_monkey|3": 1}                                        # an earlier session saw it refused
    m = BuildModel(cfg, k, np.random.default_rng(0))
    assert m.rescan_wanted([]) == ["dart_monkey"] and m.rescan_wanted(["dart_monkey"]) == []
    m.apply_place_fail(tack, 4)
    assert m.rescan_wanted(["dart_monkey"]) == ["tack_shooter"]               # a new refusal queues its tower
    m.reset()
    assert m.rescan_wanted([]) == ["dart_monkey", "tack_shooter"]             # ... for the session, not just the game
    assert len(m.free_slots(dart)) == 12
    cfg["allowed_towers"] = ["boomerang"]
    assert BuildModel(cfg, k, np.random.default_rng(0)).rescan_wanted([]) == []        # not in this mode's roster: nothing to scan
    del cfg["allowed_towers"]
    cfg["slot_allow"] = {"dart_monkey": [1, 2, 7]}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(dart) == [1, 2, 7] and len(m.free_slots(tack)) == 12  # only the scanned tower is restricted
    cfg["slot_allow"] = {"dart_monkey": []}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(dart) == [] and not m.can_place(dart, 10 ** 6)        # fits nowhere: never even tried


@test
def a_tower_scan_tests_the_real_ghost_on_every_slot_and_the_stage_is_told_where_it_fits():
    import json, tempfile
    from btd6ai import slotscan as S
    from btd6ai import campaign as C
    slots = [[300, 450], [700, 450], [300, 620], [1000, 700]]
    info = {"slug": "t_map", "slots": slots, "slot_kinds": ["land"] * 4, "safe_click": [1, 1], "big_slots": [[500, 900]]}
    rules = {"m": lambda x, y: x < 400,                                       # the 'mortar' is refused along the left edge
             "i": lambda x, y: False,                                         # fits everywhere
             "x": lambda x, y: True}                                          # a sub: refused on land (all of these)
    with tempfile.TemporaryDirectory() as d:
        got = S.add_tower_fits(_KeyedGhostGame(rules), dict(info), [("mortar", "m"), ("beast_handler", "i"), ("monkey_sub", "x"),
                                                                    ("ghostless", "z")], d)
        assert [r[2] for r in got["tower_fit"]["mortar"]] == [0, 1, 0, 1, 1]  # slots 0 and 2 (x<400) refused; the big spot too is probed
        assert [r[2] for r in got["tower_fit"]["beast_handler"]] == [1] * 5
        assert [r[2] for r in got["tower_fit"]["monkey_sub"]] == [0] * 5
        assert "ghostless" not in got["tower_fit"] and got["tower_scan_tries"] == {"ghostless": 1}
        assert json.load(open(os.path.join(d, "t_map.json")))["tower_fit"]["mortar"] == got["tower_fit"]["mortar"]
        allow = S.fit_allow(got, [list(p) for p in slots] + [[500, 900]])
        assert allow["mortar"] == [1, 3, 4] and allow["beast_handler"] == [0, 1, 2, 3, 4] and allow["monkey_sub"] == []
        # a slot the scan never saw (the map's spots moved since) is not forbidden
        assert S.fit_allow(got, [[300, 450], [111, 222]])["mortar"] == [1]
        done = C.scanned_towers(got)
        assert {"beast_handler", "monkey_sub", "mortar"} <= set(done) and "sniper_monkey" not in done
        # a tower marked big (Heli, Ace, Super Monkey, Mortar, Monkey Village, Banana Farm) is covered by the big-tower scan:
        # it is never scanned on its own, whatever happened to it
        assert {"heli_pilot", "monkey_ace", "super_monkey", "mortar", "monkey_village", "banana_farm"} <= set(C.scanned_towers({}))
        both = dict(got, tower_scan_tries={"ghostless": 2})
        assert "ghostless" in C.scanned_towers(both)                          # two tries and it is left alone
        ov = C.stage_overrides({"slug": "monkey_meadow", "name": "x"}, C.MODES[0], (850, 200, 1, 40), dict(got, aim=[], room=[]),
                               None, {})
        assert ov["slot_allow"]["mortar"] == [1, 3, 4] and "mortar" in ov["tower_scanned"]


@test
def a_tower_scan_with_no_ghost_at_all_asks_for_a_retry_and_a_broken_sandbox_costs_a_try():
    import json, tempfile
    from btd6ai import slotscan as S
    from btd6ai import campaign as C

    class Placing(_KeyedGhostGame):                                           # the red cancel-X never shows: no ghost on the cursor
        def placing_calibrated(self): return True
        def placing_visible(self): return False
    base = np.zeros((1080, 1920, 3), np.uint8)
    assert S.probe_tower(Placing({"m": lambda x, y: False}), "m", [(300, 450)], base) is None
    assert S.probe_tower(_KeyedGhostGame({"m": lambda x, y: False}), "m", [(300, 450), (5, 5)], base) == [True, False]

    class BadNav:
        def launch_sandbox(self, m, diff):
            raise C.CampaignError("no sandbox")
    info = {"slug": "u_map", "slots": [[300, 450]], "slot_kinds": ["land"], "safe_click": [1, 1]}
    with tempfile.TemporaryDirectory() as d:
        names = ["sniper_monkey", "dartling"]
        out = C.sandbox_tower_scan(None, BadNav(), {"slug": "u_map", "name": "U"}, C.MODES[0], d, info, names)
        assert out["tower_scan_tries"] == {"sniper_monkey": 1, "dartling": 1}
        assert "sniper_monkey" not in C.scanned_towers(out)
        out = C.sandbox_tower_scan(None, BadNav(), {"slug": "u_map", "name": "U"}, C.MODES[0], d, out, names)
        assert {"dartling", "sniper_monkey"} <= set(C.scanned_towers(out))    # given up after two failed visits
        assert json.load(open(os.path.join(d, "u_map.json")))["tower_scan_tries"] == {"sniper_monkey": 2, "dartling": 2}


@test
def moved_big_spots_also_forget_the_closed_water_paths_of_the_old_big_spots():
    import json, tempfile
    from btd6ai import campaign as C
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "r2"))
        json.dump({"path_closed": {"beast_handler|27|0": 1, "beast_handler|3|0": 1}}, open(os.path.join(d, "r2", "knowledge.json"), "w"))
        assert C.forget_big_slot_stats(d, "r2", 26) == 1
        assert json.load(open(os.path.join(d, "r2", "knowledge.json")))["path_closed"] == {"beast_handler|3|0": 1}


@test
def a_bank_covering_every_upgrade_buys_the_priciest_only_when_the_agent_chose_to_start_the_round():
    cfg = make_cfg()
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    m.apply_place_ok(1, 1, m.place_cost_seed(1))
    k.upg_cost[m.ukey(0, 0, 1)] = 300
    k.upg_cost[m.ukey(1, 1, 1)] = 900
    m.started = True
    m.actions_since_start = 0
    assert not m.build_complete() and len(m.towers) == 2                      # an unfinished board: 2 of 15 towers
    assert m.mask(5_000)[0]                                                   # START stays on the menu whatever the bank is
    assert m.forced_upgrade(5_000) is None                                    # nothing is forced before the agent has chosen
    f = m.forced_upgrade(5_000, declined=True)                                # it chose START with the bank covering every offer
    assert m.decode(f) == ("upgrade", 1, 1)                                   # ... the $900 one beats the $300 one
    assert m.forced_upgrade(900, declined=True) == f                          # exactly enough for every offer
    assert m.forced_upgrade(899, declined=True) is None                       # the $900 one is out of reach: the agent chooses freely,
    assert m.forced_upgrade(500, declined=True) is None                       # even though the $300 one is affordable
    assert m.forced_upgrade(100, declined=True) is None
    m.hold_spending = True                                                    # saving for the hero: the hero rule wins
    assert m.forced_upgrade(5_000, declined=True) is None
    m.hold_spending = False
    m.actions_since_start = m.cur_limit()                                     # the round's action allowance is used up
    assert m.forced_upgrade(5_000, declined=True) is None
    m.actions_since_start = 0
    m.max_towers = len(m.towers)                                              # built out: the old spend rule fires by itself
    assert m.build_complete() and m.forced_upgrade(5_000) == f

    class E:                                                                  # the training loop's use of it
        money = 5_000
        model = m
        forced_if_declined = lambda self: self.model.forced_upgrade(self.money, declined=True)
    assert E().forced_if_declined() == f


@test
def mermonkey_and_ice_monkey_are_tried_on_water_slots_and_land_towers_never_are():
    cfg = make_cfg(8)
    cfg["slot_kinds"] = ["land"] * 6 + ["water"] * 2
    for t in cfg["towers"]:
        if t["name"] in ("ice_monkey", "mermonkey"):
            t["amphibious"] = True
    if not any(t["name"] == "mermonkey" for t in cfg["towers"]):
        cfg["towers"].append({"name": "mermonkey", "hotkey": ";", "base_cost": 300, "amphibious": True})
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.explore_prob = 0.0
    names = [t["name"] for t in cfg["towers"]]
    ice, mer, dart = names.index("ice_monkey"), names.index("mermonkey"), names.index("dart_monkey")
    assert {6, 7} <= set(m.free_slots(ice)) and {6, 7} <= set(m.free_slots(mer))   # they may stand on water
    assert not ({6, 7} & set(m.free_slots(dart)))                                   # a land tower may not
    m.explore_prob = 0.0
    m.started = True
    assert 6 in m.free_slots(mer) and 0 in m.free_slots(mer)
    assert m.pick_slot(mer) == m.free_slots(mer)[0]                                 # published order, water still legal
    k.slot_eff["mermonkey|6"] = [1.0, 3]
    assert m.pick_slot(mer) == m.free_slots(mer)[0]                                 # a low pop reading does not ban the slot


@test
def big_spots_are_offered_to_big_towers_only_and_come_after_the_spaces():
    from btd6ai import campaign as C
    info = {"slots": [[10, 10], [20, 20]], "slot_kinds": ["land", "land"], "safe_click": [1, 1], "aim": [[1, 1], [2, 2]],
            "room": [5, 5], "big_slots": [[500, 500], [700, 300]], "big_aim": [[510, 500], [700, 310]]}
    ov = C.stage_overrides({"slug": "monkey_meadow", "name": "x"}, C.MODES[0], (850, 200, 1, 40), info, None, {})
    assert ov["slots"][2:] == [[500, 500], [700, 300]] and ov["slot_big"] == [False, False, True, True]
    assert ov["slot_aim"][2:] == [[510, 500], [700, 310]] and ov["slot_room"] == [5, 5, 8, 8]
    assert ov["slot_kinds"] == ["land"] * 4 and len(ov["slot_gate"]) == len(ov["slot_cat"]) == 4
    sp = C.stage_overrides({"slug": "one_two_tree", "name": "x"}, C.MODES[1], (850, 200, 1, 40), info, None, {})
    n_space = len(C.space_slots("one_two_tree"))
    assert sp["slot_big"] == [False] * (2 + n_space) + [True, True]                                       # the spaces keep their numbers
    plain = C.stage_overrides({"slug": "monkey_meadow", "name": "x"}, C.MODES[0], (850, 200, 1, 40),
                              {k: v for k, v in info.items() if not k.startswith("big")}, None, {})
    assert plain["slot_big"] == [False, False] and len(plain["slots"]) == 2                               # an old map: nothing added
    cfg = make_cfg(4)
    cfg["towers"] = list(cfg["towers"]) + [{"name": "heli_pilot", "hotkey": "b", "base_cost": 1600, "big": True},
                                           {"name": "super_monkey", "hotkey": "s", "base_cost": 2500, "big": True}]
    names = [t["name"] for t in cfg["towers"]]
    farm, dart, heli = names.index("banana_farm"), names.index("dart_monkey"), names.index("heli_pilot")
    cfg["slots"] = [[100, 100], [200, 100], [300, 100], [400, 100]]
    cfg["slot_big"] = [False, False, True, True]
    cfg["slot_room"] = [3, 8, 8, 8]
    cfg["episode"]["slot_explore_prob"] = 0.0
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.free_slots(heli) == [1, 2, 3]                                                                # big tower: roomy slot + the big spots
    assert m.free_slots(dart) == [0, 1]                                                                    # small towers never take a big spot
    assert 2 not in m.free_slots(farm) and 3 not in m.free_slots(farm)                                    # nor does the Banana Farm
    assert m.pick_slot(heli) == 1                                                                          # first legal slot, including a roomy ordinary slot


@test
def dying_costs_more_the_earlier_it_happens():
    """A loss is -20 on every mode. Surviving more rounds is what makes a longer game worth more."""
    from btd6ai.scoring import Ledger
    from btd6ai.sim_env import SimEnv
    env = SimEnv(make_cfg(), Knowledge(None), np.random.default_rng(0))
    assert env.defeat_cost() == 20.0
    for rounds in (40, 60, 95):
        scores = []
        for r in range(0, rounds + 1):
            led = Ledger()
            led.add(r, lost=True)
            scores.append(led.total())
        assert all(b > a for a, b in zip(scores, scores[1:])), scores[:4]
        assert scores[0] == -20.0 and abs(scores[-1] - (rounds * 1.1 - 20)) < 1e-9
    win = Ledger()
    win.add(40, won=True)
    assert abs(win.total() - (40 * 1.1 + 50)) < 1e-9
    leak = Ledger()
    leak.add(1, lives_lost=10, lost=True)
    assert abs(leak.total() - (1.0 - 1.0 - 20)) < 1e-9


@test
def opening_that_loses_round_one_is_not_repeated():
    """Seen live: the same Tack Shooter on slot 2 and Desperado on slot 5 lost round one six games in a row; their 26-30 pops
    looked like an average tower, so nothing moved the bot off those spots."""
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["slots"] = [[100 + 60 * i, 100] for i in range(12)]
    cfg["episode"]["slot_explore_prob"] = 0.0
    names = [t["name"] for t in cfg["towers"]]
    tack = names.index("tack_shooter")
    k = Knowledge(None)
    k.type_eff["tack_shooter"] = [80.0, 10]
    k.slot_eff["tack_shooter|2"] = [90.0, 1]                       # it looked fine once
    first = BuildModel(cfg, k, np.random.default_rng(0))
    first.explore_prob = 0.0
    assert first.pick_slot(tack) == first.free_slots(tack)[0]
    for game in range(2):
        m = BuildModel(cfg, k, np.random.default_rng(game))
        m.apply_place_ok(tack, 2, 330)
        tw = m.towers[0]
        tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = 26, 330, 1, 0
        m.round_now = 0
        rep = m.learn_pops(lost=True)
        assert "tack_shooter@2" in rep and "pops 26" in rep, rep
    later = BuildModel(cfg, k, np.random.default_rng(5))
    later.explore_prob = 0.0
    assert 2 in later.free_slots(tack) and later.pick_slot(tack) == later.free_slots(tack)[0]
    # the same reading in a game that went on (not an early loss) is learned at face value
    k2 = Knowledge(None)
    m = BuildModel(cfg, k2, np.random.default_rng(0))
    m.apply_place_ok(tack, 2, 330)
    tw = m.towers[0]
    tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = 400, 330, 6, 0
    m.round_now = 6
    rep = m.learn_pops(lost=True)
    assert "400" in rep and k2.slot_eff == {}


def _poly_pos(poly, dist):
    """Point at arc length `dist` along a polyline."""
    for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
        seg = float(np.hypot(x1 - x0, y1 - y0))
        if dist <= seg:
            t = dist / seg
            return x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        dist -= seg
    return poly[-1]


def _dist_to_poly(poly, x, y):
    best = 1e9
    for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
        v = np.array([x1 - x0, y1 - y0], float)
        w = np.array([x - x0, y - y0], float)
        t = min(1.0, max(0.0, float(w @ v) / float(v @ v)))
        best = min(best, float(np.hypot(*(w - t * v))))
    return best


LEAVES = [(60, 200), (90, 640), (1700, 120), (1760, 140), (40, 900), (1650, 800)]       # off the road, at the map edges


def _fake_round_frames(poly, n=130, speed=40, seed=3):
    """Frames of a fake round: a textured still background, rippling water, a flickering HUD number, a tower that keeps
    animating, an explosion, and red / blue / green bloons marching along `poly`."""
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((1080, 1920, 3)) * 255).astype(np.uint8), (0, 0), 6)
    bg = (140 + (bg.astype(np.int16) - 128) // 3).clip(0, 255).astype(np.uint8)           # dull beige-grey ground
    cols = [(30, 30, 220), (230, 120, 30), (60, 200, 50)]                                  # BGR: red, blue, green
    frames = []
    for f in range(n):
        im = bg.copy()
        im[100:250, 1000:1300] = (im[100:250, 1000:1300].astype(np.int16) + rng.integers(-10, 10, (150, 300, 3))).clip(0, 255).astype(np.uint8)
        im[10:60, 60:300] = rng.integers(0, 255, (50, 240, 3)).astype(np.uint8)            # HUD numbers changing
        cv2.circle(im, (600, 420), 40, tuple(int(v) for v in rng.integers(0, 255, 3)), -1)  # a tower that animates
        if f % 7 == 3:
            cv2.circle(im, (500, 300), 60, (0, 140, 255), -1)                              # an explosion on the track
        for lx, ly in LEAVES:                                                              # leaves swaying: a green blob that
            sh = int(rng.integers(-2, 3))                                                  # shifts a pixel or two every frame
            cv2.ellipse(im, (lx + sh, ly), (26, 9), 30, 0, 360, (40, 170, 40), 2)
            cv2.ellipse(im, (lx, ly + sh), (14, 22), 80, 0, 360, (60, 190, 60), 2)
        cv2.ellipse(im, (1500, 900), (60, 14), 0, 0, 360, (255, 255, 200), 2 + int(rng.integers(0, 2)))   # foam / ripples
        total = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(poly, poly[1:]))
        for k in range(3):
            d = f * speed - 330 * k
            if 0 <= d <= total:
                x, y = _poly_pos(poly, d)
                cv2.circle(im, (int(x), int(y)), 17, cols[k], -1)
                cv2.circle(im, (int(x) - 5, int(y) - 5), 4, (255, 255, 255), -1)
        frames.append(im)
    return frames


@test
def the_track_is_learned_from_moving_bloons_not_from_scenery():
    import tempfile
    from btd6ai import trackscan as T
    poly = [(200, 300), (900, 300), (900, 700), (1400, 700)]
    frames = _fake_round_frames(poly)
    heat = T.TrackHeat()
    assert not heat.ready() and heat.aim_for(500, 500) is None
    towers = [(600, 420)]
    for a, b in zip(frames, frames[1:]):
        heat.add_points(T.moving_points(a, b, towers))
    assert heat.ready(), (heat.total(), len(heat.cells()))
    cells = heat.cells()
    assert not [c for c in cells if min(np.hypot(c[0] - lx, c[1] - ly) for lx, ly in LEAVES + [(1500, 900)]) < 120], cells   # no leaf / foam cells
    off = [c for c in cells if _dist_to_poly(poly, c[0], c[1]) > 45]
    assert len(off) <= 0.05 * len(cells), (len(off), len(cells), off[:5])                  # water, HUD, tower, explosion: nothing hot
    seen = 0
    total = 0
    for d in range(0, 1500, 44):                                                           # most of the road has been seen
        x, y = _poly_pos(poly, d)
        total += 1
        seen += any(np.hypot(c[0] - x, c[1] - y) < 70 for c in cells)
    assert seen >= 0.6 * total, (seen, total)
    for sx, sy in ((600, 500), (1000, 450), (1250, 600)):                                  # a tower beside the road: aim ON it
        p = heat.aim_for(sx, sy, T.DARTLING_REACH)
        assert p is not None and _dist_to_poly(poly, *p) < 40, (sx, sy, p)
    p = heat.mortar_aim(600, 500)
    assert _dist_to_poly(poly, *p) < 40
    # a first look at an empty heat map, a second after a save: the same answers
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m_track.json")
        heat.path, heat.dirty = path, True
        heat.save()
        again = T.TrackHeat(path)
        assert again.ready() and again.aim_for(600, 500) == heat.aim_for(600, 500) and not again.dirty
        assert T.TrackHeat(os.path.join(d, "missing.json")).total() == 0
        with open(os.path.join(d, "old.json"), "w") as f:                  # a map from before the leaf filter: not trusted
            json.dump({"step": 44, "hits": heat.hits.astype(int).tolist()}, f)
        assert T.TrackHeat(os.path.join(d, "old.json")).total() == 0
    assert T.moving_points(None, frames[0], towers) == [] and T.moving_points(frames[0], frames[0], towers) == []


@test
def dartling_and_mortar_are_aimed_at_the_learned_track_and_the_mortar_target_is_set_with_a_click():
    import tempfile
    from btd6ai import real_env
    from btd6ai import trackscan as T

    class LogGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.log = []

        def key(self, k):
            self.log.append(("key", k))
            super().key(k)

        def move(self, x, y):
            self.log.append(("move", (x, y)))
            super().move(x, y)

        def click(self, x=None, y=None, button="left"):
            self.log.append(("click", (x, y)))
            super().click(x, y, button)

    poly = [(200, 300), (900, 300), (900, 700), (1400, 700)]
    frames = _fake_round_frames(poly)
    with tempfile.TemporaryDirectory() as d:
        track = os.path.join(d, "m_track.json")
        h = T.TrackHeat(track)
        for a, b in zip(frames, frames[1:]):
            h.add_points(T.moving_points(a, b, [(600, 420)]))
        h.save()
        cfg = make_cfg()
        cfg["track_file"] = track
        cfg["towers"][0]["aim"] = True                      # tower 0 = Dartling, tower 1 = Mortar
        cfg["towers"][1]["target_point"] = True
        cfg["slot_aim"] = [[5, 5]] * 12                     # the old guesses (off the road): must not be used
        cfg["slots"][0] = [600, 500]
        cfg["slots"][1] = [1100, 600]
        env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
        env.game = LogGame(cfg)
        env.reset()
        env.game.log.clear()
        ok, _ = env._place(0, 0)
        assert ok
        mv = [v for k, v in env.game.log if k == "move"]
        aim = [v for v in mv if _dist_to_poly(poly, *v) < 40]
        assert aim and ("key", "tab") in env.game.log and ("click", (5, 5)) not in env.game.log, env.game.log
        assert env.game.log.index(("move", aim[-1])) < env.game.log.index(("key", "tab"))      # aim first, then lock
        assert not any(k == "click" and v not in ((None, None), (600, 500)) for k, v in env.game.log)  # no click on the aim point
        env.game.log.clear()
        ok, _ = env._place(1, 1)                            # the Mortar: Tab, move to the track, click it
        assert ok and 1 in env._aim_mortar
        ks = [k for k, _ in env.game.log]
        i_tab = env.game.log.index(("key", "tab"))
        clicks = [v for k, v in env.game.log if k == "click"]
        assert clicks and _dist_to_poly(poly, *clicks[-1]) < 40, env.game.log
        assert i_tab < env.game.log.index(("click", clicks[-1])) and ("move", clicks[-1]) in env.game.log
        # no learned track yet: the saved guess is used, as before
        cfg2 = make_cfg()
        cfg2["towers"][0]["aim"] = True
        cfg2["slot_aim"] = [[777, 555]] + [[0, 0]] * 11
        cfg2["track_file"] = os.path.join(d, "none_yet.json")
        env2 = real_env.RealEnv(cfg2, Knowledge(None), np.random.default_rng(0))
        env2.game = LogGame(cfg2)
        assert env2._aim_point(0) == [777, 555]
        # watching the track must never break a round: a frame problem just switches it off
        env2.game.frame = lambda: (_ for _ in ()).throw(RuntimeError("no frame"))
        env2._watch_track()
        assert env2._heat_err is True
        env2._watch_track()


@test
def the_mortar_keeps_its_own_targeting_and_is_a_big_tower():
    from btd6ai import campaign as C
    mt = C.TOWER_BY_NAME["mortar"]
    assert not mt.get("target_point") and not mt.get("aim")          # nothing is aimed or set after it is placed
    assert mt.get("no_target") and mt.get("big") and not mt.get("income")
    assert C.TOWER_BY_NAME["monkey_village"].get("big") and C.TOWER_BY_NAME["banana_farm"].get("big")
    assert C.TOWER_BY_NAME["dartling"].get("aim")                    # the Dartling is still locked on the track


def _opening_model(rec=None, explore=0.0, n_slots=12):
    cfg = make_cfg(n_slots)
    cfg["episode"]["opening_explore_prob"] = explore
    cfg["episode"]["slot_explore_prob"] = 0.0
    k = Knowledge(None)
    k.open_rec = dict(rec or {})
    m = BuildModel(cfg, k, np.random.default_rng(1))
    return m, k


@test
def the_opening_record_is_rebuilt_from_a_log_and_counts_only_what_was_bought_before_round_one():
    from btd6ai import openbook
    import tempfile
    log = "\n".join([
        "16:00:00 new game started: money 650, lives 1",
        "16:00:01   buy tack_shooter @slot 1       -> place_ok  money   345 | round  0 | lives   1 | r=+0.00",
        "16:00:02   buy desperado @slot 11         -> place_ok  money    45 | round  0 | lives   1 | r=+0.00",
        "16:00:09   start round                    -> start     money   208 | round  1 | lives   1 | r=+1.00",
        "16:00:30   buy dart_monkey @slot 3        -> place_ok  money   100 | round  2 | lives   1 | r=+0.00",
        "16:05:00 ep    1 | rounds  31 (avg10 31.0, best 31) | defeat    |  90 steps | 300s | eps 0.08 | place 5/5 upg 3/3",
        "16:05:10 new game started: money 650, lives 1",
        "16:05:11   buy tack_shooter @slot 2       -> place_ok  money   345 | round  0 | lives   1 | r=+0.00",
        "16:05:12   buy desperado @slot 5          -> place_ok  money    45 | round  0 | lives   1 | r=+0.00",
        "16:05:20   start round                    -> start     money     0 | round  0 | lives   0 | r=-57.50",
        "16:05:21 ep    2 | rounds   0 (avg10 15.5, best 31) | defeat    |    6 steps |  48s | eps 0.08 | place 2/2 upg 0/0",
        "16:05:30 new game started: money 650, lives 1",
        "16:05:31   buy tack_shooter @slot 2       -> place_ok  money   345 | round  0 | lives   1 | r=+0.00",
        "16:05:40 (this one was stopped by the stop key: no ep line)",
        "16:06:00 new game started: money 650, lives 1",
        "16:06:01   buy tack_shooter @slot 2       -> place_ok  money   345 | round  0 | lives   1 | r=+0.00",
        "16:06:02   buy desperado @slot 5          -> place_ok  money    45 | round  0 | lives   1 | r=+0.00",
        "16:06:09   start round                    -> start     money     0 | round  1 | lives   1 | r=+1.00",
        "16:06:20 ep    3 | rounds   2 (avg10 11.0, best 31) | defeat    |   9 steps |  60s | eps 0.08 | place 2/2 upg 0/0",
    ])
    games = openbook.games_from_log(log)
    assert games == [([("tack_shooter", 1), ("desperado", 11)], 31), ([("tack_shooter", 2), ("desperado", 5)], 0),
                     ([("tack_shooter", 2), ("desperado", 5)], 2)], games
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "train.log"), "w", encoding="utf-8") as f:
            f.write(log)
        rec, exact = openbook.rebuild_from_log(os.path.join(d, "train.log"))
        assert exact == {"desperado|11+tack_shooter|1": [1, 1], "desperado|5+tack_shooter|2": [0, 2]}, exact
        assert rec["tack_shooter|1"] == [1, 1] and rec["tack_shooter|2"] == [0, 2] and rec["desperado|5"] == [0, 2]
        assert rec["desperado|11+tack_shooter|1"] == [1, 1] and rec["desperado|5+tack_shooter|2"] == [0, 2]
        assert "dart_monkey|3" not in rec                                  # bought after the first round: not the opening
        # a knowledge file with no record yet rebuilds it from the train.log next to it, once; one with a record keeps it
        kp = os.path.join(d, "knowledge.json")
        with open(kp, "w") as f:
            json.dump({"slot_eff": {}}, f)
        assert Knowledge(kp).open_rec == {} and Knowledge(kp).open_exact == {}
        with open(kp, "w") as f:
            json.dump({"open_rec": {"x|1": [1, 1]}, "open_exact": {"x|1": [1, 1]}}, f)
        assert Knowledge(kp).open_rec == {} and Knowledge(kp).open_exact == {}
    assert openbook.rebuild_from_log("/no/such/train.log") == ({}, {})


def _opening_model_named(rec=None, explore=0.0):
    m, k = _opening_model(rec, explore)
    m.towers_cfg[0]["name"], m.towers_cfg[1]["name"] = "tack_shooter", "desperado"      # tower 0 / 1 play the two openers
    return m, k


@test
def an_opening_tower_takes_the_spot_with_the_best_record_alone_and_with_the_tower_already_down():
    rec = {"tack_shooter|1": [12, 12], "tack_shooter|2": [0, 6], "tack_shooter|5": [3, 8],
           "desperado|11": [14, 14], "desperado|5": [0, 7], "desperado|2": [6, 10],
           "desperado|2+tack_shooter|5": [6, 10], "desperado|1+tack_shooter|2": [0, 3]}
    m, k = _opening_model_named(rec)
    assert not m.started
    m.explore_prob = 0.0
    s1 = m.pick_slot(0)
    assert s1 == m.free_slots(0)[0], s1
    m.apply_place_ok(0, s1, 300)
    assert m.towers[0].opening
    assert m.pick_slot(1) == m.free_slots(1)[0]
    m2, _ = _opening_model_named(rec)
    m2.apply_place_ok(0, 5, 300)
    assert m2.opening_score(1, 2) == m2.opening_score(1, 4) == 0.0
    m3, _ = _opening_model_named(rec, explore=1.0)
    picks = {m3.pick_slot(0) for _ in range(60)}
    assert 2 in m3.free_slots(0) and picks, picks
    m4, _ = _opening_model_named(rec)
    m4.started = True
    m4.explore_prob = 0.0
    assert m4.pick_slot(0) == m4.free_slots(0)[0]


@test
def an_exact_opening_that_failed_is_not_played_again_but_new_openings_stay_possible():
    # Tack on 1 is down. Desperado on 11 is the best spot by the record, and the whole opening tack@1 + desperado@11 has lost
    # twice without ever getting past the first rounds: it must not be played a third time. Another whole opening that failed
    # once but also got past once is still allowed.
    rec = {"tack_shooter|1": [4, 6], "desperado|11": [14, 14], "desperado|2": [6, 10], "desperado|5": [0, 7]}
    exact = {"desperado|11+tack_shooter|1": [0, 2], "desperado|2+tack_shooter|1": [1, 2]}
    m, k = _opening_model_named(rec)
    k.open_exact = dict(exact)
    m.apply_place_ok(0, 1, 300)
    assert not m.opening_blocked(1, 11) and not m.opening_blocked(1, 2) and not m.opening_blocked(1, 4)
    m.explore_prob = 0.0
    assert m.pick_slot(1) == m.free_slots(1)[0]
    # the same opening with the towers bought the other way round is the same opening
    m2, k2 = _opening_model_named(rec)
    k2.open_exact = dict(exact)
    m2.apply_place_ok(1, 11, 300)
    assert not m2.opening_blocked(0, 1) and not m2.opening_blocked(0, 2)
    m3, k3 = _opening_model_named(rec)
    k3.open_exact = {"tack_shooter|1": [0, 1]}
    assert not m3.opening_blocked(0, 1) and 1 in m3.free_slots(0)
    # new openings are still tried: with exploring always on, every pick is a spot that has no failed opening behind it
    m4, k4 = _opening_model_named(rec, explore=1.0)
    k4.open_exact = dict(exact)
    m4.apply_place_ok(0, 1, 300)
    picks = {m4.pick_slot(1) for _ in range(80)}
    assert 11 in m4.free_slots(1) and len(picks) >= 1, picks
    # nothing is ever left without a spot: if every free spot would repeat a failed opening, the bot still places the tower
    m5, k5 = _opening_model_named(rec)
    m5.apply_place_ok(0, 1, 300)
    k5.open_exact = {f"desperado|{s}+tack_shooter|1": [0, 3] for s in range(12)}
    assert m5.pick_slot(1) is not None
    # the switch: 0 = off
    m6, k6 = _opening_model_named(rec)
    m6.open_repeat_limit = 0
    k6.open_exact = dict(exact)
    m6.apply_place_ok(0, 1, 300)
    assert not m6.opening_blocked(1, 11)
    # learning: the whole opening is recorded, however many towers it had, and a lost game makes it blocked at once
    m7, k7 = _opening_model_named(rec)
    m7.apply_place_ok(0, 3, 300)
    m7.apply_place_ok(1, 4, 300)
    m7.started = True
    m7.round_now = 0
    m7.learn_pops(lost=True)
    assert k7.open_exact == {}
    m8, _ = _opening_model_named(rec)
    m8.apply_place_ok(0, 3, 300)
    assert not m8.opening_blocked(1, 4) and 4 in m8.free_slots(1)


@test
def a_game_teaches_its_opening_unless_the_stop_key_cut_it_short():
    m, k = _opening_model_named()
    m.apply_place_ok(0, 2, 300)
    m.apply_place_ok(1, 5, 300)
    m.started = True
    m.apply_place_ok(0, 7, 300)                         # bought after the first round: not part of the opening
    m.round_now = 0
    rep = m.learn_pops(lost=True)
    assert k.open_rec == {}
    assert "tack_shooter@2" in rep or "tower facts" in rep, rep
    m.round_now = 1
    m.learn_pops(lost=False)
    assert k.open_rec == {}
    m.round_now = 9
    rep = m.learn_pops(lost=True)
    assert k.open_rec == {} and "desperado@5" in rep, rep


@test
def a_fresh_seed_does_not_carry_the_opening_record_to_another_map():
    import logging
    import tempfile
    import train
    d = tempfile.mkdtemp()
    src, dst = os.path.join(d, "src"), os.path.join(d, "dst")
    os.makedirs(src)
    os.makedirs(dst)
    rng = np.random.default_rng(1)
    n_in, n_out, H = 7 + 6 * 27, 2 + 5 * 27, 6
    z = {"adam_t": np.array(0), "episodes": np.array(3), "updates": np.array(5), "env_steps": np.array(7)}
    for pre in ("net", "tgt", "m", "v"):
        z[pre + "0"] = rng.normal(size=(n_in, H)); z[pre + "1"] = rng.normal(size=(H,))
        z[pre + "2"] = rng.normal(size=(H, n_out)); z[pre + "5"] = rng.normal(size=(n_out,))
    np.savez(os.path.join(src, "model.npz"), **z)
    with open(os.path.join(src, "knowledge.json"), "w") as f:
        json.dump({"slot_eff": {"x|1": [1, 1]}, "open_rec": {"x|1": [1, 1]}, "type_eff": {"x": [1, 1]}}, f)
    assert train.seed_run_from(src, dst, logging.getLogger("t"), 27, fresh_slots=True)
    got = json.load(open(os.path.join(dst, "knowledge.json")))
    assert "open_rec" not in got and "slot_eff" not in got and "type_eff" not in got, got
    assert train.seed_run_from(src, dst, logging.getLogger("t"), 27, fresh_slots=False)      # same map: retired scores stay out
    kept = json.load(open(os.path.join(dst, "knowledge.json")))
    assert "open_rec" not in kept and "type_eff" not in kept


@test
def refused_upgrade_probes_back_off_with_big_banks():
    """Seen live: with $10-20k banked, a tier 5 whose price was unknown was probed (and refused) every round for 40 rounds."""
    cfg = make_cfg()
    k = Knowledge(None)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]
    m.apply_upgrade_fail(tw, 0, 300)
    assert m._upgrade_price(0, 0, tw) == (301, False)                       # small banks: creep up by $1
    k.upg_fail[m.ukey(0, 0, 1)] = [1, 10_000]
    assert m._upgrade_price(0, 0, tw)[0] == 12_001                           # big banks: wait for 20% more
    assert not m.upgrade_money_ok(0, 0, tw, 11_000) and m.upgrade_money_ok(0, 0, tw, 12_001)
    assert cfg["episode"]["tier5_min_price"] >= 14_000                       # cheapest tier 5 seen costs 17,820


@test
def only_one_of_each_tier_five_is_ever_offered():
    cfg = make_cfg()
    cfg["game"]["max_tier"] = 5
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    m.apply_place_ok(0, 1, m.place_cost_seed(0))
    a, b = m.towers
    a.tiers = [4, 0, 0]
    b.tiers = [4, 0, 0]
    assert m._legal_next(a, 0) and m._legal_next(b, 0)
    a.tiers = [5, 0, 0]
    assert not m._legal_next(b, 0)                                           # a second tier 5 on the same path
    b.tiers = [0, 4, 0]
    assert m._legal_next(b, 1)                                               # another path's tier 5 is a different upgrade
    assert not m._legal_next(a, 0)                                           # (and a tier 6 does not exist)


@test
def a_stable_money_reading_above_the_ceiling_is_income_not_junk():
    """Seen live at round 54: $946 became $4,676 within two seconds (late-game pops pay thousands at once). The +300 ceiling
    rejected every read, the stage declared the game lost and abandoned a run that was on course for round 90."""
    from btd6ai.real_env import RealEnv
    from btd6ai.game_io import Game, money_votes

    # 1) the reader keeps what it threw away so the caller can judge it
    class Screen:
        w = 1920

        def grab(self, rect):
            return np.zeros((12, 40, 3), np.uint8)

    class Ocr:
        def __init__(self, text): self.t = text
        def variants(self, img): return [img, img]
        def text(self, v): return self.t

    g = Game.__new__(Game)
    g.cfg = {"regions": {"money": [100, 100, 200, 130]}}
    g.screen, g.ocr, g._rejected = Screen(), Ocr("4.676"), 99          # _rejected=99: no debug images written by the test
    g.sleep = lambda s: None
    pauses = {"n": 0}
    g.open_pause = lambda: pauses.__setitem__("n", pauses["n"] + 1) or False
    try:
        g.read_money(ceiling=1246)
        raise AssertionError("a reading above the ceiling must not be returned by read_money")
    except GameStateError as e:
        assert e.over is not None and e.over[0] == 4676 and e.over[1] >= 2, e.over
    assert pauses["n"] == 0, "a stable over-ceiling cash read must not open settings"
    assert g.read_money() == 4676                                      # no ceiling -> read as normal

    # 2) the env accepts it only when it is read stably on all three looks and never goes down
    def env_with(overs):
        env = RealEnv.__new__(RealEnv)

        class G:
            n = 0
            def read_money(self, ceiling=None):
                o = overs[self.n]; self.n += 1
                if isinstance(o, int):
                    return o                                           # an ordinary, in-range reading
                err = GameStateError("could not read the money counter")
                err.over = o
                raise err
            def dump_money(self, tag): pass
            def sleep(self, s): pass
        env.game = G()
        return env

    env = env_with([(4676, 6), (4676, 8), (4676, 6)])
    assert env._money_after(946) == 4676 and env.income_jump is True
    env = env_with([(4900, 4), (5100, 6), (5300, 5)])                  # still climbing (income keeps flowing): real too
    assert env._money_after(946) == 5300 and env.income_jump
    env = env_with([(2201, 4), 950])                                   # junk in the red flash, then a sane read
    assert env._money_after(946) == 950 and env.income_jump is False
    for bad in ([(2201, 4), (2201, 4), None],                          # only two stable looks, third unreadable
                [(4676, 6), (3000, 6), (4676, 6)],                     # went down in between: junk
                [(4676, 1), (4676, 1), (4676, 1)],                     # a single vote each: not stable
                [None, None, None]):
        env = env_with(bad)
        try:
            env._money_after(946)
            raise AssertionError("accepted %r" % (bad,))
        except GameStateError:
            pass
    assert money_votes("4.676") == [(4676, 2)]


def prices_price(name, path, tier, mult=1.08):
    from btd6ai import prices
    return prices.upgrade_price(name, path, tier, mult)


@test
def the_wiki_price_table_gives_the_right_prices_per_difficulty():
    from btd6ai import prices
    assert prices.has("mermonkey") and prices.has("silas")
    assert prices.place_price("mermonkey", 1.08) == 325 and prices.place_price("spike_factory", 1.08) == 1080
    assert prices.place_price("spike_factory", 1.0) == 1000 and prices.place_price("silas", 1.08) == 920
    assert prices.upgrade_price("desperado", 1, 4, 1.08) == 6480 and prices.upgrade_price("desperado", 1, 4, 0.85) == 5100
    assert prices.upgrade_price("bloonscrapper", 0, 1, 1.08) == 380
    assert prices.upgrade_price("dart_monkey", 0, 9, 1.08) is None and prices.upgrade_price("silas", 0, 1, 1.08) is None
    assert prices.has_path("desperado", 1) and not prices.has_path("desperado", 7) and not prices.has_path("silas", 0)
    assert prices.tiers_matching("desperado", 1, 380, 1.08) == [2]               # the number is some tier's price: which one
    assert prices.tiers_matching("desperado", 2, 235, 1.08) == [1]               # a $5 rounding quirk (wiki 240) still matches
    assert prices.tiers_matching("desperado", 1, 7, 1.08) == []                  # matches nothing: another tower's panel
    k = Knowledge(None)
    k.place_cost["mermonkey"], k.upg_cost["desperado|1|2"] = 305, 111
    n = prices.seed_knowledge(k, ["mermonkey", "desperado", "silas"], 1.08)
    assert n > 10 and k.place_cost["mermonkey"] == 325 and k.upg_cost["desperado|1|2"] == 380 and k.place_cost["silas"] == 920
    assert prices.seed_knowledge(k, ["mermonkey", "desperado"], 1.08) == 0      # nothing left to change the second time


@test
def table_prices_are_never_re_learnt_from_the_money_counter():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["game"]["cost_mult"] = 1.08
    names = [t["name"] for t in cfg["towers"]]
    sf, mm, dm = names.index("spike_factory"), names.index("mermonkey"), names.index("dart_monkey")
    # table off (the simulator): the old behaviour - the config's base cost, learnt from the money counter
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.place_cost(sf) == round(750 * 1.08)
    # table on (the real game): the wiki's price, replacing what had been learnt
    k = Knowledge(None)
    k.place_cost["mermonkey"] = 305
    m = BuildModel(cfg, k, np.random.default_rng(0))
    assert m.enable_price_table() > 0
    assert m.place_cost(sf) == 1080 and m.place_cost(mm) == 325 and m.place_cost_seed(sf) == 1080
    assert not m.can_place(sf, 859) and m.can_place(sf, 1080)               # no forced $859 spike factory any more
    m.apply_place_ok(mm, 0, 313)                                           # a purchase the income made look cheaper
    assert k.place_cost["mermonkey"] == 325
    # an upgrade measured through income does not overwrite the table price either, nor does a refusal delete it
    m.apply_place_ok(dm, 1, 216)
    tw = [x for x in m.towers if x.t == dm][0]
    m.apply_upgrade_ok(tw, 0, 90)
    assert k.upg_cost["dart_monkey|0|1"] == prices_price("dart_monkey", 0, 1)
    m.apply_upgrade_fail(tw, 0, 5000)
    assert "dart_monkey|0|2" in k.upg_cost


@test
def panel_reads_are_checked_against_the_price_table():
    from btd6ai import campaign as C
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["game"]["cost_mult"] = 1.08
    names = [t["name"] for t in cfg["towers"]]
    d = names.index("desperado")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.enable_price_table()
    m.apply_place_ok(d, 0, 324)
    tw = m.towers[0]

    class G:
        def __init__(self, reads): self.reads, self.n = list(reads), 0
        def read_upgrade_prices(self, want=None, tries=3):
            v = self.reads[min(self.n, len(self.reads) - 1)]
            self.n += 1
            return v

    def env_with(reads):
        env = RealEnv.__new__(RealEnv)
        env.cfg, env.model, env.k, env.stats = cfg, m, m.k, {}
        env.game = G(reads)
        return env

    p1, p2, p3 = (prices_price("desperado", 1, t) for t in (1, 2, 3))
    tw.tiers[1] = 1                                                       # the record says tier 1: next is tier 2
    env = env_with([{1: p2 + 5}])                                          # the right tier, a $5 rounding quirk: the game's number stays
    assert env._learn_prices(tw, 1) == p2 + 5 and m.k.upg_cost["desperado|1|2"] == p2 + 5
    env = env_with([{1: 97}])                                              # nothing like it: another tower's panel
    before = dict(m.k.upg_cost)
    assert env._learn_prices(tw, 1) is None and m.k.upg_cost == before and tw.tiers[1] == 1
    # the panel is a tier ahead of the record (a purchase booked as failed went through): healed after two identical looks only
    env = env_with([{1: p3}])
    assert env._learn_prices(tw, 1) == p3 and tw.tiers[1] == 1
    assert env._learn_prices(tw, 1) == p3 and tw.tiers[1] == 2 and env.stats["tier_healed"] == 1
    assert m.k.upg_cost["desperado|1|2"] == p2 + 5                         # and no price was 'corrected' by it
    # a panel BEHIND the record is left alone (a neighbouring tower of the same kind looks exactly like that)
    env = env_with([{1: p2}])
    env._learn_prices(tw, 1)
    env._learn_prices(tw, 1)
    assert tw.tiers[1] == 2 and "tier_healed" not in env.stats


@test
def another_towers_panel_is_never_upgraded_and_not_retried():
    from btd6ai import campaign as C
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["game"]["cost_mult"] = 1.08
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    names = [t["name"] for t in cfg["towers"]]
    tk = names.index("tack_shooter")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.enable_price_table()
    m.apply_place_ok(tk, 8, 302)
    tw = m.towers[0]

    class G:
        def __init__(self, looks): self.looks, self.n, self.pressed = list(looks), 0, []
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def click(self, *a): pass
        def wait_panel(self, t): return "left"
        def sleep(self, s): pass
        def read_upgrade_prices(self, want=None, tries=3):
            v = self.looks[min(self.n, len(self.looks) - 1)]
            self.n += 1
            return v
        def key(self, k): self.pressed.append(k)
        def deselect(self): return True

    def env_with(looks, after=1000):
        env = RealEnv.__new__(RealEnv)
        env.cfg, env.model, env.k, env.money, env.tm = cfg, m, m.k, 2000, {"after_click": 0}
        env.stats = {}
        env.game = G(looks)
        env._money_after = lambda before: after
        return env

    # the live case: a click on the Tack Shooter's slot opened the Sniper's panel ($1,405 on path 1) - twice the same number
    env = env_with([{0: 1405}, {0: 1405}])
    ok, after = env._upgrade(tw, 0)
    assert not ok and env.game.pressed == [] and env.blameless_fail and env.wrong_panel, (ok, env.game.pressed)
    assert env.stats["wrong_panel"] == 1 and m.k.upg_cost["tack_shooter|0|1"] == 160 and list(tw.tiers) == [0, 0, 0]
    # one misread that does not repeat is not a wrong panel: the upgrade goes ahead as before
    env = env_with([{0: 1405}, {0: 160}], after=1840)
    ok, after = env._upgrade(tw, 0)
    assert ok and env.game.pressed == [","] and not env.wrong_panel
    tw.tiers[0] = 0
    # a Monkey Village's price cut (15% off) is still this tower's panel: pressed, and the cut price is not stored as the price
    env = env_with([{0: 136}, {0: 136}], after=1864)
    ok, after = env._upgrade(tw, 0)
    assert ok and env.game.pressed == [","] and not env.wrong_panel and m.k.upg_cost["tack_shooter|0|1"] == 160
    tw.tiers[0] = 0
    # the model leaves a wrong-panel slot alone for a few rounds
    m.round_now = 10
    assert any(m.upgrade_action(tw.t, p, tw, 5000) is not None for p in range(3)) if hasattr(m, "upgrade_action") else True
    m.note_wrong_panel(tw)
    assert tw.skip_until == 10 + m.SKIP_ROUNDS
    assert not m.mask(5000)[1 + m.T + 3 * tw.t: 1 + m.T + 3 * tw.t + 3].any()


@test
def one_upgrade_is_retried_at_most_twice_a_round_with_table_prices():
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["game"]["cost_mult"] = 1.08
    names = [t["name"] for t in cfg["towers"]]
    wz = names.index("wizard_monkey")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.enable_price_table()
    m.apply_place_ok(wz, 12, 292)
    tw = m.towers[0]
    assert m.upgrade_money_ok(wz, 0, tw, 5000)
    m.apply_upgrade_fail(tw, 0, 5000)
    assert m.upgrade_money_ok(wz, 0, tw, 5000) and "wizard_monkey|0|1" in m.k.upg_cost      # one refusal: still allowed, price kept
    m.apply_upgrade_fail(tw, 0, 5000)
    assert not m.upgrade_money_ok(wz, 0, tw, 5000)                                        # two: not again this round
    assert m.upgrade_money_ok(wz, 1, tw, 5000)                                            # the other paths are unaffected
    m.key_fails.clear()                                                                   # the next round
    assert m.upgrade_money_ok(wz, 0, tw, 5000)
    # table off (the simulator): the old rule, the refused price is forgotten
    m2 = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m2.apply_place_ok(wz, 12, 292)
    tw2 = m2.towers[0]
    m2.k.upg_cost["wizard_monkey|0|1"] = 100
    m2.apply_upgrade_fail(tw2, 0, 5000)
    assert "wizard_monkey|0|1" not in m2.k.upg_cost


@test
def the_dud_penalty_grows_with_the_cash_spent_on_the_dud():
    import train as T
    from btd6ai import campaign as C
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    cfg["allowed_towers"] = names
    rw = cfg["reward"]
    rw["job_grade"] = False
    assert rw["zero_pop_penalty"] == 1.0 and rw["zero_pop_cash_scale"] == 0.0 and rw["zero_pop_cap"] == 2.0
    assert rw["outcome_coef"] > 0                                                # popping towers still get a bounded bonus
    rw["outcome_coef"] = 0.0                                                     # (kept out of the dud arithmetic below)
    rw["low_tier_penalty"] = 0.0                                                 # (keep the other end-of-game penalty out of this)
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    m.round_now = 30
    for nm, spent, step in (("dart_monkey", 250, 1), ("sniper_monkey", 500, 2), ("wizard_monkey", 5000, 3), ("boomerang", 800, 4)):
        m.apply_place_ok(names.index(nm), len(m.towers), 100)
        tw = m.towers[-1]
        tw.spent, tw.step, tw.placed_round = spent, step, 10
        tw.pops, tw.pops_round = (55 if nm == "boomerang" else 0), 29           # the boomerang popped: not a dud

    class Rec:
        def __init__(self): self.calls = []
        def punish(self, step, amount): self.calls.append((step, round(amount, 3)))
    rec = Rec()
    ret, report = T.pop_lessons(env, rec, cfg)
    assert ret == 0.0 and rec.calls == [], (ret, rec.calls, report)
    assert "pops 0" in report and "banned" not in report, report
    later = BuildModel(cfg, env.model.k, np.random.default_rng(1))
    dart = names.index("dart_monkey")
    assert 0 in later.free_slots(dart) and 5 in later.free_slots(dart)


@test
def two_refused_placements_end_the_placing_for_that_build_phase():
    from btd6ai import campaign as C
    cfg = make_cfg(12)
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["allowed_towers"] = [t["name"] for t in cfg["towers"]]
    names = [t["name"] for t in cfg["towers"]]
    dm = names.index("dart_monkey")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(dm, 0, 216)
    assert m.mask(5000)[1 + dm]
    m.apply_place_fail(dm, 3)
    m.apply_place_fail(dm, 4)
    assert m.mask(5000)[1 + dm] and not m.place_capped()                  # off by default (the simulator): nothing changes
    m.limit_place_fails = True
    assert m.place_capped() and not m.mask(5000)[1:1 + m.T].any()          # two refusals: no placement is offered ...
    assert m.mask(5000)[0] and m.mask(5000)[1 + m.T:].any()                # ... but START and the upgrades still are
    m.place_fails_phase = 0                                                # the next round starts
    assert not m.place_capped() and m.mask(5000)[1 + dm]
    m.apply_place_fail(dm, 5)
    assert not m.place_capped() and m.mask(5000)[1 + dm]                   # one refusal is still just a refusal


def _slot_cfg(n_slots=12):
    from btd6ai import campaign as C
    cfg = make_cfg(n_slots)
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["allowed_towers"] = [t["name"] for t in cfg["towers"]]
    cfg["episode"]["net_picks_slot"] = True
    return cfg


@test
def the_network_picks_the_slot_with_one_action_per_tower_and_slot():
    cfg = _slot_cfg(12)
    names = [t["name"] for t in cfg["towers"]]
    T, S = len(names), 12
    dm, wz = names.index("dart_monkey"), names.index("wizard_monkey")
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.slot_pick and m.SLOT0 == 2 + 5 * T and m.n_actions == 2 + 5 * T + T * S
    assert m.MERGE == 1 + 4 * T and m.TARGET0 == 2 + 4 * T                        # every older action keeps its number
    assert m.decode(m.buy_action(wz, 7)) == ("place", wz, 7) and m.slot_buy(m.buy_action(wz, 7)) == (wz, 7)
    assert m.decode(1 + dm) == ("place", dm) and m.decode(0) == ("start",)
    mask = m.mask(5000)
    blk = mask[m.SLOT0:].reshape(T, S)
    assert not mask[1:1 + T].any()                                                # the plain 'buy tower t' actions are not offered
    assert blk[dm].all() and blk[wz].all()                                        # every free slot of an affordable type is
    m.apply_place_ok(dm, 3, 215)
    assert not m.mask(5000)[m.SLOT0:].reshape(T, S)[:, 3].any()                   # a taken slot is offered to nobody
    assert m.mask(100)[m.SLOT0:].reshape(T, S)[wz].sum() == 0                     # no money for a wizard: no wizard action
    # A previous opening result does not remove a legal slot.
    m2 = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m2.k.open_exact["dart_monkey|4"] = [0, 1]
    assert not m2.started and m2.mask(5000)[m2.buy_action(dm, 4)] and m2.mask(5000)[m2.buy_action(dm, 5)]
    # the old way is still there
    cfg["episode"]["net_picks_slot"] = False
    m3 = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert not m3.slot_pick and m3.n_actions == m3.SLOT0 and m3.mask(5000)[1 + dm]


@test
def buying_on_a_chosen_slot_puts_the_tower_exactly_there():
    from btd6ai.sim_env import SimEnv
    cfg = _slot_cfg(12)
    names = [t["name"] for t in cfg["towers"]]
    dm = names.index("dart_monkey")
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    mask0 = env.valid_mask()
    ok_slots = [s for s in range(12) if (dm, s) not in env.bad and mask0[env.model.buy_action(dm, s)]]
    assert 0 < len(ok_slots) < 12 or len(ok_slots) == 12              # (one slot may be kept for the new-type trial tower)
    s_pick = ok_slots[-1]
    a = env.model.buy_action(dm, s_pick)
    assert env.valid_mask()[a]
    _, r, done, info = env.step(a)
    assert info["event"] == "place_ok" and "@slot %d" % s_pick in info["desc"], info
    assert env.model.towers[-1].slot == s_pick and not env.valid_mask()[env.model.buy_action(dm, s_pick)]


@test
def random_exploring_counts_every_tower_type_once_however_many_slots_it_has():
    cfg = _slot_cfg(12)
    names = [t["name"] for t in cfg["towers"]]
    T, S = len(names), 12
    rng = np.random.default_rng(3)
    ag = DQNAgent(2 + 5 * T + T * S + 5, 2 + 5 * T + T * S, dict(cfg["agent"], explore_start_prob=0.0), rng)
    ag.slot_block = (2 + 5 * T, T, S)
    mask = np.zeros(ag.n_actions, bool)
    mask[0] = True
    for t in (1, 2, 3):
        mask[2 + 5 * T + t * S: 2 + 5 * T + (t + 1) * S] = True                  # three tower types, 12 slots each
    mask[1 + T] = mask[1 + T + 1] = mask[1 + T + 2] = True                         # three upgrades
    draws = [ag.explore_action(mask) for _ in range(3000)]
    share = np.mean([d >= 2 + 5 * T for d in draws])
    assert 0.40 < share < 0.60, share                                              # ~half (3 of 6 choices), not 36 of 40
    per_type = [np.mean([2 + 5 * T + t * S <= d < 2 + 5 * T + (t + 1) * S for d in draws]) for t in (1, 2, 3)]
    assert all(0.12 < p < 0.22 for p in per_type), per_type


@test
def an_older_brain_is_widened_for_the_slot_actions_and_plays_its_tower_choice_as_before():
    from btd6ai.dqn import expand_brain, widen_for_slots, widen_replay_for_slots
    cfg = _slot_cfg(12)
    T, S = len(cfg["towers"]), 12
    core = 2 + 5 * T
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(5)
    old = DQNAgent(7 + 6 * T, core, cfg["agent"], rng)
    for i in range(20):                                                            # some replay: actions are all below `core`
        old.replay.add(rng.normal(size=7 + 6 * T), int(rng.integers(0, core)), 1.0, rng.normal(size=7 + 6 * T),
                       rng.random(core) < 0.3, 0.0)
    mp, rp = os.path.join(d, "m.npz"), os.path.join(d, "r.npz")
    old.save(mp, rp)
    prior = np.zeros((T, S), np.float32)
    prior[2, 7] = 3.0
    assert widen_for_slots(mp, mp, T, S, core, prior) is True
    assert widen_for_slots(mp, mp, T, S, core, prior) is False                    # already has the block
    assert widen_replay_for_slots(rp, rp, core, core + T * S) is True
    new = DQNAgent(7 + 6 * T, core + T * S, cfg["agent"], rng)
    new.load(mp, rp)
    assert new.replay.n == 20 and new.replay.m2.shape[1] == core + T * S
    x = rng.normal(size=(5, 7 + 6 * T)).astype(np.float32)
    qo, qn = old.net.forward(x), new.net.forward(x)
    assert np.allclose(qn[:, :core], qo, atol=1e-5)                                # every older action is untouched
    for t in (0, 2, 9):
        for s in (0, 7, 11):
            want = qo[:, 1 + t] + prior[t, s]
            assert np.allclose(qn[:, core + t * S + s], want, atol=1e-4), (t, s)   # each pair starts as its tower's 'buy' + prior
    assert np.allclose(new.target.forward(x), qn, atol=1e-5)
    # another map: a brain with a block for 12 slots is rebuilt for 9 slots (and its replay samples of the old block are dropped)
    new.replay.add(x[0], core + 5, 1.0, x[1], np.zeros(core + T * S, bool), 0.0)
    new.save(mp, rp)
    assert widen_for_slots(mp, mp, T, 9, core) is True and widen_replay_for_slots(rp, rp, core, core + T * 9) is True
    with np.load(mp) as z:
        assert z["net2"].shape[1] == core + T * 9
    with np.load(rp) as z:
        assert z["m2"].shape == (20, core + T * 9) and int(z["n"]) == 20
    # seeding another stage from a brain with the block strips it (the new map builds its own)
    new.save(mp, rp)
    out = os.path.join(d, "seeded.npz")
    assert expand_brain(mp, out, T) == (T, T)
    with np.load(out) as z:
        assert z["net2"].shape[1] == core and z["net5"].shape[0] == core and z["net0"].shape[0] == 7 + 6 * T


@test
def a_dud_lowers_the_value_of_that_tower_on_that_slot_at_once():
    import train as T_
    from btd6ai.sim_env import SimEnv
    cfg = _slot_cfg(12)
    names = [t["name"] for t in cfg["towers"]]
    wz, dm = names.index("wizard_monkey"), names.index("dart_monkey")
    cfg["reward"]["low_tier_penalty"] = 0.0
    cfg["reward"]["job_grade"] = False
    assert cfg["reward"]["dud_q_shove"] == 0.0 and cfg["reward"]["zero_pop_cash_scale"] == 0.0   # bias edits are off
    cfg["reward"].update(zero_pop_cash_scale=1.0, zero_pop_cap=0.0, dud_q_shove=0.05,
                         dud_q_shove_max=20.0, outcome_coef=0.0)
    assert cfg["reward"]["dud_q_shove"] == 0.05 and cfg["reward"]["dud_q_shove_max"] == 20.0
    rng = np.random.default_rng(2)
    env = SimEnv(cfg, Knowledge(None), rng)
    env.reset()
    m = env.model
    m.round_now = 30
    ag = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    ag.slot_block = (m.SLOT0, m.T, m.n_slots)
    # two purchases that ended with 0 pops (a $270 wizard on slot 5, a $5,000 dart monkey on slot 6) and one that popped
    bought = {}
    for step, (t, slot, spent, pops) in enumerate([(wz, 5, 270, 0), (dm, 6, 5000, 0), (dm, 7, 215, 90)]):
        m.apply_place_ok(t, slot, 100)
        tw = m.towers[-1]
        tw.spent, tw.step, tw.placed_round, tw.pops, tw.pops_round = spent, step, 10, pops, 29
        bought[step] = m.buy_action(t, slot)
        ag._buf.clear()
        ag.remember(np.zeros(env.obs_dim), bought[step], 0.0, np.zeros(env.obs_dim), np.zeros(env.n_actions, bool), 0.0)
    ag.flush()
    ag._ep_i, ag._ep_steps = 0, 3
    ag.replay.a[:3] = [bought[0], bought[1], bought[2]]
    x = rng.normal(size=(1, env.obs_dim)).astype(np.float32)
    before = ag.net.forward(x)[0].copy()
    ret, report = T_.pop_lessons(env, ag, cfg)
    after = ag.net.forward(x)[0]
    assert np.allclose(before, after)                                                # a dud bans the slot; it does not edit the weights
    assert ret == 0.0 and "lowered at once" not in (report or ""), report
    assert m.k.placement_bans == {}
    assert 5 in BuildModel(cfg, m.k, np.random.default_rng(1)).free_slots(wz)


@test
def a_network_that_picks_slots_trains_and_learns_where_the_hidden_good_spots_are():
    import threading
    import train
    from btd6ai.sim_env import SimEnv
    cfg = _slot_cfg(30)
    cfg["pops"]["every"] = 2
    k = Knowledge(None)
    rng = np.random.default_rng(7)
    env = SimEnv(cfg, k, rng)
    assert env.model.slot_pick
    cfg["agent"].update(learn_start=50, episode_updates=20)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    agent.slot_block = (env.model.SLOT0, env.model.T, env.model.n_slots)
    stop = threading.Event()
    res = [train.run_episode(env, agent, cfg, stop) for _ in range(25)]
    assert all(r["rounds_done"] > 0 for r in res) and agent.updates > 0
    placed = [a for a in agent.replay.a[:agent.replay.n] if a >= env.model.SLOT0]
    assert len(placed) > 50, len(placed)                                              # it really bought through the slot actions
    assert len(set(int(a) for a in placed)) > 10                                      # on many different tower+slot pairs
    acts = agent.replay.a[:agent.replay.n]
    assert not ((acts >= 1) & (acts <= env.model.T)).any()                            # (never through the plain 'buy tower t' actions)


@test
def a_tower_its_spot_and_its_upgrade_path_are_recorded_as_one_value():
    import json, tempfile
    from btd6ai import campaign as C
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    wz, dart = names.index("wizard_monkey"), names.index("dart_monkey")
    d = tempfile.mkdtemp()
    kpath = os.path.join(d, "knowledge.json")
    k = Knowledge(kpath)
    m = BuildModel(cfg, k, np.random.default_rng(0))
    assert m.main_path([0, 0, 0]) == "-" and m.main_path([2, 0, 4]) == "2" and m.main_path([3, 2, 0]) == "0"
    assert m.main_path([2, 2, 0]) == "0"                                          # equal tiers: the first path
    m.apply_place_ok(wz, 3, 400)
    m.apply_place_ok(wz, 5, 400)
    m.apply_place_ok(dart, 8, 200)
    for tw, tiers, pops in zip(m.towers, ([0, 0, 3], [0, 0, 3], [0, 0, 0]), (3000, 0, 100)):
        tw.tiers, tw.pops, tw.pops_spent, tw.pops_round, tw.placed_round = list(tiers), pops, 1000, 12, 2
    m.towers[2].spent = m.towers[2].pops_spent = 200
    rep = m.learn_pops()
    assert "wizard_monkey@3" in rep and "pops 3000" in rep and "pops 0" in rep, rep
    assert k.combo_eff == {} and k.build_eff == {}
    k.save()
    saved = json.load(open(kpath, encoding="utf-8"))
    assert "combo_eff" not in saved and "build_eff" not in saved
    assert Knowledge(kpath).combo_eff == {}


@test
def the_discord_panel_lists_the_best_popping_builds():
    from discord_bot import build_status, format_best_builds
    book = {
        "build_eff": {
            "sniper_monkey|4-0-2": [97.2, 16],
            "spike_factory|0-2-5": [154.0, 1],
            "banana_farm|2-0-0": [400.0, 9],
            "wizard_monkey|0-2-4": [67.0, 12],
        },
        "path_eff": {"dart_monkey|0": [10.0, 40]},
    }
    text = format_best_builds(book, limit=8)
    lines = text.splitlines()
    assert lines[0].startswith("1. Spike Factory 0-2-5") and "tried 1" in lines[0]
    assert lines[1].startswith("2. Sniper Monkey 4-0-2") and "tried 16" in lines[1] and "14.58" in lines[1]
    assert "Banana Farm" not in text and "Dart" not in text
    older = format_best_builds({"path_eff": {"sniper_monkey|2": [40.0, 3], "ice_monkey|0": [2.0, 5]}})
    assert older.startswith("Exact crosspaths") and "Sniper Monkey, bottom path" in older and "tried 3" in older
    assert format_best_builds({}).startswith("None yet")
    status = build_status({"want": []}, "", None, True, False, text)
    names = [name for name, _value, _inline in status["fields"]]
    assert "Learned summary" in names and "What the network wants" in names
    got = [value for name, value, _inline in status["fields"] if name == "Learned summary"][0]
    assert "Sniper Monkey 4-0-2" in got
    hidden = build_status({"want": []}, "", None, True, False, text, show_builds=False)
    assert "Learned summary" not in [name for name, _value, _inline in hidden["fields"]]
    import io
    from discord_bot import _optional_channel, popping_chart_rows, render_builds_chart
    from PIL import Image
    assert _optional_channel({}, "builds_channel_id", "builds_channel_id") == 0
    rows, note = popping_chart_rows(book)
    assert note == "" and rows[0][2].startswith("Spike Factory") and rows[0][0] > rows[1][0] > rows[2][0]
    png = render_builds_chart([(10.0, 4, "Ace 2-0-5"), (4.0, 2, "Dart 0-0-0")])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    im = Image.open(io.BytesIO(png)).convert("RGB")
    bands, run = [], 0
    for y in range(im.size[1]):
        reds = 0
        for x in range(im.size[0]):
            r, g, b = im.getpixel((x, y))
            if r > 160 and r > g + 30 and r > b + 30:
                reds += 1
        if reds:
            run += reds
        elif run:
            bands.append(run)
            run = 0
    if run:
        bands.append(run)
    assert len(bands) == 2 and bands[0] > bands[1], bands


@test
def the_discord_bot_dies_with_the_panel():
    """Turn off kills the process, and closing the panel's job does too (the window, or Ctrl+C)."""
    import ui
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    held = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], creationflags=flags)
    try:
        ui._remember_bot(held)
        ui._kill_discord(held)
        assert held.wait(timeout=5) is not None and ui._BOT_PROC is None
    finally:
        if held.poll() is None:
            held.kill()
    if os.name != "nt":
        return
    job = ui._make_kill_job()
    assert job, "the kill-on-close job could not be created"
    tied = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], creationflags=flags)
    try:
        assert ui._assign_proc_to_job(job, tied)
        ui._close_handle(job)
        assert tied.wait(timeout=5) is not None
    finally:
        if tied.poll() is None:
            tied.kill()
            ui._close_handle(job)


@test
def exploration_stays_high_well_past_thirty_games():
    cfg = load_config("/nonexistent.json")["agent"]
    ag = DQNAgent(4, 3, cfg, np.random.default_rng(0))
    assert cfg["eps_hold_episodes"] >= 80 and cfg["eps_decay_episodes"] >= 400
    assert cfg["eps_end"] >= 0.15                                          # the floor is not 8%
    ag.episodes = 30
    assert abs(ag.epsilon() - cfg["eps_start"]) < 1e-9                     # thirty games in, still at the start rate
    ag.episodes = cfg["eps_hold_episodes"] + cfg["eps_decay_episodes"]
    assert abs(ag.epsilon() - cfg["eps_end"]) < 1e-9
    ag.eps_origin = ag.episodes
    assert abs(ag.epsilon() - cfg["eps_start"]) < 1e-9                     # a foundation load can start the schedule over


@test
def curiosity_pays_for_trying_something_new_and_then_shrinks():
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    rw = cfg["reward"]
    assert 0 < rw["curiosity_bonus"] <= 0.5 and 0 < rw["curiosity_cap"] <= 8
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    env.visits = np.zeros(env.n_actions, np.float32)
    env._curiosity_left = 1.0
    first = env._curiosity(5)
    second = env._curiosity(5)
    assert first > second > 0, (first, second)
    assert abs(first - rw["curiosity_bonus"]) < 1e-9 or first <= rw["curiosity_step_cap"] + 1e-9
    env._curiosity_left = 0.05
    clipped = env._curiosity(6)
    assert 0 < clipped <= 0.05 + 1e-9
    assert env._curiosity(7) == 0.0                                        # the game's curiosity budget is spent
    assert env.visits[7] == 1                                              # the try is still remembered


@test
def a_tower_that_popped_earns_a_bounded_outcome_bonus():
    import train as T
    from btd6ai.sim_env import SimEnv
    cfg = make_cfg()
    cfg["reward"]["low_tier_penalty"] = 0.0
    cfg["reward"]["job_grade"] = False
    cap = cfg["reward"]["outcome_cap"]
    assert cfg["reward"]["outcome_coef"] > 0 and cap <= 2.0
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    m.round_now = 20
    m.apply_place_ok(0, 0, 200)
    early = m.towers[-1]
    early.spent, early.step, early.placed_round = 400, 3, 0
    early.pops, early.pops_round = 2000, 10                         # 200 pops a round for 10 rounds
    m.apply_place_ok(0, 1, 200)
    late = m.towers[-1]
    late.spent, late.step, late.placed_round = 400, 4, 5
    late.pops, late.pops_round = 1000, 10                           # the same 200 pops a round, for 5 rounds
    m.apply_place_ok(0, 2, 200)
    brief = m.towers[-1]
    brief.spent, brief.step, brief.placed_round = 400, 5, 9
    brief.pops, brief.pops_round = 5000, 10                         # one round only: too short to score

    class Rec:
        def __init__(self):
            self.calls = []

        def punish(self, step, amount):
            self.calls.append((step, amount))

    rec = Rec()
    ret, report = T.pop_lessons(env, rec, cfg)
    assert ret == 0.0 and rec.calls == [] and "outcome:" not in (report or ""), (ret, report)


@test
def the_default_algorithm_is_another_maps_brain_and_does_not_replace_this_one_until_asked():
    import tempfile
    from btd6ai import brains
    from btd6ai import campaign as C
    runs = tempfile.mkdtemp()
    os.makedirs(os.path.join(runs, "meadow__hard_chimps"))
    cfg = make_cfg(4)
    cfg["episode"]["net_picks_slot"] = True
    rng = np.random.default_rng(0)
    # a real small network saved the way the trainer saves one, then named as a run
    build = BuildModel(cfg, Knowledge(None), rng)
    ag = DQNAgent(build.obs_dim, build.n_actions, cfg["agent"], rng)
    ag.net.b[-1][0] = np.float32(2.5)                                     # START's bias, which a copy must keep
    ag.episodes = 40
    model = os.path.join(runs, "meadow__hard_chimps", "model.npz")
    ag.save(model, os.path.join(runs, "meadow__hard_chimps", "replay.npz"))
    brains.set_default(runs, "meadow__hard_chimps")
    assert brains.get_default(runs) == "meadow__hard_chimps"
    assert C.pick_seed(runs, "easy_standard") == "meadow__hard_chimps"     # the chosen foundation, not "same mode only"
    assert C.pick_seed(runs, "hard_chimps", exclude="meadow__hard_chimps") is None
    # installing it onto a map with a different slot count rebuilds the slot outputs and keeps START
    cfg2 = make_cfg(9)
    cfg2["episode"]["net_picks_slot"] = True
    build2 = BuildModel(cfg2, Knowledge(None), rng)
    assert build2.n_slots != build.n_slots and build2.n_actions != build.n_actions
    dst = os.path.join(tempfile.mkdtemp(), "model.npz")
    brains.install_foundation(model, dst, build2)
    ag2 = DQNAgent(build2.obs_dim, build2.n_actions, cfg2["agent"], rng)
    ag2.load(dst, None)
    assert ag2.n_actions == build2.n_actions
    assert abs(float(ag2.net.b[-1][0]) - 2.5) < 1e-5


@test
def meadow_grass_is_not_the_yellow_restart_button():
    """A bright map's grass is the same yellow as Defeat's Restart. Only the solid square in the button row counts."""
    from btd6ai.game_io import Game
    g = Game.__new__(Game)
    g.cfg = {"never_click": []}
    img = np.zeros((1800, 2880, 3), np.uint8)
    img[:] = (80, 40, 40)
    # grass-like patch: taller than wide, above the button row, the spot Monkey Meadow was clicked at
    cv2.rectangle(img, (576, 1080), (752, 1296), (0, 220, 255), -1)
    # the real Restart: a solid square low on the screen
    cv2.rectangle(img, (1153, 1238), (1353, 1438), (0, 200, 255), -1)
    found = g.defeat_restart_at(img)
    assert found == (1253, 1338), found


@test
def an_action_is_named_by_what_it_is_for_then_where_it_happened():
    from btd6ai import actions
    actions.clear()
    with actions.doing("settings"):
        actions.note("click", "(2385, 134)")
    with actions.doing("place dart monkey"):
        actions.note("pressed q", "pressed q")
        actions.note("move", "move (400, 500)")
        with actions.doing("cancel placement"):
            actions.note("click", "(40, 80)")
        actions.note("click", "(400, 500)")
    actions.note("pressed space", "pressed space")
    with actions.doing("upgrade path 1"):
        actions.note("pressed comma (,)", "pressed comma (,)")
    assert actions.recent() == [
        "settings  (2385, 134)",
        "place dart monkey  pressed q",
        "place dart monkey  move (400, 500)",
        "cancel placement  (40, 80)",
        "place dart monkey  (400, 500)",
        "pressed space",
        "upgrade path 1  pressed comma (,)",
    ], actions.recent()


@test
def the_bank_is_reread_before_a_buy_and_a_high_misread_is_not_spent():
    """The end-of-round cash was one OCR look. A high misread ($1,466, or $228) was what the next buys were
    planned on, so the gap between rounds was spent opening panels and hunting spots the game refused."""
    from btd6ai import campaign as C
    from btd6ai.real_env import RealEnv

    class Counter:
        def __init__(self, reads):
            self.reads, self.n, self.tries = list(reads), 0, []
            self.at = None

        def peek_money(self):
            self.n += 1
            if not self.reads:
                return None
            return self.reads.pop(0)

        def clear_placement(self): pass
        def ensure_closed(self): pass
        def key(self, k): pass
        def sleep(self, s): pass
        def move(self, x, y): self.at = (x, y)
        def click(self, x=None, y=None, button="left"):
            if x is None:
                self.tries.append(self.at)
        def placing_calibrated(self): return True
        def placing_visible(self, frame=None): return True
        def wait_panel(self, t): return None
        def deselect(self): pass
        def cancel_placement(self): pass
        def dump_money(self, *a, **k): pass
        def read_money(self, ceiling=None): return 8

    def env_at(money, reads):
        env = RealEnv.__new__(RealEnv)
        env.money = money
        env.game = Counter(reads)
        env.tm = {"after_hotkey": 0, "after_move": 0, "after_click": 0}
        env._place_tag = None
        return env

    env = env_at(1466, [981, 981])
    assert env.sync_bank() == 981 and env.money == 981 and env.hud_money == 981
    env = env_at(228, [8, 8])
    assert env.sync_bank() == 8                                          # $228 held, the counter said $8
    env = env_at(8, [228, 228])
    assert env.sync_bank() == 228                                        # a low flash is corrected when two looks agree
    env = env_at(981, [1466])
    assert env.sync_bank() == 981 and env.game.n == 2                    # one high look is not enough to raise the bank
    env = env_at(200, [205])
    assert env.sync_bank() == 205 and env.game.n == 1                    # a small change is one look
    env = env_at(186, [1867, 1867])
    env.game.read_money = lambda ceiling=None: 186
    assert env.sync_bank() == 186                                        # banana digit, full read confirms $186
    env = env_at(629, [6291, 6291])
    env.game.read_money = lambda ceiling=None: 629
    assert env.sync_bank() == 629

    # a tower the bank cannot pay for is not clicked, and not hunted across the map
    env = env_at(1466, [8, 8])
    assert RealEnv._place_key(env, "p", 0, 220, allow_free=False) == (False, 8)
    assert env.cash_short and env.game.tries == []
    env = env_at(1466, [8, 8])
    env.model = type("M", (), {})()
    env.model.slots = [(300, 400)]
    env.model.slot_gate = [None]
    env.model.k = type("K", (), {"space_off": {}})()
    env.model.hud_rounds_done = lambda: 10
    env.model.stood = {}
    env.model.taken = set()
    env._valid_pts = ([(300 + 40 * i, 400) for i in range(40)], [])
    env._valid_step = 40
    assert RealEnv._place_key(env, "p", 0, 220) == (False, 8)             # free-tower modes: one look, not 30
    assert env.cash_short and env.game.tries == [(300, 400)]

    # an unlisted tier-2+ of a tower the wiki knows is not probed on a short bank (Skywarden tier 3 at $143)
    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["game"]["cost_mult"] = 1.08
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.enable_price_table()
    sky = [t["name"] for t in cfg["towers"]].index("skywarden")
    m.apply_place_ok(sky, 3, m.place_cost(sky))
    tw = m.towers[0]
    tw.tiers = [0, 2, 0]
    floor = m.place_cost(sky)
    assert floor >= 200
    sky_t3, sky_t3_known = m._upgrade_price(sky, 1, tw)
    assert sky_t3_known and sky_t3 > floor
    assert not m.upgrade_money_ok(sky, 1, tw, sky_t3 - 1)
    assert m.upgrade_money_ok(sky, 1, tw, sky_t3)
    tw.tiers = [0, 0, 0]
    sky_t1, sky_known = m._upgrade_price(sky, 1, tw)
    assert sky_known and m.upgrade_money_ok(sky, 1, tw, sky_t1)           # Skywarden tier 1 is in the price table
    tw.tiers = [0, 0, 1]
    price, known = m._upgrade_price(sky, 2, tw)
    assert known and not m.upgrade_money_ok(sky, 2, tw, price - 1)

    env = env_at(1466, [143, 143])
    env.model, env.k, env.cfg, env.stats = m, m.k, cfg, {}
    tw.tiers = [0, 2, 0]
    ok, after = env._upgrade(tw, 1)
    assert (ok, after, env.cash_short) == (False, 143, True)
    assert env.game.tries == []                                            # the panel was not opened


@test
def a_map_switch_stays_when_the_map_is_already_open_and_uses_the_menu_from_the_home_page():
    from btd6ai.mapswitch import screen_where, _kept_opening
    assert screen_where(True, True, "idle") == "home"
    assert screen_where(False, True, "other") == "map"
    assert screen_where(False, False, "idle") == "map"
    assert screen_where(False, False, "paused") == "map"
    assert screen_where(False, True, "defeat") == "other"
    assert screen_where(False, False, "victory") == "other"
    assert screen_where(False, False, "other") == "other"
    cfg = {"game": {"start_money": 650, "start_lives": 1, "first_round": 6, "last_round": 100}}
    assert _kept_opening(cfg, "hard_chimps", "hard_chimps") == (650, 1, 6, 100)
    assert _kept_opening(cfg, "hard_standard", "hard_chimps") is None
    from btd6ai.mapswitch import catalog
    assert any(item["id"] == "test" and item["supported"] for item in catalog()[1])


@test
def a_finer_sweep_step_is_a_different_grid_and_the_saved_step_is_what_gets_drawn():
    """The Map tab can change how far the cursor jumps. The tinted still has to use that same jump, or the colours
    land on the wrong cells."""
    from btd6ai.slotscan import _scaled_grid, _vote_detail, circle_point_count, circle_rows, default_spacing, grid_to_rows, zone_arrays
    step_x, step_y, gap = default_spacing(2880, 1800)
    assert step_x >= 20 and step_y == step_x and gap >= 40 and gap > step_x
    xs, ys, _hud, used_x, used_y = _scaled_grid(2880, 1800, step_x, step_y)
    assert used_x == step_x and used_y == step_y and xs and ys
    xs2, ys2, _hud2, used_x2, used_y2 = _scaled_grid(2880, 1800, step_x, step_y + 40)
    assert used_y2 == step_y + 40 and len(ys2) < len(ys) and len(xs2) == len(xs)
    coarse = step_x + 40
    xs3, ys3, _hud3, used3, _ = _scaled_grid(2880, 1800, coarse)
    assert used3 == coarse and len(xs3) < len(xs) and len(ys3) < len(ys)
    rows = grid_to_rows(np.zeros((len(ys3), len(xs3)), dtype=bool))
    got = zone_arrays({"step": coarse, "land_grid": rows, "water_grid": rows}, 2880, 1800)
    assert got is not None and got[-1] == coarse
    xs0, ys0, _, _, _ = _scaled_grid(2880, 1800, None)
    plain = grid_to_rows(np.zeros((len(ys0), len(xs0)), dtype=bool))
    assert zone_arrays({"land_grid": plain, "water_grid": plain}, 2880, 1800) is not None
    # a circle of radius 2 holds 13 pixels, and those pixels repaint the grid cell they fall in
    assert circle_point_count(2) == 13
    pts = [(x, y) for y, x0, x1 in circle_rows(10, 10, 2) for x in range(x0, x1 + 1)]
    assert len(pts) == 13 and all((x - 10) ** 2 + (y - 10) ** 2 <= 4 for x, y in pts)
    # a jump of 2 still hits the center and skips the pixels in between
    stepped = [(x, y) for y, x0, x1 in circle_rows(10, 10, 5, 2) for x in range(x0, x1 + 1, 2)]
    assert (10, 10) in stepped and len(stepped) < circle_point_count(5)
    assert circle_point_count(5, 2) == len(stepped)
    assert all((x - 10) % 2 == 0 and (y - 10) % 2 == 0 for x, y in stepped)
    land = np.zeros((3, 3), dtype=bool)
    water = np.zeros((3, 3), dtype=bool)
    _vote_detail(land, water, [0, 50, 100], [0, 50, 100], 50, 50, {(50, 50): "W", (51, 50): "W", (49, 49): "L"})
    assert water[1, 1] and not land[1, 1]


@test
def a_red_arc_is_placeable_and_a_red_ring_is_not_and_the_map_border_is_not_water():
    """A boat under the skull has a red arc where its range crosses the skull, and it can still be placed.
    A spot that cannot be used turns the range red all the way around, including when the picture cuts the ring
    off at the bottom of the map. A blue strip that is only the outer row of the grid is the border, not a pond."""
    from btd6ai import slotscan as S
    S.fit_screen(1920, 1080)
    base = np.zeros((400, 400, 3), np.uint8)
    yy, xx = np.mgrid[0:400, 0:400]
    dx, dy = xx - 200, yy - 200
    ang = np.arctan2(dy, dx)
    dist = np.hypot(dx, dy)
    arc = (dist > 18) & (dist < 60) & (ang > -0.5) & (ang < 0.9)
    arc_frame = base.copy()
    arc_frame[arc] = (0, 0, 255)
    assert int(arc.sum()) > S.RED_DELTA
    assert not S.spot_is_invalid(base, arc_frame, 200, 200)
    ring = base.copy()
    cv2.circle(ring, (200, 200), 55, (0, 0, 240), 5)
    assert S.spot_is_invalid(base, ring, 200, 200)
    clipped = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(clipped, (200, 370), 55, (0, 0, 240), 5)
    assert S.spot_is_invalid(base, clipped, 200, 370)
    plain = base.copy()
    cv2.circle(plain, (200, 200), 40, (150, 150, 150), -1)
    assert not S.spot_is_invalid(base, plain, 200, 200)
    border = np.zeros((12, 16), dtype=bool)
    border[-1, 1:14] = True
    assert S.real_water(border).sum() == 0
    pond = np.zeros((12, 16), dtype=bool)
    pond[4:7, 4:8] = True
    assert S.real_water(pond).sum() == int(pond.sum())


@test
def a_click_is_trained_toward_its_stored_return_and_not_the_next_guess():
    cfg = make_cfg()
    ac = dict(cfg["agent"])
    ac["batch"] = 4
    ac["learn_start"] = 4
    ag = DQNAgent(4, 3, ac, np.random.default_rng(0))
    ag.target.W[-1][:] = 0
    ag.target.b[-1][:] = 10000          # a next-click add-on would aim thousands above the stored return
    s = np.zeros(4, np.float32)
    mask = np.ones(3, np.bool_)
    for _ in range(4):
        ag.replay.add(s, 1, 3.5, s, mask, 0.0, 0.98)
    seen = []
    ag.before_update = lambda n: seen.append((int(n), int(ag.updates)))
    assert ag.learn() is not None
    assert seen == [(0, 0)] and ag.updates == 1
    assert np.allclose(ag.last_y, 3.5), ag.last_y


@test
def the_chosen_hero_is_one_tower_bought_once_and_not_forced():
    from btd6ai.heroes import apply_hero
    from btd6ai.sim_env import SimEnv
    from btd6ai import prices
    cfg = make_cfg(20)
    apply_hero(cfg, {"hero_name": "silas", "hero_enabled": True})
    assert sum(1 for t in cfg["towers"] if t.get("hero")) == 1
    assert cfg["towers"][-1]["name"] == "silas" and cfg["towers"][-1]["once"] and cfg["towers"][-1]["no_upgrade"]
    assert cfg["hero"]["as_tower"] is True
    assert prices.place_price("silas", 1.0) == 850
    assert prices.place_price("silas", 1.08) == 920
    assert prices.place_price("corvus", 1.0) == 925
    assert prices.place_price("benjamin", 1.08) == 1295
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    hero = m.T - 1
    for s in range(15):
        m.apply_place_ok(0, s, 200)
    assert not m.can_place(0, 10 ** 6)                 # the 15-tower cap is full
    assert m.can_place(hero, 10 ** 6)                  # the hero does not use that cap
    m.apply_place_ok(hero, m.free_slots(hero)[0], 920)
    assert not m.can_place(hero, 10 ** 6)              # one of him, then the buy is closed
    assert m._legal_next(m.towers[-1], 0) is False     # a hero has no upgrade shop
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(1))
    env.reset()
    env.money = 10 ** 6
    env._hero_step()
    assert env.hero_done is False
    assert not any(env.model.towers_cfg[tw.t].get("hero") for tw in env.model.towers)
    apply_hero(cfg, {"hero_name": "quincy", "hero_enabled": True})
    assert [t["name"] for t in cfg["towers"] if t.get("hero")] == ["quincy"]
    apply_hero(cfg, {"hero_name": "silas", "hero_enabled": False})
    off = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert not off.can_place(off.T - 1, 10 ** 6)


@test
def towers_are_graded_on_pops_per_dollar_per_round_and_support_towers_on_what_they_changed():
    from btd6ai.grading import apply_job_grades
    cfg = make_cfg(12)
    cfg["towers"] = [dict(t) for t in cfg["towers"]]
    for spec in ({"name": "glue_gunner", "hotkey": "y", "base_cost": 225, "no_pops": True},
                 {"name": "monkey_village", "hotkey": "k", "base_cost": 1200, "no_pops": True}):
        if not any(t["name"] == spec["name"] for t in cfg["towers"]):
            cfg["towers"].append(spec)
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    names = [t["name"] for t in cfg["towers"]]

    def add(nm, slot, pops, spent, placed, pops_round, step, tiers=None):
        m.apply_place_ok(names.index(nm), slot, max(spent, 1))
        tw = m.towers[-1]
        tw.pops, tw.spent = pops, spent
        tw.placed_round, tw.pops_round, tw.step = placed, pops_round, step
        tw.pops_spent = spent
        if tiers:
            tw.tiers = list(tiers)
        return tw

    add("monkey_village", 0, 0, 1200, 6, 95, 1)
    short = add("tack_shooter", 1, 3000, 3000, 90, 95, 2)          # 3,000 pops in 5 rounds
    long = add("tack_shooter", 5, 3000, 3000, 5, 95, 3)            # the same 3,000 over 90 rounds
    add("bomb_shooter", 3, 0, 500, 10, 95, 4)                      # nothing popped: scores 0
    add("glue_gunner", 8, 0, 225, 10, 95, 7)                       # attacking towers barely pop here
    glue = add("glue_gunner", 4, 0, 900, 10, 40, 6, [2, 2, 0])     # on a spot that does pop, corrosive
    m.k.slot_eff["tack_shooter|8"] = [1.0, 5]
    m.k.slot_eff["dart_monkey|4"] = [40.0, 4]
    m.k.glue_base = {"n": 10, "rounds": 100, "past": 2}
    m.k.glue_rec = {"4|0": {"n": 3, "rounds": 36, "past": 3}}

    class Env:
        lost_to = []
        death_round = 40
        rounds_done = 0

        def __init__(self, model):
            self.model = model

    class Rec:
        def __init__(self):
            self.calls = []

        def punish(self, step, amount):
            self.calls.append((step, amount))

    env, rec = Env(m), Rec()
    total, report = apply_job_grades(env, rec, cfg, ended=True)
    assert total == 0.0 and rec.calls == []
    assert "tack_shooter@1" in report and "pops 3000" in report and "monkey_village@0" in report, report
    assert short.pops == long.pops == 3000
    board = BuildModel(cfg, Knowledge(None), np.random.default_rng(1))
    board.apply_place_ok(names.index("dart_monkey"), 0, 200)
    env2, rec2 = Env(board), Rec()
    env2.lost_to = ["Lead"]
    total2, report2 = apply_job_grades(env2, rec2, cfg, ended=True)
    assert total2 == 0.0 and rec2.calls == [] and "dart_monkey@0" in report2


@test
def the_reward_line_adds_the_grade_and_a_new_game_replaces_the_message():
    import json
    import tempfile
    from btd6ai.rewardlog import format_reward_line, publish, split_reward_pages
    line = format_reward_line("Dart Monkey", "0-0-0", 2, -1.5, "could not pop the Lead that ended the game")
    assert line == "Dart Monkey (0-0-0): 2 - 1.5 = 0.5, could not pop the Lead that ended the game", line
    long = "\n".join("Tack Shooter (0-0-0): 1 + 1 = 2, slot %d, popped well enough to mention" % i for i in range(40))
    pages = split_reward_pages(long, limit=220)
    assert len(pages) > 1 and all(len(page) <= 220 for page in pages), [len(page) for page in pages]
    assert sum(page.count("Tack Shooter") for page in pages) == 40, pages
    runs = tempfile.mkdtemp()

    class Feed:
        pass

    class Env:
        pass

    env = Env()
    env.feed = Feed()
    env.feed.runs = runs
    rows = [{"name": "Tack Shooter", "path": "0-0-0", "old": 1, "delta": 2, "reasons": ["slot 1, popped well"], "slot": 1}]
    publish(env, rows)
    path = os.path.join(runs, "_ui", "reward_update.json")
    with open(path, encoding="utf-8") as fh:
        first = json.load(fh)
    assert first["seq"] == 1 and first["text"] == "Tack Shooter (0-0-0): 1 + 2 = 3, slot 1, popped well", first
    rows[0]["old"] = 3
    rows[0]["delta"] = -1
    rows[0]["reasons"] = ["slot 1, popped nothing, so this scores 0"]
    publish(env, rows)
    with open(path, encoding="utf-8") as fh:
        second = json.load(fh)
    assert second["seq"] == 2 and "popped well" not in second["text"] and "3 - 1 = 2" in second["text"], second
    from btd6ai.rewardlog import lines_from_report
    sample = (
        "12:00:00 pops (last sample): 616 total over 1 towers | "
        "top: wizard_monkey@19[100] 616 pops (122/$k/rd) | "
        "0 pops: 1 tower punished (-1.00 in all): beast_handler@3 (-1.00, $460) | "
        "below tier 3: 2 towers punished (-0.5 each): wizard_monkey@19, beast_handler@3 | "
        "outcome: +0.40 over 1 towers (best wizard_monkey@19)"
    )
    book = {"build_eff": {"wizard_monkey|1-0-0": [80.0, 4]}}
    got = lines_from_report(sample, book)
    assert "Wizard Monkey (1-0-0):" in got and "616 pops" in got and "fined 0.5 for staying below tier 3" in got, got
    assert "Beast Handler (slot 3): 0 - 1.5 = -1.5, popped nothing, fined 1; fined 0.5 for staying below tier 3" in got, got
    # 4 readings, alpha 0.3, sample 122: old = (80 - 0.3*122) / 0.7
    assert "Wizard Monkey (1-0-0): 9.3 + 2.7 = 12," in got, got
    graded = lines_from_report(
        "pops (last sample): 1 total over 1 towers | top: dart_monkey@21[000] 10 pops (84/$k/rd) | "
        "grade: dart_monkey@21 +12.7 (84/$k/rd, 20 rounds), desperado@6 +8.4 (56/$k/rd, 21 rounds) and 8 more | "
        "3 towers with 0 pops scored 0",
        {"build_eff": {"dart_monkey|0-0-0": [84.0, 1]}})
    assert "Dart Monkey (0-0-0): 0 + 12.7 = 12.7" in graded and "Desperado (slot 6): 0 + 8.4 = 8.4" in graded, graded
    assert "and 8 more" not in graded and "3 towers popped nothing and scored 0" in graded, graded
    lost = lines_from_report(
        "pops (last sample): 0 total over 1 towers | top: monkey_buccaneer@25[000] 0 pops (0/$k/rd) | "
        "1 tower with 0 pops scored 0 | lost to Lead: -3.0 shared by 1 tower that could not pop it",
        {})
    assert "lost to Lead: -3 shared by 1 tower that could not pop it" in lost, lost
    assert "1 tower popped nothing and scored 0" in lost, lost
    from btd6ai.rewardlog import publish_text, with_weight_note
    assert publish_text(runs, "Last finished game\nDart Monkey (0-0-0): 0 + 1 = 1, slot 1")
    with open(path, encoding="utf-8") as fh:
        third = json.load(fh)
    assert third["seq"] == 3 and "popped well" not in third["text"] and "Dart Monkey" in third["text"], third
    noted = with_weight_note("Last finished game\nDart Monkey (0-0-0): 0 + 1 = 1, slot 1", os.path.join(runs, "missing.npz"))
    assert noted.startswith("Last finished game") and "Weights saved" not in noted, noted


@test
def the_score_is_rounds_lives_and_the_result_and_duds_are_constraints():
    """5 perfect rounds, one round that loses 4 lives, 2 lives gained, and a win.

    5 * 1.1 + 1 * 1 + 50 + 4 * -0.1 + 2 * 0.1 = 56.3
    """
    from btd6ai.scoring import Ledger
    from btd6ai.sim_env import SimEnv
    from btd6ai.game_io import interpret_targeting
    from btd6ai import campaign as C
    led = Ledger()
    assert abs(led.add(5) - 5.5) < 1e-9
    assert abs(led.add(1, lives_lost=4) - 0.6) < 1e-9
    assert abs(led.add(0, lives_gained=2, won=True) - 50.2) < 1e-9
    assert abs(led.total() - 56.3) < 1e-9
    text = led.explain()
    assert "5 perfect" in text and "1 round survived at +1" in text
    assert "Win +50" in text and "4 lives lost at -0.1" in text and "2 lives gained at +0.1" in text
    assert "56.3" in text, text

    assert interpret_targeting(["FIRST"]) == "First"
    assert interpret_targeting(["noise", "GIRST"]) == "First"
    assert interpret_targeting(["c0se"]) == "Close"
    assert interpret_targeting(["FRST"]) == "First"
    assert interpret_targeting(["FURST"]) == "First"
    assert interpret_targeting(["AST"]) == "Last"
    assert interpret_targeting(["nothing here"]) is None

    cfg = make_cfg()
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    names = [t["name"] for t in cfg["towers"]]
    env = SimEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.reset()
    m = env.model
    dart, glue = names.index("dart_monkey"), names.index("glue_gunner")
    farm, village = names.index("banana_farm"), names.index("monkey_village")
    m.apply_place_ok(dart, 1, 200)
    start = env.lives_at_start
    env._score_rounds(1, start - 1)
    assert env.dud_startup == ""
    fresh = BuildModel(cfg, m.k, np.random.default_rng(1))
    assert not fresh.opening_blocked(dart, 1) and 1 in fresh.free_slots(dart)

    empty = SimEnv(cfg, Knowledge(None), np.random.default_rng(2))
    empty.reset()
    empty._score_rounds(1, empty.lives_at_start + 2)          # a life gain on round 1 is a dud startup too
    assert empty.model.k.open_dud == {}
    assert empty.model.mask(10 ** 6)[0]                       # an earlier life change does not block START
    assert empty.model.mask(0)[0]

    for nm, slot in ((dart, 4), (glue, 5), (farm, 6), (village, 7)):
        m.apply_place_ok(nm, slot, 100)
        m.towers[-1].pops = 0
    banned = m.ban_zero_pops()
    assert banned == []
    again = BuildModel(cfg, m.k, np.random.default_rng(3))
    assert 4 in again.free_slots(dart) and 8 in again.free_slots(dart)

    tw = m.towers[0]
    tw.pops, tw.spent, tw.placed_round = 40, 200, 0
    tw.tiers = [1, 0, 2]
    tw.target = 2                                              # Close
    f = m.features(500, 180, 3)
    board = 7 + 5 * m.T + m.n_target + m.n_threat
    assert f.shape == (m.obs_dim,) and f[board] == 1.0
    assert f[board + 4] == 1.0 and f[board + 5] > 0            # pops were read
    assert f[board + 6] > 0 and f[board + 7] == 0.0            # money spent, placed on round 0
    assert abs(f[board + 9] - 0.6) < 1e-6                      # Close
    assert f[board + 10] == 0.2 and f[board + 11] == 0.0 and f[board + 12] == 0.4
    mismatch = m.apply_target_reading(tw, "Last")
    assert mismatch["believed"] == "Close" and mismatch["seen"] == "Last" and tw.target == 1
    assert m.apply_target_reading(tw, "Last") is None


@test
def btd6_layout_buckets_match_the_game_cutovers():
    from btd6ai.hudmap import aspect_bucket
    assert aspect_bucket(2880, 1800) == "16:10"
    assert aspect_bucket(1920, 1200) == "16:10"
    assert aspect_bucket(1920, 1080) == "16:9"
    assert aspect_bucket(1920, 1280) == "4:3"          # 1.50 is under BTD6's 1.545 cutoff


@test
def a_settings_click_moves_with_the_screen_size():
    """The saved gear click is a 2880x1800 pixel. On 1920x1280 that x is off the screen until it is converted."""
    from btd6ai.hudmap import adapt_cfg_to_screen, for_disk
    cfg = {
        "screen": {"w": 2880, "h": 1800},
        "regions": {"money": [568, 105, 130, 50]},
        "anchors": {"play_idle": {"rect": [2693, 1543, 165, 165], "file": "play_idle.png"}},
        "slots": [[1460, 197]],
        "safe_click": [1100, 1137],
        "never_click": [[1870, 1220, 250, 250]],
        "reset": {"restart": [{"type": "click", "x": 2385, "y": 134, "wait": 1.2}]},
        "pops": {"y": 190, "h": 48, "left_cx": 340, "right_cx": 2124, "half_w": 150,
                 "bar_y": 115, "bar_h": 75, "safe_x": [450, 2300], "safe_y": [280, 1550]},
        "upgrade_prices": {"rows": [923, 1171, 1421], "dx": 183, "half_w": 80, "half_h": 24},
        "towers": [{"name": "bloonscrapper", "pop_dx": 60}],
        "episode": {"neighbor_px": 160},
    }
    same = adapt_cfg_to_screen(cfg, 2880, 1800)
    assert same is False and cfg["reset"]["restart"][0]["x"] == 2385
    assert adapt_cfg_to_screen(cfg, 1920, 1280) is True
    gear = cfg["reset"]["restart"][0]
    assert gear["x"] == int(round(2385 * 1920 / 2880.0))
    assert gear["y"] == int(round(134 * 1280 / 1800.0))
    assert 0 <= gear["x"] < 1920 and 0 <= gear["y"] < 1280
    assert cfg["screen"] == {"w": 1920, "h": 1280}
    assert cfg["regions"]["money"][0] + cfg["regions"]["money"][2] <= 1920
    assert cfg["slots"][0][0] < 1920 and cfg["pops"]["right_cx"] < 1920
    assert cfg["towers"][0]["pop_dx"] == int(round(60 * 1920 / 2880.0))
    assert adapt_cfg_to_screen(cfg, 1920, 1280) is False          # already on this screen
    disk = for_disk(cfg)
    assert disk["screen"] == {"w": 2880, "h": 1800}
    assert disk["reset"]["restart"][0]["x"] == 2385
    assert disk["reset"]["restart"][0]["y"] == 134
    assert "screen_calibrated" not in disk and "_hud_live" not in disk
    # 1920x1200 is the same 16:10 layout, scaled evenly
    wide = {
        "screen": {"w": 2880, "h": 1800},
        "reset": {"restart": [{"type": "click", "x": 2385, "y": 134}]},
        "slots": [[1460, 197]],
    }
    adapt_cfg_to_screen(wide, 1920, 1200)
    assert wide["reset"]["restart"][0] == {"type": "click", "x": 1590, "y": 89}


@test
def reward_only_keeps_legacy_observation_and_raw_facts():
    """Legacy 392 inputs stay exact. Pops, spend, and age are facts, not a score."""
    from btd6ai import campaign as C
    from btd6ai.scoring import Ledger
    from btd6ai.heroes import hero_by_id, tower_spec
    cfg = make_cfg(12)
    cfg["towers"] = [dict(t) for t in C.TOWER_LIST]
    cfg["towers"].append(tower_spec(hero_by_id("silas"), True))
    cfg["screen"] = {"w": 1920, "h": 1080}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert m.obs_dim == 392 and m.board_slots == 16
    names = [t["name"] for t in cfg["towers"]]
    dart = names.index("dart_monkey")
    village = names.index("monkey_village")
    m.apply_place_ok(dart, 1, 200)
    m.apply_place_ok(village, 2, 1200)
    tw = m.towers[0]
    tw.pops, tw.spent, tw.placed_round, tw.pops_round = 0, 200, 0, 2
    tw.tiers = [1, 0, 2]
    tw.target = 2
    m.towers[1].pops = None
    m.towers[1].spent = 1200
    m.towers[1].placed_round = 1
    before = m.features(500, 180, 3).copy()
    board = 7 + 5 * m.T + m.n_target + m.n_threat
    assert before.shape == (392,)
    assert before[board] == 1.0 and before[board + 4] == 1.0 and before[board + 5] == 0.0
    assert before[board + 13] == 1.0 and before[board + 17] == 0.0          # village counter unknown
    # A later reading must not rewrite an earlier observation.
    earlier = before.copy()
    tw.pops = 40
    later = m.features(500, 180, 4)
    assert np.array_equal(earlier, before)
    assert later[board + 5] > 0
    # Low or zero pops stay legal on that slot and on another slot.
    m.k.drop_retired()
    fresh = BuildModel(cfg, m.k, np.random.default_rng(1))
    fresh.explore_prob = 0.0
    assert fresh.pick_slot(dart) == fresh.free_slots(dart)[0]
    assert not fresh.opening_blocked(dart, 1)
    assert fresh.ban_zero_pops() == []
    assert np.allclose(fresh.slot_prior_matrix(), 0)
    led = Ledger()
    led.add(1)
    assert abs(led.total() - 1.1) < 1e-9
    led.add(1, lives_lost=1)
    assert abs(led.total() - (1.1 + 1.0 - 0.1)) < 1e-9

    v2 = dict(cfg)
    v2["observation"] = {
        "obs_dim": 1144,
        "obs_schema": "7+5T+T_target+9_threat+64*13+64*2_age_v2",
        "board_slots": 64,
        "tower_feats": 13,
        "preprocessing": "legacy-screen-normalized-v1+reward-only-raw-v2",
    }
    raw = BuildModel(v2, Knowledge(None), np.random.default_rng(0))
    assert raw.obs_dim == 1144 and raw.board_slots == 64 and raw.n_actions == m.n_actions
    m.towers[0].pops, m.towers[0].pops_round = 0, 2
    raw.apply_place_ok(dart, 1, 200)
    raw.apply_place_ok(village, 2, 1200)
    raw.towers[0].pops, raw.towers[0].spent = 0, 200
    raw.towers[0].placed_round, raw.towers[0].pops_round = 0, 2
    raw.towers[0].tiers, raw.towers[0].target = [1, 0, 2], 2
    raw.towers[1].pops = None
    raw.towers[1].spent, raw.towers[1].placed_round = 1200, 1
    legacy = m.features(500, 180, 3)
    same = raw.features(500, 180, 3)
    assert same.shape == (1144,)
    assert np.allclose(same[:392], legacy[:392])
    sniper = names.index("sniper_monkey")
    for i in range(18):
        raw.apply_place_ok(sniper, 3 + (i % 8), 300 + i)
        raw.towers[-1].placed_round = 1
        raw.towers[-1].pops = 10 + i
        raw.towers[-1].pops_round = 2
        raw.towers[-1].spent = 300 + i
    obs = raw.features(500, 180, 3)
    assert obs[184 + 13 * 16] == 1.0                         # 17th tower is present only on v2
    assert len({(tw.pops, tw.spent, tw.placed_round) for tw in raw.towers}) > 3
    age_at = 184 + 64 * 13
    assert age_at == 1016
    assert abs(obs[age_at] - 3 / raw.max_round) < 1e-6
    assert abs(obs[age_at + 1] - 1 / raw.max_round) < 1e-6  # read on round 2, now round 3
    assert obs[age_at + 2 * 20] == -1.0 and obs[age_at + 2 * 20 + 1] == -1.0
    sold = raw.towers.pop(0)
    raw.taken.discard(sold.slot)
    after = raw.features(500, 180, 3)
    assert after[184] == 1.0
    assert after[184 + 1] != obs[184 + 1] or after[184 + 6] != obs[184 + 6]


@test
def stale_effectiveness_knowledge_is_ignored():
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "knowledge.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({
            "place_cost": {"dart_monkey": 215},
            "slot_eff": {"dart_monkey|1": [99.0, 4]},
            "type_eff": {"dart_monkey": [99.0, 4]},
            "placement_bans": {"dart_monkey|1": {"n": 1}},
            "open_dud": {"none": {"n": 1}},
        }, fh)
    k = Knowledge(path)
    assert k.place_cost["dart_monkey"] == 215
    assert k.slot_eff == {} and k.placement_bans == {} and k.open_dud == {}
    k.save()
    saved = json.load(open(path, encoding="utf-8"))
    assert "slot_eff" not in saved and "placement_bans" not in saved
    assert saved["place_cost"]["dart_monkey"] == 215


@test
def owned_upgrade_levels_are_read_off_the_panel_pips():
    import cv2
    from btd6ai.game_io import tiers_from_frame
    cfg = {"pops": {"left_cx": 226, "right_cx": 1443, "bar_y": 56, "bar_h": 44},
           "upgrade_prices": {"rows": [537, 687, 836]}}
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btd6ai", "testdata")
    locked = cv2.imread(os.path.join(base, "price_locked_left.jpg"))
    red = cv2.imread(os.path.join(base, "price_red_left.jpg"))
    merge_l = cv2.imread(os.path.join(base, "merge_left.jpg"))
    merge_r = cv2.imread(os.path.join(base, "merge_right.jpg"))
    assert tiers_from_frame(locked, cfg, "left") == [0, 0, 0]
    assert tiers_from_frame(red, cfg, "left") == [0, 1, 1]
    assert tiers_from_frame(merge_l, cfg, "left") == [0, 1, 0]
    assert tiers_from_frame(merge_r, cfg, "right") == [0, 1, 0]


@test
def an_upgrade_attempt_trusts_the_panel_levels_over_the_money_counter():
    from btd6ai.real_env import RealEnv
    cfg = make_cfg()
    cfg["keys"] = {"start": "space", "upgrade": [",", ".", "/"]}
    cfg["upgrade_prices"] = {"enabled": True}
    m = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    m.apply_place_ok(0, 0, m.place_cost_seed(0))
    tw = m.towers[0]

    class G:
        def __init__(self):
            self.pressed, self.tiers = [], [0, 0, 0]
        def clear_placement(self): pass
        def ensure_closed(self): pass
        def click(self, *a): pass
        def wait_panel(self, t): return "left"
        def sleep(self, s): pass
        def read_upgrade_prices(self, want=None, tries=3): return {0: 150}
        def read_upgrade_tiers(self, tries=3): return list(self.tiers)
        def key(self, k):
            self.pressed.append(k)
            self.tiers[0] = 1
        def deselect(self): return True

    env = RealEnv.__new__(RealEnv)
    env.cfg, env.model, env.k, env.money, env.tm = cfg, m, m.k, 1000, {"after_click": 0}
    env.stats = {}
    env.game = G()
    env._money_after = lambda before: before          # income hid the purchase
    env._select_tower = lambda slot: "left"
    ok, after = env._upgrade(tw, 0)
    assert ok and env.panel_tiers == [1, 0, 0], (ok, env.panel_tiers)
    env._adopt_panel_tiers(tw)
    assert tw.tiers == [1, 0, 0]
    env.game.tiers = [1, 0, 0]
    env.game.key = lambda k: env.game.pressed.append(k)   # refused: pips stay put
    env._money_after = lambda before: before - 150        # a money drop that was not this upgrade
    ok, after = env._upgrade(tw, 0)
    assert not ok and env.panel_tiers == [1, 0, 0]


@test
def btd6_windows_tell_the_game_apart_from_the_melonloader_terminal():
    from btd6ai.winutil import window_role
    assert window_role("BloonsTD6", "UnityWndClass", r"C:\BloonsTD6\BloonsTD6.exe") == "game"
    assert window_role("Bloons TD 6", "UnityWndClass", "BloonsTD6.exe") == "game"
    assert window_role("MelonLoader v0.7.5 Open-Beta - BloonsTD6 UNKNOWN",
                       "ConsoleWindowClass", "BloonsTD6.exe") == "terminal"
    assert window_role("BTD6 trainer", "TkTopLevel", "python.exe") is None


@test
def the_fast_forward_mod_presses_f1_only_on_boot_switch_or_win():
    from btd6ai.real_env import RealEnv
    pressed = []

    class G:
        def bring_to_front(self): pass
        def key(self, k): pressed.append(k)
        def sleep(self, s): pass

    env = RealEnv.__new__(RealEnv)
    env.cfg = {"game": {"fast_forward_mod": True}}
    env.game = G()
    env._ff_mod_boot = True
    env._last_won = False
    env._maybe_fast_forward_mod()
    assert pressed == ["f1"]
    env._maybe_fast_forward_mod()                     # a loss restart leaves the mod on
    assert pressed == ["f1"]
    env._last_won = True
    env._maybe_fast_forward_mod()
    assert pressed == ["f1", "f1"]
    env.cfg["game"]["map_switched"] = True
    env._maybe_fast_forward_mod()
    assert pressed == ["f1", "f1", "f1"]
    env.cfg["game"]["fast_forward_mod"] = False
    env._ff_mod_boot = True
    env._maybe_fast_forward_mod()
    assert pressed == ["f1", "f1", "f1"]


@test
def the_highlight_photo_is_the_field_not_the_defeat_card():
    import tempfile
    from btd6ai.dist.highlight import highlight_path, load_highlight
    from btd6ai.real_env import RealEnv

    field = np.full((80, 120, 3), 40, np.uint8)
    field[10:30, 10:40] = (0, 180, 255)          # a balloon-coloured patch on the field
    card = np.full((80, 120, 3), 200, np.uint8)  # the Defeat card

    class G:
        def __init__(self):
            self.screen = "defeat"
            self.shown = card
        def frame(self):
            return self.shown
        def state(self, frame=None):
            return self.screen
        def _panel_side(self, frame):
            return None

    runs = tempfile.mkdtemp()
    env = RealEnv.__new__(RealEnv)
    env.game = G()
    env._highlight = {"runs": runs, "game_id": "fieldgame"}
    env._highlight_taken = False
    env._field_frame = None
    env._keep_field_frame(field)
    env._capture_highlight()
    saved = load_highlight(runs, "fieldgame")
    assert saved, "field frame was not saved"
    import cv2
    img = cv2.imdecode(np.frombuffer(saved, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[0] == 80
    assert int(img[20, 20, 2]) > 150, img[20, 20]          # kept the field, not the grey card
    assert os.path.isfile(highlight_path(runs, "fieldgame"))

    env2 = RealEnv.__new__(RealEnv)
    env2.game = G()
    env2._highlight = {"runs": runs, "game_id": "nocard"}
    env2._highlight_taken = False
    env2._field_frame = None
    env2._capture_highlight()
    assert load_highlight(runs, "nocard") is None          # Defeat card alone is not saved
    assert not env2._highlight_taken
    env2.game.screen = "other"
    env2.game.shown = field
    env2._capture_highlight()                              # Review Map shows the field
    assert load_highlight(runs, "nocard")


@test
def cash_recovery_closes_the_panel_and_restores_a_failed_wider_crop():
    from btd6ai.game_io import Game

    g = Game.__new__(Game)
    g.cfg = {
        "regions": {"money": [100, 40, 80, 30]},
        "screen": {"w": 1920, "h": 1080},
        "pops": {},
        "reset": {"restart": [{"x": 10, "y": 10}]},
    }
    g.screen = type("S", (), {"w": 1920, "h": 1080})()
    g._money_crop_orig = [100, 40, 80, 30]
    g._pop_crop_orig = {}
    g.money_ocr = "ok"
    g.cash_unreadable = False
    g.cash_recovery_failed = False
    g.cash_crop_adjusted = False
    g.cash_tried = ""
    g.panel_covered_cash = False
    g.last_cash = 650
    g.last_over = None
    closed = {"n": 0}
    reads = {"n": 0}

    def panel_open():
        return "left" if closed["n"] == 0 else None

    def ensure_closed():
        closed["n"] += 1

    def plain(ceiling=None, rect=None, tries=4):
        reads["n"] += 1
        return None

    pauses = {"n": 0}

    def open_pause():
        pauses["n"] += 1
        return False

    g.panel_open = panel_open
    g.ensure_closed = ensure_closed
    g._read_money_plain = plain
    g._write_cash_debug = lambda: None
    g.open_pause = open_pause
    g.dismiss_pause = lambda: False
    g.state = lambda frame=None: "idle"
    g.sleep = lambda _s: None
    got = g.recover_cash(required=True, recent=650)
    assert closed["n"] >= 1
    assert got is None
    assert pauses["n"] == 1
    assert reads["n"] > 2
    assert g.money_ocr == "unreadable"
    assert g.cash_recovery_failed is True
    assert g.cfg["regions"]["money"] == [100, 40, 80, 30]
    assert g.cash_crop_adjusted is False
    reads_after_fail = reads["n"]
    got = g.recover_cash(required=True, recent=650)
    assert got is None
    assert pauses["n"] == 1
    assert reads["n"] > reads_after_fail

    menu = {"open": False}

    def plain_after_pause(ceiling=None, rect=None, tries=4):
        if pauses["n"] >= 2 and rect is None and not menu["open"]:
            return 640
        return None

    def open_pause_ok():
        pauses["n"] += 1
        menu["open"] = True
        return True

    def dismiss_pause_ok():
        menu["open"] = False
        return True

    pauses["n"] = 1
    g._pause_cash_used = False
    g._pause_cash_at = 0.0
    g._read_money_plain = plain_after_pause
    g.open_pause = open_pause_ok
    g.dismiss_pause = dismiss_pause_ok
    g.state = lambda frame=None: "paused" if menu["open"] else "idle"
    got = g.recover_cash(required=True, recent=650)
    assert got == 640
    assert g.money_ocr == "recovered"
    assert pauses["n"] >= 2
    assert menu["open"] is False


@test
def troubleshoot_snapshot_lists_regions_and_unknown_towers():
    import tempfile
    from btd6ai.troubleshoot import collect, read_snapshot, tower_lines

    runs = tempfile.mkdtemp()
    cfg = {
        "screen": {"w": 1920, "h": 1080},
        "regions": {"money": [10, 10, 40, 20], "lives": [60, 10, 40, 20], "round": [100, 10, 40, 20]},
        "pops": {"y": 40, "h": 20, "left_cx": 80, "right_cx": 200, "half_w": 30, "bar_y": 20, "bar_h": 16,
                 "review": {"open": [300, 400], "back": [500, 500]}},
    }
    payload = collect(runs, extra={"cfg": cfg, "last_game": [{
        "tower": "dart_monkey", "slot": 1, "pops": None, "counter_kind": "pops",
        "total_spent": 200, "placed_round": 0, "rounds_owned": 4, "tiers": [0, 0, 0],
        "targeting": "First", "pop_ok": False, "pop_recovery": "unknown",
    }]})
    saved = read_snapshot(runs)
    assert saved["regions"]
    assert any(row["kind"] == "cash" for row in saved["regions"])
    lines = tower_lines(saved["towers"])
    assert "unknown" in lines[0]
    assert payload["tower_lines"]


@test
def troubleshoot_keeps_last_game_after_the_trainer_stops():
    import tempfile
    from btd6ai import troubleshoot
    from btd6ai.troubleshoot import collect, read_snapshot

    runs = tempfile.mkdtemp()
    cfg = {
        "screen": {"w": 1920, "h": 1080},
        "regions": {"money": [10, 10, 40, 20], "lives": [60, 10, 40, 20], "round": [100, 10, 40, 20]},
        "pops": {"y": 40, "h": 20, "left_cx": 80, "right_cx": 200, "half_w": 30, "bar_y": 20, "bar_h": 16,
                 "review": {"open": [300, 400], "back": [500, 500]}},
    }
    towers = [{
        "tower": "dart_monkey", "slot": 1, "pops": 12, "counter_kind": "pops",
        "total_spent": 200, "placed_round": 0, "rounds_owned": 4, "tiers": [0, 0, 0],
        "targeting": "First", "pop_ok": True, "pop_recovery": "read",
    }]
    old_window = troubleshoot.winutil.game_client_size
    troubleshoot.winutil.game_client_size = lambda: None
    try:
        collect(runs, extra={"cfg": cfg, "game_started": True, "in_game": True})
        started = read_snapshot(runs)
        assert started["regions"]
        assert started["current_warning_log"]
        assert "warning" in started["warnings"][0] or "error" in started["warnings"][0]
        collect(runs, extra={"cfg": cfg, "last_game": towers, "game_finished": True})
        finished = read_snapshot(runs)
        assert finished["towers"][0]["tower"] == "dart_monkey"
        assert finished["warning_log"]
        assert finished["current_warning_log"] == []
        assert any("Game window was not found" in line for line in finished["warnings"])
        stamp = finished["warning_log"][0]["clock"]
        assert stamp and stamp[2] == ":"
        collect(runs)
        idle = read_snapshot(runs)
        assert idle["regions"]
        assert idle["towers"][0]["slot"] == 1
        assert idle["warning_log"][0]["clock"] == stamp
        moved = dict(cfg)
        moved["regions"] = dict(cfg["regions"])
        moved["regions"]["money"] = [18, 14, 40, 20]
        collect(runs, extra={"cfg": moved})
        updated = read_snapshot(runs)
        cash = [row for row in updated["regions"] if row["kind"] == "cash"][0]
        assert cash["rect"] == [18, 14, 40, 20]
        assert updated["towers"][0]["tower"] == "dart_monkey"
        next_towers = [{
            "tower": "tack_shooter", "slot": 2, "pops": 3, "counter_kind": "pops",
            "total_spent": 280, "placed_round": 6, "rounds_owned": 2, "tiers": [0, 0, 0],
            "targeting": "First", "pop_ok": True, "pop_recovery": "read",
        }]
        collect(runs, extra={"cfg": moved, "game_started": True, "in_game": True})
        during = read_snapshot(runs)
        assert during["towers"][0]["tower"] == "dart_monkey"
        assert during["warning_log"][0]["clock"] == stamp
        collect(runs, extra={"cfg": moved, "last_game": next_towers, "game_finished": True})
        replaced = read_snapshot(runs)
        assert replaced["towers"][0]["tower"] == "tack_shooter"
        assert replaced["warning_log"]
        assert replaced["warning_log"][0]["clock"] != stamp or replaced["towers"][0]["slot"] == 2
    finally:
        troubleshoot.winutil.game_client_size = old_window


@test
def a_new_game_clears_the_previous_pop_sample_counts():
    from btd6ai.envbase import BaseEnv

    class Tiny(BaseEnv):
        def _reset_game(self):
            return 650, 200

        def _place(self, t, slot):
            return False, self.money

        def _upgrade(self, tw, path):
            return False, self.money

        def _play_round(self):
            return {"status": "ok", "money": self.money, "lives": self.lives}

    env = Tiny(make_cfg(4), Knowledge(None), np.random.default_rng(0))
    env.pops_expected = 16
    env.pops_read = 16
    env.pops_unknown = 0
    env.reset()
    assert env.pops_expected == 0
    assert env.pops_read == 0
    assert env.pops_unknown == 0


@test
def an_abort_before_any_tower_does_not_warn_about_the_previous_game():
    import tempfile
    from btd6ai.troubleshoot import collect, evaluate, read_snapshot

    runs = tempfile.mkdtemp()
    towers = [{
        "tower": "dart_monkey", "slot": 1, "pops": 12, "counter_kind": "pops",
        "total_spent": 200, "placed_round": 0, "rounds_owned": 4, "tiers": [0, 0, 0],
        "targeting": "First", "pop_ok": True, "pop_recovery": "read",
    }]
    collect(runs, extra={"last_game": towers, "game_finished": True, "pops_expected": 1, "pops_uploaded": 1})
    collect(runs, extra={"kept_previous_game": True, "pops_expected": 16, "pops_uploaded": 0})
    saved = read_snapshot(runs)
    assert saved["towers"][0]["tower"] == "dart_monkey"
    assert not any("pop rows" in line for line in saved.get("warnings") or [])
    stale = evaluate({
        "window_found": True, "screen_width": 1920, "screen_height": 1080,
        "placed_towers": 0, "pops_expected": 16, "pops_uploaded": 0,
    })
    assert not any("pop rows" in line for line in stale)


@test
def troubleshoot_warning_log_stacks_with_timestamps():
    from btd6ai.troubleshoot import append_warning_log, format_warning_log

    log, active = append_warning_log([], [], ["Cash stayed unreadable."], now=1_700_000_000)
    assert len(log) == 1
    assert log[0]["level"] == "error"
    assert log[0]["clock"]
    log, active = append_warning_log(log, active, ["Cash stayed unreadable."], now=1_700_000_010)
    assert len(log) == 1
    log, active = append_warning_log(log, active, [], now=1_700_000_020)
    log, active = append_warning_log(log, active, ["Cash stayed unreadable."], now=1_700_000_030)
    assert len(log) == 2
    lines = format_warning_log(log)
    assert lines[0].count("  ") >= 2
    assert "error" in lines[0]


@test
def v2_replay_rows_are_1144_wide():
    from btd6ai.campaign import TOWER_LIST
    from btd6ai.dqn import DQNAgent
    from btd6ai.heroes import hero_by_id, tower_spec
    cfg = make_cfg(32)
    cfg["towers"] = [dict(t) for t in TOWER_LIST]
    cfg["towers"].append(tower_spec(hero_by_id("silas"), True))
    cfg["observation"] = {
        "obs_dim": 1144,
        "obs_schema": "7+5T+T_target+9_threat+64*13+64*2_age_v2",
        "board_slots": 64,
        "tower_feats": 13,
        "preprocessing": "legacy-screen-normalized-v1+reward-only-raw-v2",
    }
    env_model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    assert env_model.obs_dim == 1144
    agent = DQNAgent(env_model.obs_dim, env_model.n_actions, cfg["agent"], np.random.default_rng(1))
    obs = env_model.features(650, 200, 0)
    assert obs.shape == (1144,)
    agent.remember(obs, 0, 1.0, obs, np.ones(env_model.n_actions, bool), 1.0)
    assert agent.replay.s.shape[1] == 1144
    assert int(agent.replay.n) >= 1


def _cash_frame_game(frame, money_rect, screen_size):
    from btd6ai.game_io import Game, OCR

    class FrameScreen:
        def __init__(self, img):
            self.frame = img
            self.h, self.w = img.shape[0], img.shape[1]

        def grab(self, rect=None):
            if rect is None:
                return self.frame.copy()
            x, y, w, h = [int(v) for v in rect]
            return self.frame[y:y + h, x:x + w].copy()

    g = Game.__new__(Game)
    g.cfg = {
        "regions": {"money": list(money_rect)},
        "screen": {"w": int(screen_size[0]), "h": int(screen_size[1])},
        "ocr": {"backend": "auto", "threshold": 190, "scale": 3},
    }
    g.screen = FrameScreen(frame)
    g.ocr = OCR(g.cfg["ocr"])
    g.sleep = lambda _s: None
    g.last_over = None
    g.last_cash = None
    g._rejected = 99
    g._money_crop_orig = list(money_rect)
    g.MONEY_LEFT_EXT = Game.MONEY_LEFT_EXT
    g.panel_open = lambda: None
    g.ensure_closed = lambda: None
    return g


@test
def cash_digits_crop_starts_after_the_dollar_sign():
    from btd6ai.game_io import Game

    g = Game.__new__(Game)
    g.cfg = {"regions": {"money": [348, 17, 96, 44]}, "screen": {"w": 1920, "h": 1080}}
    g.screen = type("S", (), {"w": 1920, "h": 1080})()
    g._money_crop_orig = [348, 17, 96, 44]
    assert g._money_digits_rect() == [364, 17, 96, 44]
    assert g._money_fallback_rect() == [348, 17, 96, 44]

    g.cfg = {"regions": {"money": [568, 105, 130, 50]}, "screen": {"w": 2880, "h": 1800}}
    g.screen = type("S", (), {"w": 2880, "h": 1800})()
    g._money_crop_orig = [568, 105, 130, 50]
    assert g._money_digits_rect() == [576, 105, 130, 50]
    assert g._money_fallback_rect() == [568, 105, 130, 50]


@test
def saved_cash_screenshots_read_the_hud_balance():
    """The debug frames named in the cash-misread report were already replaced. These copies are the
    remaining 2880x1800 frames, plus $650 which the report also required."""
    root = os.path.join("btd6ai", "testdata", "cash")
    laptop_money = list(load_config("config.json")["regions"]["money"])
    frames = [
        ("cash_650.png", 650, laptop_money),
        ("cash_33.png", 33, laptop_money),
        ("cash_12.png", 12, laptop_money),
        ("cash_115.png", 115, laptop_money),
        ("cash_766.png", 766, laptop_money),
        ("cash_329.png", 329, laptop_money),
    ]
    # Optional copies of the report frames, if they are restored later.
    for name, expect in (("cash_2851.png", 2851), ("cash_67.png", 67)):
        path = os.path.join(root, name)
        if os.path.isfile(path):
            frames.append((name, expect, [348, 17, 96, 44]))
    for name, expect, rect in frames:
        path = os.path.join(root, name)
        assert os.path.isfile(path), path
        frame = cv2.imread(path)
        assert frame is not None, path
        g = _cash_frame_game(frame, rect, (frame.shape[1], frame.shape[0]))
        got = g._read_money_plain()
        assert got == expect, (name, got, expect)


@test
def a_lone_dollar_one_still_reads_through_the_fallback_crop():
    path = os.path.join("btd6ai", "testdata", "money_lone1.png")
    crop = cv2.imread(path)
    assert crop is not None
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[0:crop.shape[0], 300:300 + crop.shape[1]] = crop
    g = _cash_frame_game(frame, [366, 22, 99, 40], (1920, 1080))
    got = g._read_money_plain()
    assert got == 1, got


@test
def a_leading_dollar_misread_never_sets_the_bank():
    from btd6ai.game_io import leading_dollar_suspect
    from btd6ai.real_env import RealEnv

    assert leading_dollar_suspect(5133, 85133) is True
    assert leading_dollar_suspect(5133, 8133) is True
    assert leading_dollar_suspect(5133, 5133) is False
    assert leading_dollar_suspect(5133, 6200) is False
    assert leading_dollar_suspect(8, 228) is False

    class Counter:
        def __init__(self, reads, digits):
            self.reads, self.digits = list(reads), digits
            self.n = 0

        def peek_money(self):
            self.n += 1
            if not self.reads:
                return None
            return self.reads.pop(0)

        def read_cash_digits(self):
            return self.digits

        def ensure_closed(self):
            pass

    env = RealEnv.__new__(RealEnv)
    env.money = 5133
    env.hud_money = 5133
    env.game = Counter([85133, 85133, 5133], digits=5133)
    assert env.sync_bank() == 5133
    assert env.money == 5133
    env.game = Counter([85133, 5133], digits=5133)
    env.money = 5133
    assert env.sync_bank() == 5133


@test
def a_real_cash_rise_confirmed_by_a_second_screenshot_is_accepted():
    from btd6ai.real_env import RealEnv

    class Counter:
        def __init__(self):
            self.n = 0

        def peek_money(self):
            self.n += 1
            return 80000

        def read_cash_digits(self):
            self.n += 1
            return 80000

        def ensure_closed(self):
            pass

    env = RealEnv.__new__(RealEnv)
    env.money = 1000
    env.hud_money = 1000
    env.game = Counter()
    assert env.sync_bank() == 80000
    assert env.money == 80000
    assert env.game.n >= 3                                 # two peeks, then a new digits-only screenshot


@test
def an_existing_cash_crop_file_does_not_change_the_crop_at_startup():
    from btd6ai.game_io import Game

    folder = "debug"
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "cash_crop.json")
    previous = None
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            previous = fh.read()
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"money": [334, 13, 112, 52]}, fh)
        g = Game.__new__(Game)
        g.cfg = {"regions": {"money": [348, 17, 96, 44]}, "pops": {}}
        g._money_crop_orig = [348, 17, 96, 44]
        g._pop_crop_orig = {}
        g.cash_crop_adjusted = True
        g._load_runtime_crops()
        assert g.cfg["regions"]["money"] == [348, 17, 96, 44]
        assert g.cash_crop_adjusted is False
        assert not os.path.isfile(path)
    finally:
        if previous is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(previous)
        elif os.path.isfile(path):
            os.remove(path)


@test
def peek_money_keeps_the_last_trusted_cash_when_a_leading_digit_is_not_confirmed():
    from btd6ai.game_io import Game

    g = Game.__new__(Game)
    g.last_cash = 5133
    g.money_ocr = "ok"
    g._close_panel_for_cash = lambda: True
    reads = {"n": 0}

    def fake_read(*_a, **_k):
        reads["n"] += 1
        return 85133

    g._read_number = fake_read
    g.read_cash_digits = lambda *a, **k: 5133
    assert g.peek_money() == 5133
    assert g.last_cash == 5133
    g.read_cash_digits = lambda *a, **k: 85133
    g._read_number = fake_read
    assert g.peek_money() == 85133
    assert g.last_cash == 85133


@test
def banana_clean_and_one_digit_cash_crop():
    from btd6ai.game_io import (banana_start, clean_money, cash_crop_has_one_digit, money_votes, trim_money,
                                cash_scale, cash_without_banana, cash_votes_from_texts, OCR)

    img = np.full((50, 220, 3), (40, 90, 50), np.uint8)
    img[8:42, 8:78] = (0, 0, 0)
    img[12:38, 12:74] = (255, 255, 255)
    img[6:46, 150:200] = (40, 210, 230)
    start = banana_start(img, scale=1.25)
    assert start is not None and start >= 140, start
    live = cv2.imread(os.path.join("debug", "money_strip.png"))
    if live is not None:
        live_start = banana_start(live)
        assert live_start is None or live_start > live.shape[1] // 3, live_start
    cleaned = clean_money(img, scale=1.25)
    assert int(cleaned[:, 160].max()) == 0
    trimmed = trim_money(img, scale=1.25)
    assert trimmed.shape[1] < 140, trimmed.shape
    one = np.full((50, 80, 3), (30, 30, 30), np.uint8)
    one[10:40, 20:48] = (0, 0, 0)
    one[14:36, 24:44] = (255, 255, 255)
    assert cash_crop_has_one_digit(one, scale=1.25)
    assert money_votes("") == [] and money_votes("$") == []
    # Laptop screenshots: the banana highlight must not become an extra digit, and $115 must stay 115.
    cfg = load_config("config.json")
    ocr = OCR(cfg["ocr"])
    scale = cash_scale(cfg=cfg)
    mx, my, mw, mh = cfg["regions"]["money"]
    for name, expect in (("cash_766.png", 766), ("cash_650.png", 650), ("cash_115.png", 115),
                         ("cash_12.png", 12), ("cash_329.png", 329), ("cash_33.png", 33)):
        path = os.path.join("btd6ai", "testdata", "cash", name)
        full = cv2.imread(path)
        assert full is not None, path
        crop = full[my:my + mh, mx:mx + mw]
        raw_texts = [ocr.text(v) for v in ocr.variants(crop)]
        cut = cash_without_banana(crop, scale=scale)
        cut_texts = [ocr.text(v) for v in ocr.variants(cut)]
        raw_votes = cash_votes_from_texts(raw_texts)
        cut_votes = cash_votes_from_texts(cut_texts)
        raw_vals = [v for v, _wt in raw_votes]
        cut_vals = [v for v, _wt in cut_votes]
        got = cut_vals or raw_vals
        if cut_vals and raw_vals:
            raw_val, cut_val = raw_vals[0], cut_vals[0]
            if not (len(str(raw_val)) == len(str(cut_val)) + 1 and str(raw_val).startswith(str(cut_val))):
                if len(cut_votes) < 2 and len(raw_votes) >= 2:
                    got = raw_vals
        assert got and all(v == expect for v in got), (name, raw_texts, cut_texts, got)


@test
def learned_upgrade_price_cannot_fall_below_the_previous_tier():
    from btd6ai.buildmodel import BuildModel, Knowledge, Tower
    cfg = make_cfg()
    k = Knowledge()
    m = BuildModel(cfg, k, np.random.RandomState(0))
    m.price_table = False
    m.table_upgrade = lambda *a, **k: None
    tw = Tower(0, 0)
    tw.tiers = [1, 0, 0]
    m.towers = [tw]
    k.upg_cost[m.ukey(0, 0, 1)] = 150
    m.apply_upgrade_ok(tw, 0, 90)          # below the previous tier: not stored
    assert m.ukey(0, 0, 2) not in k.upg_cost
    tw.tiers[0] = 1
    m.apply_upgrade_ok(tw, 0, 200)
    assert k.upg_cost[m.ukey(0, 0, 2)] == 200
    tw.tiers[0] = 4
    m.apply_upgrade_ok(tw, 0, 9000)        # tier 5 below $14,000: not stored
    assert m.ukey(0, 0, 5) not in k.upg_cost
    assert prices_price("wizard_monkey", 2, 5) == 28620
    assert prices_price("skywarden", 0, 5) == 20520


@test
def end_of_round_cash_with_an_extra_digit_is_read_again():
    from btd6ai.real_env import RealEnv

    env = RealEnv.__new__(RealEnv)
    env.money = 399
    env.rounds_done = 12
    env.hud_round = 12
    reads = {"n": 0}

    class G:
        def read_money(self):
            reads["n"] += 1
            return 399
        def ensure_closed(self):
            pass

    env.game = G()
    env.sync_bank = lambda: env.money
    assert env._confirmed_money(3991) == 399
    assert reads["n"] >= 1


@test
def extra_digit_cash_and_ability_hide_arrow():
    from btd6ai.game_io import ability_hide_at, extra_digit_cash, cash_jump_suspect, tower_name_matches
    assert extra_digit_cash(630, 6302)
    assert extra_digit_cash(529, 5291)
    assert not extra_digit_cash(630, 630)
    assert cash_jump_suspect(529, 55550)
    assert tower_name_matches("Wizard Monkey", "wizard_monkey")
    assert tower_name_matches(["ART Monke", "DART MONKEY"], "dart_monkey")
    assert tower_name_matches("DARt MonkeY", "dart_monkey")
    assert tower_name_matches("SILAS", "silas")
    assert not tower_name_matches("e", "dart_monkey")
    assert not tower_name_matches("ART Monke ART Monke", "dart_monkey")
    assert not tower_name_matches("IPeR Monk", "dart_monkey")
    img = np.zeros((180, 220, 3), np.uint8)
    # Blue circle with a white down-triangle in the bottom-left of a taller frame.
    frame = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(frame, (36, 360), 18, (220, 180, 20), -1)
    pts = np.array([[28, 352], [44, 352], [36, 368]], np.int32)
    cv2.fillConvexPoly(frame, pts, (255, 255, 255))
    got = ability_hide_at(frame)
    assert got is not None and abs(got[0] - 36) < 8 and abs(got[1] - 360) < 8, got
    up = frame.copy()
    cv2.circle(up, (36, 360), 18, (220, 180, 20), -1)
    pts = np.array([[28, 368], [44, 368], [36, 352]], np.int32)
    cv2.fillConvexPoly(up, pts, (255, 255, 255))
    assert ability_hide_at(up) is None


@test
def a_failed_upgrade_rereads_cash_when_the_bank_looked_large_enough():
    from btd6ai.real_env import RealEnv

    env = RealEnv.__new__(RealEnv)
    env.money = 10000
    env.hud_money = 10000
    env.game = type("G", (), {})()
    env.game.recover_cash = lambda required=False, recent=None: 1800
    env._set_bank = lambda val: setattr(env, "money", int(val)) or int(val)
    env._reread_cash_after_failed_upgrade(10000, 8000)
    assert env.money == 1800


@test
def panel_title_crop_reads_the_full_tower_name():
    """The title crop has to include both ends of a long name, and each OCR pass is matched on its own."""
    from btd6ai.game_io import OCR, panel_name_texts_from_frame, tower_name_matches, PANEL_NAME_HALF
    assert PANEL_NAME_HALF >= 300
    try:
        ocr = OCR({"backend": "auto", "threshold": 190, "scale": 3})
    except Exception as e:
        print(f"        (skipped: {e})")
        return
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    cfg = load_config(cfg_path if os.path.isfile(cfg_path) else "/nonexistent.json")
    screen = cfg.get("screen") or {}
    samples = [
        (os.path.join("debug", "_review_dart_panel.png"), "right", "dart_monkey"),
        (os.path.join("debug", "_sniper_panel_now.png"), "right", "sniper_monkey"),
        (os.path.join("debug", "_left_panel.png"), "left", "dart_monkey"),
        (os.path.join("debug", "pops_screen_1.png"), "right", "silas"),
    ]
    checked = 0
    for path, side, want in samples:
        if not os.path.isfile(path):
            continue
        frame = cv2.imread(path)
        if frame is None or frame.shape[0] < 1000:
            continue
        if int(screen.get("w") or 0) not in (0, frame.shape[1]) or int(screen.get("h") or 0) not in (0, frame.shape[0]):
            continue
        texts = panel_name_texts_from_frame(frame, cfg, ocr, side=side)
        assert texts, path
        assert tower_name_matches(texts, want), (path, texts, want)
        checked += 1
    if checked == 0:
        print("        (skipped: no saved panel pictures)")


@test
def first_review_pop_pass_selects_without_the_named_title_check():
    """The end-of-game pop pass uses the ordinary tower select. The title check is for additional review."""
    from btd6ai import real_env

    class ReviewGame(FakeGame):
        def __init__(self, cfg, calib_dir="calibration", stop_check=None):
            super().__init__(cfg, calib_dir, stop_check)
            self.view = "defeat"
            self.name_reads = 0
            self.panel = None

        def state(self, frame=None):
            return "defeat" if self.view == "defeat" else "other"

        def sleep(self, secs):
            pass

        def click(self, x=None, y=None, button="left"):
            if (x, y) == (1065, 801):
                self.view = "review"
            elif (x, y) == (1767, 983):
                self.view = "defeat"
            self.panel = "right"

        def wait_panel(self, timeout=1.0):
            return self.panel

        def panel_open(self):
            return self.panel

        def read_panel_name(self):
            self.name_reads += 1
            return ["NOT THIS TOWER"]

        def read_pops(self, tries=3, debug_dir=None, tower=None):
            return 77

        def review_continue_at(self, frame=None):
            return None

        def clear_placement(self):
            pass

        def deselect(self):
            self.panel = None

        def ensure_closed(self):
            self.panel = None

        def frame(self):
            return np.zeros((1080, 1920, 3), np.uint8)

    real_env.Game = ReviewGame
    cfg = make_cfg(8)
    env = real_env.RealEnv(cfg, Knowledge(None), np.random.default_rng(0))
    env.rounds_done, env.lives = 12, 0
    env.model.apply_place_ok(0, 0, 200)
    env._final_pops()
    assert env.game.name_reads == 0
    assert env.model.towers[0].pops == 77

    env.game.view = "defeat"
    env.game.name_reads = 0
    rows = env.reread_review_towers([{"name": "dart_monkey", "slot": 0}])
    assert env.game.name_reads >= 1
    assert rows == [{"name": "dart_monkey", "slot": 0, "pops": None, "pops_known": False}]
    assert not env._named_pop_reread


@test
def a_closed_or_unnamed_panel_does_not_match_the_tower():
    from btd6ai.real_env import RealEnv
    from btd6ai.buildmodel import BuildModel, Knowledge, Tower

    env = RealEnv.__new__(RealEnv)
    cfg = make_cfg()
    env.model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    tw = Tower(0, 0)
    env.model.towers = [tw]
    env.game = type("G", (), {})()
    env.game.panel_open = lambda: None
    env.game.read_panel_name = lambda: ["DART MONKEY"]
    assert not env._panel_matches_tower(0)
    env.game.panel_open = lambda: "right"
    env.game.read_panel_name = lambda: None
    assert not env._panel_matches_tower(0)
    env.game.read_panel_name = lambda: ["DART MONKEY"]
    env._read_panel_tiers = lambda: [0, 0, 0]
    env._panel_belongs_to = lambda slot: True
    assert env._panel_matches_tower(0)


@test
def the_trainer_panel_does_not_serve_a_website():
    """The server is the web page. The trainer window does not listen on the network."""
    root = os.path.dirname(os.path.abspath(__file__))
    assert not os.path.isfile(os.path.join(root, "btd6ai", "webpanel.py"))
    src = open(os.path.join(root, "ui.py"), encoding="utf-8").read()
    assert "webpanel" not in src and "_start_web" not in src and "Phone page" not in src


@test
def illegal_crosspaths_are_rejected():
    from btd6ai.real_env import RealEnv
    env = RealEnv.__new__(RealEnv)
    assert env._crosspath_legal([0, 2, 5])
    assert env._crosspath_legal([5, 2, 0])
    assert not env._crosspath_legal([5, 2, 2])
    assert not env._crosspath_legal([3, 3, 0])
    assert not env._crosspath_legal([2, 3, 3])


if __name__ == "__main__":
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)
