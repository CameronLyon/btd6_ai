"""Shared environment logic. RealEnv (screen + mouse) and SimEnv (fake game) only implement
the four low-level hooks; all bookkeeping, rewards and 'learning what works' lives here so the
simulator exercises exactly the same code the real game does."""
import logging

import numpy as np

from .buildmodel import BuildModel
from . import scoring
from .scoring import Ledger


class GameStateError(RuntimeError):
    """The bot lost track of the game (OCR failed, unknown screen, ...)."""


class UserStop(Exception):
    """User pressed the stop hotkey."""


class AutomationHeld(Exception):
    """A server stop or kill arrived while the bot was in the middle of an action."""


class BaseEnv:
    hero_slot = None                    # (set again by reset(); the defaults keep a never-reset env safe to read)
    hero_placed_round = None
    hero_pops = None
    hero_pops_round = None

    def __init__(self, cfg, knowledge, rng):
        self.cfg = cfg
        self.k = knowledge
        self.rng = rng
        self.model = BuildModel(cfg, knowledge, rng)
        self.n_actions = self.model.n_actions
        self.obs_dim = self.model.obs_dim
        self.rw = cfg["reward"]
        self.money = 0
        self.lives = cfg["game"]["start_lives"]
        self.rounds_done = 0
        self.stats = {}
        self._end_pops_read = False
        self._highlight_taken = False
        self._last_won = False

    # ---- hooks -------------------------------------------------------------------------
    def _reset_game(self):
        """Start a brand-new game. Return (money, lives)."""
        raise NotImplementedError

    def _place(self, t, slot):
        """Try to buy tower type t at slot. Return (ok, money_after)."""
        raise NotImplementedError

    def _upgrade(self, tw, path):
        """Try to upgrade `tw` along `path`. Return (ok, money_after)."""
        raise NotImplementedError

    def _cash_drop_consistent(self, before, after, cost):
        """True when both cash readings agree with a real spend. Extra-digit jumps are not a price."""
        try:
            before, after, cost = int(before), int(after), int(cost)
        except (TypeError, ValueError):
            return False
        if cost <= 0 or after > before:
            return False
        b, a = str(before), str(after)
        if len(b) == len(a) + 1 and b.startswith(a):
            return False
        if len(a) == len(b) + 1 and a.startswith(b):
            return False
        return True

    def _merge(self, donor, recipient, path):
        """Merge the donor Beast Handler's beast on `path` into the recipient's. Return True if the game did it."""
        return False

    def _play_round(self):
        """Start the next round and wait for it to finish.
        Return dict(status='ok'|'defeat'|'victory', money=int, lives=int)."""
        raise NotImplementedError

    # ---- gym-ish API -------------------------------------------------------------------
    def reset(self):
        self.money, self.lives = self._reset_game()
        self.rounds_done = 0
        self.model.reset()
        self.model.begin_game()
        self.stats = {"place_ok": 0, "place_fail": 0, "upg_ok": 0, "upg_fail": 0, "merge_ok": 0, "merge_fail": 0}
        self.step_no = 0                 # env steps taken this game (one per stored transition)
        self.pops_expected = 0
        self.pops_read = 0
        self.pops_unknown = 0
        self.pop_recovery = {}
        self.pops_recovery_used = False
        self.hero_done = False
        self.hero_tries = 0
        self._hero_floor = 0
        self.hero_slot = None
        self.hero_placed_round = None
        self.hero_pops = None
        self.hero_pops_round = None
        self.lost_to = []
        self.death_round = None
        self._end_pops_read = False
        self._highlight_taken = False
        self._field_frame = None
        self._field_live = False
        self._curiosity_left = float(self.rw.get("curiosity_cap", 0.0))
        self.lives_at_start = int(self.lives)
        self.lives_obs = int(self.lives)
        self._startup_judged = False
        self.dud_startup = ""
        self.ledger = Ledger()
        self.score_text = ""
        self.target_mismatches = []
        from .dist.trace import note
        hero = self._hero_cfg() or {}
        note("hero_reset", hero=hero.get("name") or "", as_tower=bool(hero.get("as_tower")),
             tries=0, placed=False)
        self._hero_step()
        self.model.update_trial(self.rounds_done)
        return self.features()

    def _hero_cfg(self):
        hero = self.cfg.get("hero")
        return hero if hero and hero.get("enabled", True) else None

    def _hero_price(self, hero=None):
        """What the bot believes the hero costs: the price learnt from a real placement (kept in the knowledge file of
        this stage), else the configured one - and never less than what a refused placement already showed it is not."""
        hero = hero or self._hero_cfg() or {}
        base = int(hero.get("cost", 650))
        learnt = self.k.place_cost.get("hero:" + str(hero.get("name", "hero")))
        return max(int(learnt) if learnt else base, getattr(self, "_hero_floor", 0))

    def _hero_step(self):
        """Rule-based (not learned): put the hero down as soon as he is affordable. While he is not affordable
        and the game is past `save_from_round`, spending is put on hold so the money can pile up for him."""
        hero = self._hero_cfg()
        # as_tower: he is a normal buy the network can choose. This rule only runs for the
        # older setups that place him the moment he is affordable.
        if hero is None or self.hero_done or hero.get("as_tower"):
            self.model.hold_spending = False
            return
        log = logging.getLogger("env")
        name = hero.get("name", "hero")
        cost = self._hero_price(hero)
        if self.money >= cost:
            free, why = self.model.hero_slot_order()       # his spot is chosen from what he popped there before
            free = free[:4]
            before = self.money
            for slot in free:
                before = self.money
                ok, after = self._place_hero(hero, slot)
                self.money = after
                if ok:
                    self.model.taken.add(slot)
                    self.hero_slot, self.hero_done = slot, True
                    self.hero_placed_round = self.rounds_done
                    spent = getattr(self, "bank_before", before) - after
                    if 0.6 * hero.get("cost", 650) <= spent <= 1.6 * hero.get("cost", 650):
                        self.k.place_cost["hero:" + str(name)] = int(spent)      # the real price, for the next games
                    log.info("hero %s placed at slot %d for $%d, money now %d (%s)", name, slot, spent, after,
                             why if slot == free[0] else "his first choice was refused")
                    break
            else:
                bank = self.money
                if bank < 1.3 * cost:
                    # probably just short of his real price: wait for more money (and keep saving for him)
                    self._hero_floor = bank + 1
                    log.warning("hero %s was not placed with $%d: he must cost more than that - saving up for more", name, bank)
                else:
                    self.hero_tries += 1
                    log.warning("hero %s was not placed with $%d (try %d of 3)", name, bank, self.hero_tries)
                if self.hero_tries >= 3:
                    log.warning("could not place the hero %s - playing without him", name)
                    self.hero_done = True
        self.model.hold_spending = (not self.hero_done and self.rounds_done >= hero.get("save_from_round", 6)
                                    and self.money < self._hero_price(hero))

    def _place_hero(self, hero, slot):
        """Try to place the hero at slot. Return (ok, money_after)."""
        return False, self.money

    def _adopt_panel_tiers(self, tw):
        """Replace this tower's remembered levels with the ones just read off its panel."""
        observed = getattr(self, "panel_tiers", None)
        if not observed or tw is None:
            return
        try:
            tiers = [int(v) for v in observed]
        except (TypeError, ValueError):
            return
        if len(tiers) != 3 or any(v < 0 or v > 5 for v in tiers):
            return
        before = list(tw.tiers)
        tw.tiers[:] = tiers
        if any(tiers[i] >= 5 > before[i] for i in range(3)):
            tw.t5_round = self.model.round_now
        if before != tiers:
            logging.getLogger("env").info(
                "owned levels for %s@slot %s taken from the panel: %s -> %s",
                self.model.name(tw.t), tw.slot, before, tiers)

    def _set_pursuit(self, tw):
        """Press Tab until a just-finished Heli is on Pursuit. The real game does this; the simulator has no targeting."""
        return

    def _buy_with(self, tw):
        """Buy the upgrades this tower is placed together with (Heli: top path to tier 2), then set Pursuit.

        If one does not go through, stop. The must-have rule then
        keeps offering that upgrade before anything else. These buys do not add points."""
        spec = self.model.towers_cfg[tw.t].get("buy_with") or ()
        if not spec:
            return 0.0
        log = logging.getLogger("env")
        done = True
        for p, tier in spec:
            while tw.tiers[p] < int(tier):
                before = self.money
                ok, after = self._upgrade(tw, p)
                self.money = after
                before = getattr(self, "bank_before", before)
                if not ok:
                    self._adopt_panel_tiers(tw)
                    log.warning("%s@slot %s: the bundled upgrade on path %d did not go through - it stays first in line",
                                self.model.name(tw.t), tw.slot, p + 1)
                    done = False
                    break
                cost = before - after
                panel = getattr(self, "last_upgrade_price", None)
                if panel:
                    cost = panel
                elif not self._cash_drop_consistent(before, after, cost):
                    cost = 0
                self.model.apply_upgrade_ok(tw, p, cost)
                self._adopt_panel_tiers(tw)
                self.stats["upg_ok"] += 1
                log.info("bundled upgrade %s@slot %s path %d -> tier %d", self.model.name(tw.t), tw.slot, p + 1, tw.tiers[p])
            if not done:
                break
        if done:
            self._set_pursuit(tw)
        return 0.0

    def _read_pops(self, slot):
        """Select the tower on `slot`, read its pop counter, deselect. Return int or None."""
        return None

    def _retarget(self, t):
        """Cycle the targeting of every tower of type t one step. Return how many towers were switched (the simulator has no
        targeting: it just counts them)."""
        return sum(1 for tw in self.model.towers if tw.t == t)

    # ---- pop counters ---------------------------------------------------------------------
    def sample_pops(self):
        """Read every tower's pop counter once the game is over. During play the counters stay unread."""
        log = logging.getLogger("env")
        got, total = 0, 0
        samples = []
        for tw in self.model.towers:
            kind = self.model.counter_kind(tw)
            if kind == "none":
                # A support tower has no pop counter. Do not store a fabricated zero.
                tw.pops = None
                samples.append(self.model.tower_facts(tw, self.rounds_done))
                continue
            try:
                v = self._read_pops(tw.slot)
            except GameStateError as e:
                log.warning("pop reading failed on slot %d: %s", tw.slot, e)
                v = None
            if v is None:
                samples.append(self.model.tower_facts(tw, self.rounds_done))
                continue
            if tw.pops is not None and (v < tw.pops or v > 10 * tw.pops + 3000):
                samples.append(self.model.tower_facts(tw, self.rounds_done))
                continue          # counters only go up; anything else is a misread
            same = [other for other in self.model.towers
                    if other is not tw and other.pops is not None and int(other.pops) == int(v) and int(v) >= 100]
            if same:
                log.warning("slot %d read the same pop count %d as slot %d - closing the panel and reading again",
                            tw.slot, v, same[0].slot)
                closer = getattr(getattr(self, "game", None), "ensure_closed", None)
                if closer is not None:
                    closer()
                try:
                    again = self._read_pops(tw.slot)
                except GameStateError:
                    again = None
                if again is not None and int(again) != int(v):
                    v = again
                elif again is None or int(again) == int(v):
                    log.warning("slot %d still matches slot %d at %d pops - leaving the count unknown",
                                tw.slot, same[0].slot, v)
                    tw.pops = None
                    samples.append(self.model.tower_facts(tw, self.rounds_done))
                    continue
            tw.pops, tw.pops_spent = v, tw.spent
            tw.pops_round = self.rounds_done + (1 if self.lives <= 0 else 0)    # the round we lost counts too
            samples.append(self.model.tower_facts(tw, self.rounds_done))
            if self.model.is_income(tw):
                log.info("income tower %s@%d: its counter reads %d (cash generated; %.1fx the $%d put into it)",
                         self.model.name(tw.t), tw.slot, v, v / max(1, tw.spent), tw.spent)
                got += 1
                continue                  # (cash is not pops: keep it out of the pop total)
            got += 1
            total += v
        expected = 0
        read = 0
        unknown = 0
        for tw in self.model.towers:
            kind = self.model.counter_kind(tw)
            if kind == "none":
                continue
            expected += 1
            if tw.pops is None:
                unknown += 1
            else:
                read += 1
        self.pops_expected = expected
        self.pops_read = read
        self.pops_unknown = unknown
        log.info("pops sampled on %d/%d towers (total %d) at round %d", got, len(self.model.towers), total,
                 self.rounds_done)
        from .dist.trace import note
        note("pops", samples=samples)
        self._sample_hero_pops()

    def _sample_hero_pops(self):
        """Silas's own pop counter (he is not one of the towers): read like theirs, kept for hero_eff."""
        if self.hero_slot is None:
            return
        log = logging.getLogger("env")
        try:
            v = self._read_pops(self.hero_slot)
        except GameStateError as e:
            log.warning("pop reading failed on Silas's slot %d: %s", self.hero_slot, e)
            v = None
        if v is None:
            if not getattr(self, "_hero_pops_missed", False):
                self._hero_pops_missed = True
                log.warning("Silas's pop counter could not be read (slot %d) - the hero-spot record learns nothing from this game "
                            "until it can", self.hero_slot)
            return
        if self.hero_pops is not None and (v < self.hero_pops or v > 10 * self.hero_pops + 3000):
            return                      # counters only go up: a misread
        self.hero_pops = v
        self.hero_pops_round = self.rounds_done + (1 if self.lives <= 0 else 0)
        log.info("Silas@%d: %d pops at round %d", self.hero_slot, v, self.rounds_done)

    def _review_pops(self):
        """Hook: on the Defeat screen, read the final pop counters (real game: via the Review Map button)."""
        return

    def _final_pops(self):
        """Read the pop counters once, after the game has ended. Earlier observations stay as they were."""
        pc = self.cfg.get("pops") or {}
        capture = getattr(self, "_capture_highlight", None)
        if capture is not None:
            capture()
        if self._end_pops_read or not pc.get("enabled", True) or not self.model.towers:
            return
        self._end_pops_read = True
        try:
            self._review_pops()
        except GameStateError as e:
            logging.getLogger("env").warning("final pop check failed: %s", e)

    def finish_episode(self):
        """Game over: learn from the last pop readings. Returns a short report for the notes."""
        try:
            rep = self.model.learn_pops(lost=self.lives <= 0)
        except Exception as e:      # never let bookkeeping kill a run
            logging.getLogger("env").warning("learn_pops failed: %s", e)
            return ""
        try:
            note = self.model.learn_hero(self.hero_slot, self.hero_pops, self.hero_placed_round, self.hero_pops_round)
            if note:
                logging.getLogger("env").info("hero spot%s", note)
                rep = (rep or "") + note
        except Exception as e:
            logging.getLogger("env").warning("learn_hero failed: %s", e)
        return rep

    def zero_pop_towers(self):
        """Towers that ended the game without a single pop (see BuildModel.zero_pop_towers)."""
        return self.model.zero_pop_towers()

    def tier5_rewards(self):
        """[(tower, raw score, reward)] - see BuildModel.tier5_rewards."""
        return self.model.tier5_rewards(self.rw)

    def low_tier_towers(self, min_tier=3, min_rounds=2):
        """Towers that ended the game below `min_tier` - see BuildModel.low_tier_towers."""
        return self.model.low_tier_towers(min_tier, min_rounds)

    def features(self):
        return self.model.features(self.money, self.lives, self.rounds_done)

    def valid_mask(self):
        return self.model.mask(self.money)

    def forced_action(self):
        """The action the force-spend rule insists on (most expensive affordable upgrade), or None."""
        a = self.model.forced_priority(self.money)      # a Heli's two Pursuit upgrades come before anything else
        if a is None:
            a = self.model.forced_trial(self.money)     # then the new-type trial tower
        return a if a is not None else self.model.forced_upgrade(self.money)

    def forced_if_declined(self):
        """The agent chose to start the round: the upgrade to buy instead, if the bank covers EVERY upgrade on offer (the most
        expensive one), else None. Works on a board that is not built out too."""
        return self.model.forced_upgrade(self.money, declined=True)

    def defeat_cost(self):
        """Losing the game costs 20, whatever round it happened on. Rounds already survived keep their own points."""
        return abs(float(scoring.LOSS))

    def _score_rounds(self, n_rounds, lives_after, won=False, lost=False):
        """Points for the rounds just finished, from the life counter before and after them."""
        if not hasattr(self, "ledger"):
            self.ledger = Ledger()
        before = int(getattr(self, "lives_obs", self.lives))
        after = int(lives_after)
        self.lives_obs = after
        lost_n = max(0, before - after)
        gained_n = max(0, after - before)
        points = self.ledger.add(n_rounds, lost_n, gained_n, won=won, lost=lost)
        from .dist.trace import note
        note("reward", rounds=int(n_rounds), lives_lost=int(lost_n), lives_gained=int(gained_n),
             won=bool(won), lost=bool(lost), points=float(points))
        self._judge_startup(after)
        return points

    def _judge_startup(self, lives_after):
        """The first round of the game: if the life total moved, that startup is not used again."""
        if getattr(self, "_startup_judged", False):
            return
        self._startup_judged = True
        self.model.note_startup_lives(getattr(self, "lives_at_start", self.lives), lives_after)
        self.dud_startup = ""

    def step(self, a):
        m = self.model
        self.cash_short = False
        self._hero_step()
        self.model.update_trial(self.rounds_done)
        act = m.decode(a)
        m.round_now = self.rounds_done
        info = {"event": act[0], "status": "ok", "desc": "start round"}
        reward = 0.0
        done = False

        if act[0] == "start":
            m.started = True
            res = self._play_round()
            m.actions_since_start = 0
            m.targets_this_round = 0
            m.phase_fails = 0
            m.key_fails.clear()
            m.place_fails_phase = 0
            self.money = res["money"]
            if res["status"] == "defeat":
                self._last_won = False
                # Auto-start runs several rounds inside one play. Count the ones the round counter moved
                # through, or a loss at round 12 is scored as if the game ended on round 6.
                # The round it just sent is the one in the observation this reward is stored against, so a
                # death is tied to the special bloons that round sends.
                sent = int(m.first_round) + int(self.rounds_done)
                jumped = max(0, int(res.get("rounds") or 0))
                died = sent + jumped
                from .rounds import threats as round_threats
                lost = round_threats(died, round_set=getattr(m, "round_set", "standard"))
                info["death_round"] = died
                info["lost_to"] = lost
                self.death_round = died
                self.lost_to = list(lost)
                if lost:
                    info["desc"] = "lost on round %d to %s" % (died, ", ".join(lost))
                else:
                    info["desc"] = "lost on round %d" % died
                self.rounds_done += jumped
                self.lives = 0
                self._final_pops()
                reward = self._score_rounds(jumped, 0, lost=True)
                done = True
                info["status"] = "defeat"
            else:
                n_rounds = max(1, int(res.get("rounds", 1)))      # Apopalypse: the rounds run on while the bot is busy
                self.rounds_done += n_rounds
                self.lives = res["lives"]
                seen = res.get("lives_seen", self.lives)
                reward = self._score_rounds(n_rounds, seen, won=(res["status"] == "victory"))
                if res["status"] == "victory":
                    self._last_won = True
                    m.round_now = self.rounds_done
                    self._final_pops()
                    done = True
                    info["status"] = "victory"

        elif act[0] == "target":
            t = act[1]
            if t not in m.retargetable_types():
                m.actions_since_start += 1
                info["event"] = "target_none"
            else:
                n = self._retarget(t)
                m.apply_retarget(t)
                info["desc"] = "targeting: cycled %d %s" % (n, m.name(t))
                info["event"] = "target_ok" if n else "target_miss"
                self.stats["target"] = self.stats.get("target", 0) + 1

        elif act[0] == "merge":
            pairs = m.merge_pairs()
            if not pairs:
                m.actions_since_start += 1
                info["event"] = "merge_nopair"
            else:
                d, r, p = pairs[0]
                info["desc"] = "merge %s@slot %d -> @slot %d path %d" % (m.name(d.t), d.slot, r.slot, p + 1)
                if self._merge(d, r, p):
                    m.apply_merge(d, r, p)
                    self.stats["merge_ok"] += 1
                    info["event"] = "merge_ok"
                else:
                    m.apply_merge_fail(d, r, p)
                    self.stats["merge_fail"] += 1
                    info["event"] = "merge_fail"

        elif act[0] == "place":
            t = act[1]
            if len(act) > 2 and act[2] in m.free_slots(t):
                slot = act[2]                       # the network chose the slot too (buy tower t on slot s)
                if not m.started:
                    rate, n = m._open_rate(f"{m.name(t)}|{slot}")
                    logging.getLogger("env").info("opening: %s -> slot %d (its own pick; this spot got past the opening in %.0f%% of %d "
                                                  "games; with the tower(s) already down: %.0f%%)", m.name(t), slot, 100 * rate, n,
                                                  100 * m.opening_score(t, slot))
            else:
                slot = m.pick_slot(t)
            if slot is None:
                m.actions_since_start += 1
                info["event"] = "place_noslot"
            else:
                info["desc"] = f"buy {m.name(t)} @slot {slot}"
                before = self.money
                ok, after = self._place(t, slot)
                self.money = after
                before = getattr(self, "bank_before", before)
                if ok:
                    m.apply_place_ok(t, slot, before - after)
                    m.towers[-1].step = self.step_no
                    self.stats["place_ok"] += 1
                    info["event"] = "place_ok"
                    reward += self._buy_with(m.towers[-1])
                elif getattr(self, "cash_short", False):
                    # The counter was short of the price. Not a refused spot, so the slot is not blamed and the
                    # gap between rounds is not spent hunting nearby cells.
                    m.actions_since_start += 1
                    info["event"] = "place_skip"
                else:
                    m.apply_place_fail(t, slot)
                    self.stats["place_fail"] += 1
                    info["event"] = "place_fail"

        else:  # upgrade
            _, t, p = act
            tw = m.upgrade_target(t, p)
            if tw is None:
                m.actions_since_start += 1
                info["event"] = "upg_notarget"
            else:
                info["desc"] = f"upgrade {m.name(t)}@slot {tw.slot} path {p + 1} -> tier {tw.tiers[p] + 1}"
                before = self.money
                ok, after = self._upgrade(tw, p)
                self.money = after
                before = getattr(self, "bank_before", before)
                if getattr(self, "cash_short", False) and not ok:
                    # The bank cannot cover the price we already know. The panel was not opened.
                    self._adopt_panel_tiers(tw)
                    m.actions_since_start += 1
                    info["event"] = "upg_skip"
                elif ok:
                    cost = before - after
                    panel = getattr(self, "last_upgrade_price", None)    # what the button itself said, if it was read
                    if panel:
                        cost = panel
                    elif not self._cash_drop_consistent(before, after, cost):
                        cost = 0
                    tw.sel_fails = 0
                    m.apply_upgrade_ok(tw, p, cost)
                    self._adopt_panel_tiers(tw)
                    tw.upg_steps.append(self.step_no)
                    if tw.tiers[p] == 5:
                        tw.t5_step = self.step_no               # the end-of-game tier-5 reward is booked on this step
                    self.stats["upg_ok"] += 1
                    info["event"] = "upg_ok"
                elif getattr(self, "blameless_fail", False):
                    self._adopt_panel_tiers(tw)
                    if getattr(self, "wrong_panel", False):
                        m.note_wrong_panel(tw)      # another tower's panel opened: leave this slot alone for a few rounds
                    elif getattr(self, "select_failed", False):
                        m.note_select_fail(tw)      # nothing selected the tower: stop re-asking for a few rounds
                    m.actions_since_start += 1      # a misclick, not a refused purchase: keep it out of the knowledge
                    m.phase_fails += 1
                    m.note_key_fail(tw, p)
                    self.stats["upg_fail"] += 1
                    info["event"] = "upg_miss"
                else:
                    self._adopt_panel_tiers(tw)
                    m.apply_upgrade_fail(tw, p, before)
                    self.stats["upg_fail"] += 1
                    info["event"] = "upg_fail"

        self._hero_step()
        self.model.update_trial(self.rounds_done)
        self._curiosity(a)          # still counts how often the action was tried; that count is not points
        info.update(rounds_done=self.rounds_done, lives=self.lives, money=self.money)
        self.step_no += 1
        return self.features(), float(reward), done, info

    def _curiosity(self, a):
        """A small bonus for an action this map has rarely tried. Zero when no visit table is attached (tests, old callers).
        The bonus shrinks with the square root of how often the action has been taken, and the game cannot earn more than
        `curiosity_cap` from it."""
        visits = getattr(self, "visits", None)
        if visits is None:
            return 0.0
        a = int(a)
        if not (0 <= a < len(visits)):
            return 0.0
        seen = float(visits[a])
        visits[a] = seen + 1.0
        left = float(getattr(self, "_curiosity_left", 0.0))
        if left <= 0:
            return 0.0
        scale = float(self.rw.get("curiosity_start" if a == 0 else "curiosity_bonus", 0.0))
        if scale <= 0:
            return 0.0
        bonus = scale / ((seen + 1.0) ** 0.5)
        bonus = min(bonus, float(self.rw.get("curiosity_step_cap", bonus)), left)
        self._curiosity_left = left - bonus
        return bonus
