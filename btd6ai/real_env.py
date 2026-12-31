"""The real BTD6 environment: drives the game through the screen, keyboard and mouse."""
import logging
import math
import os
import time

import cv2

from . import actions
from . import prices as price_table
from . import trackscan
from .envbase import AutomationHeld, BaseEnv, GameStateError
from .game_io import (
    Game, Screen, cash_jump_suspect, cash_reads_agree, extra_digit_cash, large_cash_rise,
    leading_dollar_suspect, save_debug_image, tower_name_matches)
from .hudmap import adapt_cfg_to_screen, screen_scale

log = logging.getLogger("env")

TAKE_AIM_SECS = 15.0     # how long Desperado's Take Aim buff lasts on the tower it was aimed at


def _banana_digit(old, new):
    """True when `new` is `old` with one extra digit stuck on the end.

    The banana icon sits in the cash box. '$186' then reads as 1867, and '$629' as 6291.
    """
    try:
        before, after = str(int(old)), str(int(new))
    except (TypeError, ValueError):
        return False
    return len(after) == len(before) + 1 and after.startswith(before) and int(old) > 0


class RealEnv(BaseEnv):
    def __init__(self, cfg, knowledge, rng, stop_check=None, calib_dir="calibration"):
        # Tests swap in a fake Game. Those configs are already in the pixels the fake screen uses.
        if getattr(Game, "__name__", "") == "Game":
            screen = Screen()
            try:
                adapt_cfg_to_screen(cfg, screen.w, screen.h)
            finally:
                screen.close()
        super().__init__(cfg, knowledge, rng)
        if (cfg.get("upgrade_prices") or {}).get("table", True):
            self.model.enable_price_table()
        self.model.limit_place_fails = bool(cfg.get("place_fail_cap", True))
        self.game = Game(cfg, calib_dir, stop_check)
        self.tm = cfg["timing"]
        self.start_money = cfg["game"]["start_money"]
        self._ff = False   # is fast-forward on? The button looks identical at 1x and 3x, so we track it ourselves
        self._ff_mod_boot = True          # first game of this trainer run: the fast-forward mod still needs F1
        self._last_won = False            # a win leaves the map, which turns the mod back off
        self.panel_tiers = None
        self._field_frame = None          # last playing-field frame, kept for the end-of-game highlight
        self._field_live = False          # True when that frame was taken while a round was running
        # first game of this run: the game on screen may be a leftover (see _reset_game) - except when the campaign
        # has just launched it from the menu and checked the start money itself
        self._unverified = not cfg["game"].get("fresh_launch", False)
        self._aim_pending = {}      # slot -> failed tries: Dartlings whose aim is not locked yet (retried before each round)
        self._aim_mortar = set()    # slots in _aim_pending that hold a Mortar (its target is SET with a click, not locked with Tab)
        self._heat = None           # where the bloons really travel (trackscan.TrackHeat), learned while rounds run
        self._heat_prev = None      # (frame, time) of the previous look
        self._heat_saved = 0.0
        self._heat_err = False
        self.opening_cash = None
        self.money_ocr = "ok"
        self.cash_unreadable = False
        self.cash_recovery_failed = False
        self.cash_crop_adjusted = False
        self.cash_tried = ""
        self.hud_round_failed = False
        self.end_hud_round = None
        self.pop_recovery = {}
        self.pops_recovery_used = False
        self.pops_expected = 0
        self.pops_read = 0
        self.pops_unknown = 0
        self.last_game_towers = []
        self.pop_crop_off_screen = False
        self._abilities_hidden = False

    # ---- new game ------------------------------------------------------------------------
    def _test_game_begun(self, money, lives):
        """Test mode only: why the game on screen is NOT at its start ('' when it is fresh or when that can't be told).
        A fresh game shows the start cash, the start lives and the first round on the HUD; anything else means it was played."""
        game = self.cfg["game"]
        start_money, start_lives = int(game.get("start_money") or 0), int(game.get("start_lives") or 0)
        if start_money and int(money) != start_money:
            return "cash $%s, a new game has $%s" % (money, start_money)
        if start_lives and int(lives) != start_lives:
            return "%s lives, a new game has %s" % (lives, start_lives)
        try:
            rng = self.game.read_round_range()
        except Exception:                      # noqa: BLE001 - an unreadable round counter is not a reason to restart
            rng = None
        first = int(game.get("first_round") or 0)
        if rng and first and int(rng[0]) != first:
            return "round %s, a new game starts at round %s" % (rng[0], first)
        return ""

    def _fast_forward_mod_on(self):
        return bool((self.cfg.get("game") or {}).get("fast_forward_mod"))

    def _auto_ability_mod_on(self):
        cfg = getattr(self, "cfg", None) or {}
        return bool((cfg.get("game") or {}).get("auto_ability_mod"))

    def _maybe_aim_mod_target(self):
        """If AutoAbilityMod left an ability waiting for a tower, click one before the next action."""
        if not self._auto_ability_mod_on():
            return
        g = getattr(self, "game", None)
        visible = getattr(g, "placing_visible", None) if g is not None else None
        if visible is not None and visible() is True:
            self._aim_ability()

    def _maybe_fast_forward_mod(self):
        """Press F1 only when the mod would otherwise be off: trainer boot, map switch, or after a win.

        F1 is a toggle. A loss restarts the same map and leaves the mod on, so another press would turn it off.
        """
        if not self._fast_forward_mod_on():
            return
        switched = bool((self.cfg.get("game") or {}).get("map_switched"))
        if not (self._ff_mod_boot or switched or self._last_won):
            return
        g = self.game
        try:
            front = getattr(g, "bring_to_front", None)
            if front is not None:
                front()
            else:
                g.focus()
            with actions.doing("fast forward mod"):
                g.key("f1")
            g.sleep(0.25)
            why = "trainer started" if self._ff_mod_boot else ("map switched" if switched else "after a win")
            log.info("fast-forward mod: pressed F1 (%s)", why)
        except Exception as exc:
            log.warning("fast-forward mod: could not press F1 (%s)", exc)
        self._ff_mod_boot = False
        self._last_won = False
        if switched:
            self.cfg.setdefault("game", {})["map_switched"] = False

    def _reset_game(self):
        g = self.game
        g.focus()
        if not self.cfg["game"].get("ff_persists", False):
            self._ff = False
        self._cont_started = False                       # Apopalypse: has Play been pressed in this game yet?
        self._aim_pending = {}
        self._aim_mortar = set()
        self._valid_pts = None          # the sweep may have just been rewritten; reload its cells on the next placement
        self._heat_prev = None
        self._pops_unreachable = {}
        self._cont_hud = int(self.cfg["game"].get("first_round", 1))    # the round the HUD showed last
        self.opening_cash = None
        self._abilities_hidden = False
        self.hud_round_failed = False
        self.end_hud_round = None
        self.pop_recovery = {}
        self.pops_recovery_used = False
        self.pops_expected = 0
        self.pops_read = 0
        self.pops_unknown = 0
        tried_menu = False
        test_restarts = 0                                # Test mode: restarts of a game that had already begun (at most 2 a call)
        for attempt in range(5):
            # first look: allow up to 30 s so a round that is still running (3x speed) can finish
            st = g.wait_state(("idle", "defeat", "victory", "paused"), timeout=30 if attempt == 0 else 10)
            if st == "paused":
                log.info("pause menu is open - clicking Continue")
                g.dismiss_pause()
                continue
            if st in ("defeat", "victory"):
                log.info("on the %s screen - starting a new game", st)
                g.end_screen_reset(st)
                continue
            if st == "idle":
                money = g.read_money()
                if self.cfg["game"].get("test"):
                    # Play the game that is already up. A CHIMPS game with the lives changed still counts.
                    lives = g.read_lives(default=self.cfg["game"].get("start_lives", 1))
                    self._unverified = False
                    why = self._test_game_begun(money, lives)
                    if why and test_restarts < 2:
                        # The game on screen is not at its start (the bot was stopped mid-game, or the map was played a bit
                        # by hand): the bot's own picture of the board would be blind, so start the map over first.
                        test_restarts += 1
                        log.info("test mode: the game on screen has already begun (%s) - restarting the map first", why)
                        try:
                            g.restart_game()
                        except GameStateError as e:
                            log.warning("restart did not go through: %s", e)
                        continue
                    self.start_money = int(money)
                    self._note_opening_cash(money)
                    log.info("test mode: playing the game on screen ($%s, %s lives), not checking it against a mode",
                             money, lives)
                    self._remember_hud(money, lives)
                    self._maybe_fast_forward_mod()
                    return money, lives
                if self._unverified:
                    # Money alone can't tell a fresh game from a leftover one (a game stopped mid-way happened to hold
                    # ~$650), and a leftover game may also still be fast-forwarded - our Space press would then switch
                    # it OFF. So the first game of every run is always a clean restart.
                    self._unverified = False
                    log.info("bot just started (money %s) - restarting the game so round, towers and speed are known", money)
                    try:
                        g.restart_game()
                    except GameStateError as e:
                        log.warning("restart did not go through: %s", e)
                    continue
                if abs(money - self.start_money) <= 0.1 * self.start_money:
                    lives = g.read_lives(default=self.cfg["game"]["start_lives"])
                    self._note_opening_cash(money)
                    self._remember_hud(money, lives)
                    self._maybe_fast_forward_mod()
                    return money, lives
                log.warning("Play button visible but money is %s (expected ~%s) - a game is already in progress",
                            money, self.start_money)
                try:
                    g.restart_game()
                except GameStateError as e:
                    log.warning("restart did not go through: %s", e)
                continue
            if g.try_recover():
                continue
            if not tried_menu and self.cfg["reset"].get("from_menu"):
                # Unknown screen: maybe a restart dropped us on the main menu. Try Play -> map -> difficulty -> mode.
                tried_menu = True
                log.warning("unknown screen - trying the main-menu -> new game clicks")
                try:
                    g.menu_reset()
                except GameStateError as e:
                    log.warning("menu clicks did not get us into a game: %s", e)
                continue
            break
        raise GameStateError("could not get BTD6 into a fresh game at round 1. Put the game on the map screen "
                             "(Play button visible) or on the Defeat screen and start again.")

    # ---- buying / upgrading --------------------------------------------------------------
    def _money_after(self, before):
        """Read the money right after a buy/upgrade click. When a purchase can't be afforded the counter
        flashes red for about a second and the OCR returns junk (seen as 2201), so ignore readings that are
        impossibly high and, if nothing sensible is readable, wait out the flash and look again.

        `self._expect_spend` (set by the caller just before, used once): what the click should have cost. When the counter stays unreadable (live: $921 - a $920 Dartling = '$1'
        read as nothing, so the whole game was thrown away and the trainer quit with 'could not read the money counter') the
        balance is estimated as before - expect_spend and self.money_estimated is set; the caller must then confirm from the
        screen that the purchase really happened. Without `expect_spend` the error is raised as before."""
        g = self.game
        # A tower on the right opens its panel on the left, and that panel covers the cash counter.
        # Seen live: Silas's panel was open and every money look failed, including the read after his purchase.
        closer = getattr(g, "ensure_closed", None)
        if closer is not None:
            closer()
        expect_spend = getattr(self, "_expect_spend", None)
        self._expect_spend = None
        self.income_jump = False
        self.money_estimated = False
        overs = []
        for i in range(3):
            try:
                reader = getattr(g, "read_money", None)
                if reader is None:
                    raise GameStateError("could not read the money counter")
                try:
                    val = reader(ceiling=before + 300, allow_pause=(i == 2))
                except TypeError:
                    val = reader(ceiling=before + 300)
                g.dump_money(str(val))
                # A purchase that leaves the same balance is suspect: the counter may have missed the drop.
                if int(val) == int(before):
                    g.sleep(0.4)
                    try:
                        again = reader(ceiling=before + 300)
                    except TypeError:
                        again = reader()
                    except GameStateError:
                        again = None
                    if again is not None and abs(int(again) - int(before)) > 5:
                        log.info("cash stayed at $%d after a purchase - second look is $%d", val, again)
                        val = again
                return val
            except GameStateError as e:
                overs.append(getattr(e, "over", None))
                if i == 2:
                    # Seen live (round 54, $946 -> $4,676 within two seconds): late-game rounds pay out thousands almost at
                    # once, so a real balance sat above the +300 ceiling for every read and the stage declared the game lost.
                    # The red flash of a refused purchase lasts about a second, so a value that was read stably on all three
                    # looks (over 2 s) and never went down is real money, not junk.
                    vals = [o[0] for o in overs if o and o[1] >= 2]
                    if len(vals) == 3 and vals[0] <= vals[1] <= vals[2] and vals[2] <= before + 100000:
                        log.warning("money went from %s to %s within a purchase and stayed there for three reads - "
                                    "taking it as income, not junk", before, vals[2])
                        self.income_jump = True
                        return vals[2]
                    if expect_spend and not any(overs):
                        est = max(0, int(before) - int(expect_spend))
                        log.warning("money counter unreadable after the click (bank was $%s, expected price $%s) - going on with "
                                    "an estimate of $%d if the screen confirms the purchase", before, expect_spend, est)
                        self.money_estimated = True
                        self.money_ocr = "estimated"
                        game = getattr(self, "game", None)
                        if game is not None:
                            game.money_ocr = "estimated"
                        return est
                    raise
                g.sleep(0.7)

    # ---- selecting a tower ------------------------------------------------------------------
    # A tower is drawn about 45 px ABOVE its slot point, and the hit area is around the body. Towers stacked close together
    # (three Desperados 88 px apart in one column) can leave the bottom one's slot point on bare ground just under it, so a
    # click there selects nothing - one Desperado ate 23 upgrade attempts that way. So when the slot point misses, click up the
    # tower body, and remember the spot that worked.
    BODY_PX = 42                        # where a tower's body is centred, above its slot point
    CLICK_DYS = (0, -22, -42, -60)      # spots tried, in order (the remembered one first)

    def _tower_on(self, slot):
        for tw in self.model.towers:
            if tw.slot == slot:
                return tw
        return None

    def _click_key(self, slot):
        tw = self._tower_on(slot)
        return "%s|%d" % (self.model.name(tw.t) if tw else "?", slot)

    def _click_spots(self, slot):
        """[(dy, x, y)] to try on `slot`: the remembered spot first, the slot point, then up the body. A spot above the slot
        point is only used if it is clearly nearer this tower's body than any other tower's body (never select a neighbour)."""
        x, y = self._point(slot)
        others = [self._point(o.slot) for o in self.model.towers if o.slot != slot]
        hero = getattr(self, "hero_slot", None)
        if hero is not None and hero != slot:
            others.append(self._point(hero))
        known = self.k.click_dy.get(self._click_key(slot))
        sy = screen_scale(getattr(self, "cfg", None) or {})[1]
        dys = tuple(int(round(d * sy)) for d in self.CLICK_DYS)
        known_live = None if known is None else int(round(known * sy)) if abs(known) > 0 else 0
        # Remembered offsets were stored in this screen's pixels after the first successful click.
        if known is not None and known not in self.CLICK_DYS:
            known_live = known
        order = ([known_live] if known_live is not None else []) + [d for d in dys if d != known_live]
        body = max(1, int(round(self.BODY_PX * sy)))
        near = max(1, int(round(14 * sy)))
        spots = []
        for dy in order:
            cx, cy = x, y + dy
            if dy != 0:
                own = abs(dy + body)
                if any(math.hypot(cx - ox, cy - (oy - body)) < own + near for ox, oy in others):
                    continue
            spots.append((dy, cx, cy))
        return spots

    def _select_tower(self, slot, wait=0.8):
        """Click the tower on `slot` until its info panel opens. Returns the panel side ('left'/'right') or None when no spot
        selected anything. The first spot that works is remembered for this tower type on this slot."""
        g = self.game
        spots = self._click_spots(slot)
        for i, (dy, cx, cy) in enumerate(spots):
            with actions.doing("select tower"):
                g.click(cx, cy)
            side = g.wait_panel(wait)
            if side:
                key = self._click_key(slot)
                if dy != 0 and self.k.click_dy.get(key) != dy:
                    self.k.click_dy[key] = dy
                    log.info("slot %d: the slot point selects nothing, but a click %d px higher does - remembered", slot, -dy)
                elif dy == 0 and key in self.k.click_dy:
                    del self.k.click_dy[key]          # the plain point works after all (the tower changed?)
                return side
            if i < len(spots) - 1:
                g.clear_placement()
        self._select_fail_picture(slot, spots)
        return None

    def _select_fail_picture(self, slot, spots):
        """Keep a picture (the spots tried are circled) of the first few towers that could not be selected."""
        try:
            seen = self.__dict__.setdefault("_select_fail_pics", {})
            if seen.get(slot, 0) >= 1 or len(seen) >= 2:
                return
            seen[slot] = seen.get(slot, 0) + 1
            img = self.game.frame().copy()
            for _, cx, cy in spots:
                cv2.circle(img, (int(cx), int(cy)), 10, (0, 0, 255), 2)
            save_debug_image("select_fail_slot%d.png" % slot, img, keep_prefix="select_fail_", keep=2)
        except Exception:
            pass

    def _set_pursuit(self, tw):
        """Buying Pursuit already puts the Heli on Pursuit. Leave that targeting alone."""
        log.info("%s at slot %s: Pursuit is already set, targeting left unchanged",
                 self.model.name(tw.t), tw.slot)

    def _retarget(self, t):
        """Select each tower of type t and press Tab once: that cycles its targeting (First -> Last -> Close -> Strong ...).
        Returns how many towers it was pressed on."""
        g = self.game
        done = 0
        for tw in [w for w in self.model.towers if w.t == t]:
            try:
                g.clear_placement()
                g.ensure_closed()
                if self._select_tower(tw.slot, wait=0.8):
                    with actions.doing("targeting"):
                        g.key("tab")
                    g.sleep(0.25)
                    done += 1
            finally:
                g.deselect()
        if not getattr(self, "_retarget_logged", False) and done:
            self._retarget_logged = True
            log.info("targeting: pressed Tab on %d %s tower(s) (first switch of this run)", done, self.model.name(t))
        return done

    def _learned_price_ok(self, tw, path, price):
        """A learned upgrade price must not sit below the previous tier of the same path, or under the tier-5 floor."""
        try:
            price = int(price)
        except (TypeError, ValueError):
            return False
        if price <= 0:
            return False
        tier = int(tw.tiers[path]) + 1
        if tier >= 5 and price < int(getattr(self.model, "tier5_min", 14000) or 14000):
            return False
        if tier >= 2:
            prev = self.k.upg_cost.get(self.model.ukey(tw.t, path, tier - 1))
            if prev is not None and price < int(prev):
                return False
        return True

    def _panel_belongs_to(self, slot):
        """True when the open panel looks like this slot's tower. Unknown reads are left as belonging."""
        tw = next((w for w in self.model.towers if w.slot == slot), None)
        if tw is None:
            return False
        reader = getattr(self.game, "read_upgrade_prices", None)
        if reader is None or not self.model.table_knows(tw.t):
            return True
        try:
            prices = reader()
        except Exception:
            return True
        if not prices:
            return True
        name = self.model.name(tw.t)
        mult = self.model.cost_mult
        matched = 0
        for q, price in prices.items():
            if price_table.plausible_tiers(name, q, price, mult) or price_table.tiers_matching(name, q, price, mult):
                matched += 1
        return matched > 0

    def _pop_count_possible(self, pops):
        """A single tower cannot have popped millions by the round just played."""
        try:
            pops = int(pops)
        except (TypeError, ValueError):
            return False
        if pops < 0:
            return False
        rnd = int(getattr(self, "rounds_done", 0) or 0) + 1
        # Round 39 on this map totals about 11,300 pops across the board. One tower with far more than that is a misread.
        return pops <= max(20000, rnd * 4000)

    def _crosspath_legal(self, tiers):
        """At most two paths upgraded, and only one path at tier 3 or higher."""
        try:
            tiers = [int(v) for v in tiers]
        except (TypeError, ValueError):
            return False
        if len(tiers) != 3 or any(v < 0 or v > 5 for v in tiers):
            return False
        upgraded = sum(1 for v in tiers if v > 0)
        high = sum(1 for v in tiers if v >= 3)
        return upgraded <= 2 and high <= 1

    def _panel_matches_tower(self, slot):
        """True when a panel is open and its title names this tower. A missing read is not a match."""
        tw = next((w for w in self.model.towers if w.slot == slot), None)
        if tw is None:
            return False
        panel = getattr(self.game, "panel_open", None)
        if panel is not None:
            try:
                if not panel():
                    return False
            except Exception:
                return False
        want = self.model.name(tw.t)
        reader = getattr(self.game, "read_panel_name", None)
        seen = None
        if reader is not None:
            try:
                seen = reader()
            except Exception:
                seen = None
        if not seen or not tower_name_matches(seen, want):
            return False
        tiers = self._read_panel_tiers()
        if tiers is not None and [int(v) for v in tw.tiers] != [int(v) for v in tiers]:
            # A neighbor can share a name. The owned pips have to match the recorded tower.
            if self._crosspath_legal(tiers):
                tw.tiers = [int(v) for v in tiers]
            else:
                return False
        if tiers is not None and not self._crosspath_legal(tiers):
            return False
        return self._panel_belongs_to(slot)

    def _select_named_tower(self, slot, wait=0.8):
        """Open the named tower. The first click may have opened a neighbor."""
        g = self.game
        if self._select_tower(slot, wait=wait) and self._panel_matches_tower(slot):
            return True
        x0, y0 = self._point(slot)
        offsets = ((-18, 0), (18, 0), (0, -18), (0, 18), (-12, -12), (12, 12), (0, -36))
        for dx, dy in offsets:
            g.ensure_closed()
            with actions.doing("select tower"):
                g.click(int(x0 + dx), int(y0 + dy))
            if g.wait_panel(wait) and self._panel_matches_tower(slot):
                return True
        return bool(self._select_tower(slot, wait=wait) and self._panel_matches_tower(slot))

    def _read_pops(self, slot):
        g = self.game
        g.clear_placement()
        g.ensure_closed()
        dead = self.__dict__.setdefault("_pops_unreachable", {})
        end_review = bool(getattr(self, "_end_pops_read", False))
        if not end_review and self.rounds_done - dead.get(slot, -99) < 10:
            return None                                       # no spot selected it a moment ago: do not waste 3 s again
        recovery = "normal"
        # The first Review Map pass selects the tower the way a normal pop read does. Named reselect,
        # nearby offsets, and the title check are for the server's additional-review reread.
        named = bool(getattr(self, "_named_pop_reread", False))
        opener = self._select_named_tower if named else self._select_tower
        if not opener(slot, wait=0.6):
            if not end_review:
                dead[slot] = self.rounds_done
                return None
            self.pops_recovery_used = True
            recovery = "reopen"
            g.ensure_closed()
            if not opener(slot, wait=1.0):
                dead[slot] = self.rounds_done
                self.pop_recovery[int(slot)] = "select failed"
                return None
        wait_panel = getattr(g, "wait_panel", None)
        if wait_panel is not None:
            side = wait_panel(1.0)
        else:
            side = g.panel_open() if hasattr(g, "panel_open") else True
        if end_review and not side:
            self.pops_recovery_used = True
            recovery = "reopen"
            g.sleep(0.4)
            side = wait_panel(1.2) if wait_panel is not None else None
            if not side:
                self.pop_recovery[int(slot)] = "panel did not open"
                return None
        g.sleep(0.45)
        dbg = None
        if getattr(self, "_debug_pops", 0) > 0:          # keep screenshots of the first few readings for checking
            self._debug_pops -= 1
            dbg = "debug"
            save_debug_image("pops_screen_%d.png" % self._debug_pops, g.frame(), keep_prefix="pops_", keep=4)
        try:
            tw = next((w for w in self.model.towers if w.slot == slot), None)
            tower = self.model.name(tw.t) if tw is not None else None
            pops = g.read_pops(debug_dir=dbg, tower=tower)
            belongs = self._panel_matches_tower if named else self._panel_belongs_to
            if pops is not None and not belongs(slot):
                log.warning("pop read on slot %s: the open panel is not this tower's - reading again", slot)
                g.ensure_closed()
                if opener(slot, wait=1.0):
                    pops = g.read_pops(debug_dir=dbg, tower=tower)
                    if pops is not None and not belongs(slot):
                        pops = None
            keep_impossible = bool(getattr(self, "_keep_impossible_pops", False))
            if pops is not None and not self._pop_count_possible(pops) and not keep_impossible:
                log.warning("pop count %s on slot %s is impossible for round %s - ignored",
                            pops, slot, getattr(self, "rounds_done", "?"))
                pops = None
            if pops is None and end_review:
                self.pops_recovery_used = True
                recovery = "other side / wider crop"
                other = None
                panel = getattr(g, "panel_open", None)
                if panel is not None:
                    other = panel()
                if other is None:
                    g.ensure_closed()
                    self._select_tower(slot, wait=1.0)
                    if wait_panel is not None:
                        wait_panel(1.0)
                pops = g.read_pops(debug_dir=dbg or "debug", tower=tower)
            self._check_targeting(slot)
            if pops is None:
                self.pop_recovery[int(slot)] = "unknown"
                try:
                    save_debug_image("pops_unreadable_slot%d.png" % slot, g.frame(), keep_prefix="pops_unreadable_", keep=4)
                except Exception:
                    pass
            else:
                self.pop_recovery[int(slot)] = recovery
            return pops
        finally:
            g.deselect()

    def _check_targeting(self, slot):
        """While the tower panel is open for the pop check, read the targeting and compare it with the belief."""
        tw = next((w for w in self.model.towers if w.slot == slot), None)
        if tw is None or self.model.towers_cfg[tw.t].get("no_target"):
            return
        try:
            seen = self.game.read_targeting()
        except Exception as exc:
            log.warning("targeting check failed on %s@%d: %s", self.model.name(tw.t), slot, exc)
            return
        if not seen:
            log.warning("targeting check: %s@%d panel was open but the targeting word could not be read (believed %s)",
                        self.model.name(tw.t), slot, self.model.target_name(tw) or "?")
            return
        mismatch = self.model.apply_target_reading(tw, seen)
        if mismatch is None:
            return
        log.warning("targeting mismatch: %s@%d believed %s, screen shows %s",
                    mismatch["tower"], slot, mismatch["believed"], mismatch["seen"])
        book = getattr(self, "target_mismatches", None)
        if book is None:
            self.target_mismatches = []
            book = self.target_mismatches
        book.append(mismatch)

    def _keep_field_frame(self, frame, live=False):
        """Remember a frame of the playing field while the map is visible.

        A frame from a running round is kept ahead of a later between-round frame, so the
        highlight still shows the bloons that were on the track.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return
        if getattr(self, "_field_live", False) and not live:
            return
        side = None
        panel = getattr(self.game, "_panel_side", None)
        if callable(panel):
            try:
                side = panel(frame)
            except Exception:
                side = None
        if side:
            return
        self._field_frame = frame.copy()
        self._field_live = bool(live)

    def _poll_state(self):
        """Read the screen once, and keep the frame when the playing field is showing."""
        g = self.game
        frame = None
        grab = getattr(g, "frame", None)
        if callable(grab):
            try:
                frame = grab()
            except Exception:
                frame = None
        try:
            st = g.state(frame) if frame is not None else g.state()
        except TypeError:
            st = g.state()
        if frame is not None and st in ("idle", "other"):
            self._keep_field_frame(frame, live=(st == "other"))
        return st

    def _capture_highlight(self):
        """Photograph the playing field once, before Review Map or any tower click.

        The Victory or Defeat card covers the field, so that screen is never saved. The photo is
        the last field frame kept while the round was running, or the field now if it is visible.
        If neither is ready yet, capture waits for Review Map. A missing photo must not stop the
        game or the upload.
        """
        info = getattr(self, "_highlight", None)
        if not info or getattr(self, "_highlight_taken", False):
            return
        runs, game_id = info.get("runs"), info.get("game_id")
        if not runs or not game_id:
            return
        try:
            from btd6ai.dist.highlight import highlight_path, save_highlight
            if os.path.isfile(highlight_path(runs, game_id)):
                self._highlight_taken = True
                return
            st = None
            frame = None
            try:
                frame = self.game.frame()
                st = self.game.state(frame)
            except Exception:
                try:
                    st = self.game.state()
                except Exception:
                    st = None
            chosen = None
            kept = getattr(self, "_field_frame", None)
            if kept is not None and (st in ("victory", "defeat") or getattr(self, "_field_live", False)):
                chosen = kept
            elif st in ("idle", "other") and frame is not None:
                chosen = frame
            elif kept is not None:
                chosen = kept
            if chosen is None:
                if st in ("victory", "defeat"):
                    log.info("highlight photo waiting: the %s card covers the field", st)
                    return
                log.warning("highlight photo was not saved for game %s", game_id)
                self._highlight_taken = True
                return
            self._highlight_taken = True
            path = save_highlight(runs, game_id, chosen)
            if not path:
                log.warning("highlight photo was not saved for game %s", game_id)
                return
            log.info("highlight photo saved: %s", path)
        except Exception as exc:
            log.warning("highlight photo failed: %s", exc)

    def _review_pops(self):
        """Read the final pop counters after the game ends.

        A loss opens Review Map, reads every tower, then returns to the Defeat screen.
        A win tries the board once. The Victory card has no Review Map, so a covered
        board is left unread instead of clicking every tower through the card.
        """
        g = self.game
        self._capture_highlight()
        st = g.state()
        if st == "victory":
            self._read_victory_pops()
            return
        rv = (self.cfg.get("pops") or {}).get("review")
        if not rv:
            return
        g.sleep(self.tm["after_end_wait"])                   # let the defeat panel finish popping in
        if g.state() != "defeat":
            log.warning("expected the Defeat screen before the final pop check, saw %r - skipping it", g.state())
            return
        first = not getattr(self, "_review_seen", False)
        if first:
            self._review_seen = True
            self._debug_pops = 2
        shots = [("before", g.frame())]
        opened = False
        clicks = [rv["open"]] + ([rv["open_alt"]] if rv.get("open_alt") else [])
        for attempt in range(2):
            for pt in clicks:
                with actions.doing("review map"):
                    g.click_checked(*pt)
                g.sleep(rv.get("wait", 2.0))
                if g.state() != "defeat":       # the map view is up (the Review Map button moves with the layout)
                    opened = True
                    break
                shots.append(("after_click_%d_%d_%d" % (attempt, pt[0], pt[1]), g.frame()))
            if opened:
                break
            self.pops_recovery_used = True
            log.warning("Review Map did not open on attempt %d - retrying the open and open_alt clicks", attempt + 1)
        if not opened:
            log.warning("Review Map did not open - skipping the final pop check")
            # Keep what the Defeat screen looked like (first 4 misses only) so the button positions can be checked.
            n = getattr(self, "_review_miss_snaps", 0)
            if n < 1:
                self._review_miss_snaps = n + 1
                for tag, fr in shots:
                    if fr is not None:
                        save_debug_image("review_miss_%d_%s.png" % (n, tag), fr, keep_prefix="review_miss_", keep=2)
                log.info("saved the Defeat screen to debug/review_miss_%d_*.png", n)
            self._note_end_hud_round()
            return
        if first:
            save_debug_image("review_open.png", g.frame())
        self._capture_highlight()          # Review Map shows the field if no earlier frame was kept
        try:
            self.sample_pops()
            self._reread_illegal_crosspaths()
        finally:
            self._click_review_continue(rv)
            self._note_end_hud_round()

    def _read_victory_pops(self):
        """Read pops on a win if the board is visible. Do not keep clicking a tower hidden by the Victory card."""
        if not self.model.towers:
            self._note_end_hud_round()
            return
        slot = self.model.towers[0].slot
        if not self._select_tower(slot, wait=0.6):
            log.warning("Victory card still covers the board, so the final pop counters stay unknown")
            self._note_end_hud_round()
            return
        self.game.deselect()
        self.sample_pops()
        self._reread_illegal_crosspaths()
        self._note_end_hud_round()

    def _reread_illegal_crosspaths(self):
        """A panel that shows 5-2-2 is a bad read. Re-open the tower. Do not guess a legal path."""
        g = getattr(self, "game", None)
        if g is None:
            return
        for tw in list(self.model.towers):
            if self._crosspath_legal(tw.tiers):
                continue
            log.warning("%s@%d has illegal tiers %s - reading the upgrade panel again",
                        self.model.name(tw.t), tw.slot, tw.tiers)
            try:
                g.ensure_closed()
                if self._select_named_tower(tw.slot, wait=1.0):
                    tiers = self._read_panel_tiers()
                    if tiers is not None and self._crosspath_legal(tiers):
                        tw.tiers = [int(v) for v in tiers]
            except Exception as exc:
                log.warning("could not reread tiers on slot %s (%s)", tw.slot, exc)
            finally:
                try:
                    g.deselect()
                except Exception:
                    pass

    def reread_review_towers(self, review_towers):
        """Second pop read for the towers the server sent back. Other towers stay as uploaded."""
        out = []
        g = getattr(self, "game", None)
        opened = False
        st = None
        if g is not None:
            try:
                st = g.state()
            except Exception:
                st = None
        if st == "defeat":
            opened = self._reopen_review_map()
        self._end_pops_read = True
        self._keep_impossible_pops = True
        self._named_pop_reread = True
        try:
            for item in review_towers or []:
                name = str((item or {}).get("name") or "")
                try:
                    slot = int((item or {}).get("slot"))
                except (TypeError, ValueError):
                    continue
                tw = next((w for w in self.model.towers if int(w.slot) == slot), None)
                kind = self.model.counter_kind(tw) if tw is not None else "pops"
                pops = None
                known = False
                if tw is None or g is None or (st == "defeat" and not opened):
                    pops, known = None, False
                elif kind == "none":
                    pops, known = None, False
                else:
                    try:
                        got = self._read_pops(slot)
                    except Exception:
                        got = None
                    if got is None:
                        pops, known = None, False
                    else:
                        pops, known = int(got), True
                        tw.pops = int(got)
                out.append({"name": name or (self.model.name(tw.t) if tw is not None else ""),
                            "slot": slot, "pops": pops, "pops_known": known})
        finally:
            self._keep_impossible_pops = False
            self._named_pop_reread = False
            rv = (self.cfg.get("pops") or {}).get("review") or {}
            if opened and rv.get("back"):
                try:
                    self._click_review_continue(rv)
                except Exception as exc:
                    log.warning("could not leave Review Map after the additional read (%s)", exc)
        return out

    def _reopen_review_map(self):
        g = self.game
        rv = (self.cfg.get("pops") or {}).get("review") or {}
        if not rv.get("open"):
            return False
        clicks = [rv["open"]] + ([rv["open_alt"]] if rv.get("open_alt") else [])
        for pt in clicks:
            try:
                g.click_checked(*pt)
            except Exception:
                try:
                    g.click(*pt)
                except Exception:
                    continue
            g.sleep(rv.get("wait", 2.0))
            try:
                if g.state() != "defeat":
                    return True
            except Exception:
                return True
        return False

    def _note_end_hud_round(self):
        """HUD round at the end of the game. Do not guess completed+6 unless the live read agrees."""
        try:
            pair = self.game.read_round_range()
        except Exception:
            pair = None
        if pair:
            self.hud_round, self.hud_last = int(pair[0]), int(pair[1])
            self.end_hud_round = int(pair[0])
            self.hud_round_failed = False
            return
        try:
            rnd = self.game.read_round()
        except Exception:
            rnd = None
        if rnd is not None:
            self.hud_round = int(rnd)
            self.end_hud_round = int(rnd)
            self.hud_round_failed = False
            return
        self.end_hud_round = None
        self.hud_round_failed = True
        log.warning("end-of-game HUD round read failed")

    def _click_review_continue(self, rv):
        g = self.game
        pt = g.review_continue_at()
        if pt is None:
            pt = (int(rv["back"][0]), int(rv["back"][1]))
        log.info("review map: clicking Continue at (%s, %s)", pt[0], pt[1])
        with actions.doing("continue"):
            g.click(pt[0], pt[1])
        g.sleep(rv.get("wait", 2.0))
        if g.wait_state(("defeat",), timeout=8) == "defeat":
            return
        log.warning("did not land back on the Defeat screen after Review Map - clicking Continue again")
        again = g.review_continue_at() or pt
        with actions.doing("continue"):
            g.click(again[0], again[1])
        g.sleep(2.0)
        if g.wait_state(("defeat",), timeout=6) != "defeat":
            raise GameStateError("could not get back to the Defeat screen after the Review Map pop check")

    def _opening_cash_plausible(self, money):
        """A Test opening balance is the mode start, not that number with an extra digit."""
        try:
            money = int(money)
        except (TypeError, ValueError):
            return False
        start = int((self.cfg.get("game") or {}).get("start_money") or 650)
        if money < 0:
            return False
        if extra_digit_cash(start, money) or extra_digit_cash(money, start):
            return False
        if money > max(start + 80, int(start * 1.5)):
            return False
        return True

    def _note_opening_cash(self, money):
        """Keep the first successful cash integer of the game. Prefer the pre-spend opening read."""
        if self.opening_cash is not None:
            return
        try:
            got = int(money)
        except (TypeError, ValueError):
            self.opening_cash = None
            return
        if not self._opening_cash_plausible(got):
            recover = getattr(getattr(self, "game", None), "recover_cash", None)
            again = None
            if recover is not None:
                try:
                    again = recover(required=False, recent=None)
                except Exception:
                    again = None
            if again is not None and self._opening_cash_plausible(again):
                log.info("opening cash $%s was not a plausible Test balance - using $%s", got, int(again))
                got = int(again)
            else:
                log.warning("opening cash $%s is not a plausible Test balance - leaving it unread", got)
                self.opening_cash = None
                return
        self.opening_cash = got

    def _note_cash_state(self):
        game = getattr(self, "game", None)
        if game is None:
            return
        self.money_ocr = str(getattr(game, "money_ocr", self.money_ocr) or self.money_ocr)
        self.cash_unreadable = bool(getattr(game, "cash_unreadable", False))
        self.cash_recovery_failed = bool(getattr(game, "cash_recovery_failed", False))
        self.cash_crop_adjusted = bool(getattr(game, "cash_crop_adjusted", False))
        self.cash_tried = str(getattr(game, "cash_tried", "") or "")

    def _remember_hud(self, money, lives):
        """Remember the numbers on the game's own counters, for the panel."""
        self.hud_money = int(money)
        self.hud_lives = int(lives)
        self._note_opening_cash(money)
        self._note_cash_state()
        try:
            pair = self.game.read_round_range()
        except (GameStateError, AttributeError):
            pair = None
        if pair:
            self.hud_round, self.hud_last = int(pair[0]), int(pair[1])

    def _publish_hud(self, force=False):
        """Read cash, lives and the round, and send them to the panel. A bad read keeps the previous number."""
        g = self.game
        self._maybe_hide_abilities()
        peek = getattr(g, "peek_hud", None)
        if peek is None:
            return
        hud = peek()
        money, lives, rnd = hud.get("money"), hud.get("lives"), hud.get("round")
        if money is not None and 0 <= int(money) <= 500000:
            self.hud_money = int(money)
        if lives is not None and 0 <= int(lives) <= 500:
            self.hud_lives = int(lives)
        if rnd is not None:
            rnd = int(rnd)
            first = int(self.cfg["game"].get("first_round", 1))
            last = int(self.cfg["game"].get("last_round", rnd))
            prev = getattr(self, "hud_round", None)
            if first - 1 <= rnd <= last + 1 and (prev is None or rnd <= prev + 8):
                self.hud_round = rnd
        feed = getattr(self, "feed", None)
        if feed is not None:
            feed.note_hud(self, force=force)

    def _peek_cash(self):
        g = getattr(self, "game", None)
        fn = getattr(g, "peek_money", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:
            return None

    def _set_bank(self, val):
        val = int(val)
        old = int(self.money)
        self.money = val
        self.hud_money = val
        if abs(val - old) > 20:
            log.info("bank is $%d (was $%d)", val, old)
        return val

    def sync_bank(self):
        """Plan the next buy on what the counter says now.

        The figure kept from the end of a round is one OCR look. A high misread ($1,466 held while the counter
        said $981, or $228 held while it said $8) made every buy and upgrade in the gap look affordable, so the
        bot spent that gap opening panels and hunting placement spots the game refused. When this look disagrees
        with the figure we were holding, a second look is taken. Two looks that agree are trusted, including a
        rise (the old figure was the misread). Two looks that disagree: keep the lower one, and skip the buy.
        """
        old = int(self.money)
        closer = getattr(getattr(self, "game", None), "ensure_closed", None)
        if closer is not None:
            closer()
        recover = getattr(getattr(self, "game", None), "recover_cash", None)
        a = self._peek_cash()
        if a is None and recover is not None:
            try:
                a = recover(required=False, recent=old)
            except Exception:
                a = None
        if a is None or not (0 <= int(a) <= 500000):
            return self.money
        a = int(a)
        if abs(a - old) <= 20:
            return self._set_bank(a)
        b = self._peek_cash()
        if b is None or not (0 <= int(b) <= 500000):
            if a < old:
                self._set_bank(a)
            return self.money
        b = int(b)
        tol = max(20, int(0.05 * max(a, b)))
        if abs(a - b) > tol:
            log.info("cash reads disagreed ($%d and $%d) - planning on $%d", a, b, min(a, b))
            return self._set_bank(min(a, b))
        agreed = min(a, b)
        # '$186' read twice as '$1867' is the banana beside the digits, not income. Confirm with a full read.
        if _banana_digit(old, agreed):
            full = None
            reader = getattr(self.game, "read_money", None)
            if reader is not None:
                try:
                    full = reader()
                except Exception:
                    full = None
            if full is not None and not _banana_digit(old, int(full)):
                log.info("cash look $%d was the counter with an extra digit - full read is $%d", agreed, int(full))
                return self._set_bank(int(full))
            log.info("cash look $%d looks like $%d with an extra digit - keeping $%d", agreed, old, old)
            return self.money
        # A misread '$' becomes a leading digit: 5133 -> 85133, or 5133 -> 8133. Two looks can agree and
        # still both be wrong. A large rise inside the round is confirmed the same way, with a new screenshot.
        if cash_jump_suspect(old, agreed):
            confirm = None
            reader = getattr(self.game, "read_cash_digits", None)
            if reader is None:
                reader = getattr(self.game, "peek_money", None)
            if reader is not None:
                try:
                    confirm = reader()
                except Exception:
                    confirm = None
            if confirm is not None and cash_reads_agree(confirm, agreed):
                log.info("cash rise $%d -> $%d confirmed by a new read", old, agreed)
                return self._set_bank(agreed)
            log.info("cash look $%d was not confirmed (read %s) - keeping $%d", agreed, confirm, old)
            return self.money
        return self._set_bank(agreed)

    def _round_can_pay(self):
        """Upper bound on cash a single round can add: end-of-round pay plus a generous pop payout."""
        rnd = int(getattr(self, "rounds_done", 0) or getattr(self, "hud_round", 0) or 0)
        return max(2500, 400 + rnd * 80 + 8000)

    def _end_round_cash_suspect(self, old, new):
        """True when an end-of-round reading jumped by more than that round can pay, or gained a trailing digit."""
        try:
            old, new = int(old), int(new)
        except (TypeError, ValueError):
            return False
        if new <= old:
            return False
        if _banana_digit(old, new) or extra_digit_cash(old, new):
            return True
        return (new - old) > self._round_can_pay()

    def _confirmed_money(self, fallback):
        """The balance the next buys are planned on. `fallback` is the end-of-round read; a fresh look drops a high misread."""
        old = int(getattr(self, "money", 0) or 0)
        try:
            got = int(fallback)
        except (TypeError, ValueError):
            got = old
        if self._end_round_cash_suspect(old, got):
            log.info("end-of-round cash $%d -> $%d is more than this round can pay - reading again", old, got)
            again = None
            try:
                again = self.game.read_money()
            except Exception:
                again = None
            if again is not None and not self._end_round_cash_suspect(old, int(again)):
                got = int(again)
            else:
                log.info("end-of-round cash $%d was not confirmed (read %s) - keeping $%d", got, again, old)
                got = old
        self.money = got
        return self.sync_bank()

    def _place(self, t, slot):
        self._maybe_hide_abilities()
        self._maybe_aim_mod_target()
        self._place_tag = "%s_slot%d" % (self.cfg["towers"][t]["name"], slot) if self.cfg["towers"][t].get("big") else None
        tcfg = self.cfg["towers"][t]
        if tcfg.get("water"):
            near = "water"
        elif tcfg.get("amphibious"):
            near = "both"
        else:
            near = "land"
        with actions.doing("place " + str(tcfg.get("name") or "tower").replace("_", " ")):
            ok, after = self._place_key(tcfg["hotkey"], slot, self.model.place_cost(t), near=near)
        self._place_tag = None
        if not ok:
            after = self._bank_after_refusal(after)
        tcfg = self.cfg["towers"][t]
        if ok and (tcfg.get("aim") or tcfg.get("target_point")):
            mortar = bool(tcfg.get("target_point"))
            if mortar:
                self._aim_mortar.add(slot)
            if not self._lock_aim(slot, mortar):
                self._aim_pending[slot] = 0          # not locked: try again before the next round
        return ok, after

    def _bank_after_refusal(self, after):
        """A placement was refused: look at the bank once more after a moment, so the next try is planned on what the counter
        shows now (a read taken in the red flash or right after another purchase can be behind). Logs when it differs."""
        try:
            self.game.sleep(0.6)
            later = self._money_after(after)
        except Exception:
            return after
        if abs(later - after) > 5:
            log.info("bank re-read after a refused placement: $%d (it read $%d a moment before)", later, after)
            return later
        return after

    def _aim_point(self, slot):
        """Where a Dartling on `slot` should be locked: the saved point on the track nearest to it. A map without one (an old
        scan, or a [0, 0] placeholder) borrows the point of the nearest slot that has one, else the middle of the screen -
        the Dartling is always locked somewhere, never left following the mouse."""
        aims = self.cfg.get("slot_aim") or []
        slots = self.model.slots
        if getattr(self, "_server_terrain", None) is not None and "dartling_spot" in self.cfg:
            spot = self.cfg.get("dartling_spot")
            # The published Dartling target is the same for every slot. Local track heat does not replace it.
            if spot and spot[0] > 0 and spot[1] > 0:
                return [int(spot[0]), int(spot[1])]
            return [0, 0]
        heat = self._heat_obj()
        if heat is not None and heat.ready():            # the bloons' own path beats the guess from the placement scan
            p = heat.aim_for(slots[slot][0], slots[slot][1], trackscan.DARTLING_REACH)
            if p:
                return p
        a = aims[slot] if slot < len(aims) else None
        if a and a[0] > 0 and a[1] > 0:
            return list(a)
        x, y = slots[slot]
        best, bd = None, 1e18
        for s, b in enumerate(aims):
            if s == slot or s >= len(slots) or not b or b[0] <= 0 or b[1] <= 0:
                continue
            d = (slots[s][0] - x) ** 2 + (slots[s][1] - y) ** 2
            if d < bd:
                best, bd = list(b), d
        if best:
            return best
        sc = self.cfg.get("screen") or {}
        return [int(sc.get("w", 1920)) // 2, int(sc.get("h", 1080)) // 2]

    def _target_point(self, slot):
        """Where a Mortar's reticle goes: the busiest bit of the learned track (it reaches anywhere), else the same point a
        Dartling would be aimed at."""
        heat = self._heat_obj()
        if heat is not None and heat.ready():
            p = heat.mortar_aim(self.model.slots[slot][0], self.model.slots[slot][1])
            if p:
                return p
        return self._aim_point(slot)

    def _lock_aim(self, slot, mortar=False):
        """A Dartling Gunner follows the mouse. Select it, point the mouse at the nearest bit of track and press Tab: that
        locks it there ('Locked' targeting), so it keeps shooting at the track after the mouse has moved away.
        A Mortar has a reticle instead ('Set Target'): select it, press Tab (that button's key), then CLICK the spot on the
        track - without it the reticle stays wherever the game put it.
        True once the keys were pressed (never pressed twice for the same tower: it may toggle)."""
        g = self.game
        x, y = self.model.slots[slot]
        aim = self._target_point(slot) if mortar else self._aim_point(slot)
        what = "Mortar" if mortar else "Dartling"
        screen = self.cfg.get("screen") or {}
        width, height = int(screen.get("w") or 0), int(screen.get("h") or 0)
        if (not aim or aim[0] <= 0 or aim[1] <= 0
                or (width > 0 and height > 0 and not (0 <= int(aim[0]) < width and 0 <= int(aim[1]) < height))):
            logging.getLogger("env").warning("refusing an unvalidated %s aim at slot %s: %s", what, slot, aim)
            return False
        try:
            g.ensure_closed()
            if not self._select_tower(slot):
                logging.getLogger("env").warning("could not select the %s at slot %s to lock its aim", what, slot)
                return False
            if mortar:
                with actions.doing("set target"):
                    g.key("tab")
                    g.sleep(0.3)
                    g.move(*aim)
                    g.sleep(0.3)
                    g.click(*aim)
                    g.sleep(0.3)
            else:
                with actions.doing("lock aim"):
                    g.move(*aim)
                    g.sleep(0.3)
                    g.key("tab")
                    g.sleep(0.3)
            if not getattr(self, "_lock_logged", False):
                self._lock_logged = True
                heat = self._heat_obj()
                logging.getLogger("env").info("%s at slot %d aimed at the track at %s (%s)", what, slot, aim,
                                              "learned from the bloons" if heat is not None and heat.ready() else "guessed")
            return True
        finally:
            g.deselect()

    def _retry_aim_locks(self):
        """Dartlings whose first lock did not go through (panel would not open ...): try again, three times at most.
        True if it had any to try."""
        did = bool(self._aim_pending)
        for slot in list(self._aim_pending):
            if slot not in self.model.taken:
                del self._aim_pending[slot]
            elif self._lock_aim(slot, slot in self._aim_mortar):
                del self._aim_pending[slot]
                logging.getLogger("env").info("tower at slot %d: aim set on the retry", slot)
            else:
                self._aim_pending[slot] += 1
                if self._aim_pending[slot] >= 3:
                    del self._aim_pending[slot]
                    logging.getLogger("env").warning("Dartling at slot %d: could not lock its aim after 3 retries", slot)
        return did

    def _place_hero(self, hero, slot):
        # the hero is never free: money that did not move means he was NOT placed (a refused click looked like a free tower
        # once - Silas "placed" at $826 when he costs $920, and the bot then played a whole game without him)
        name = str(hero.get("name") or "hero").replace("_", " ")
        with actions.doing("place " + name):
            return self._place_key(hero["hotkey"], slot, self._hero_price(hero), allow_free=False)

    # Where to click on a tower space (see campaign.SPACE_SIGNS): the nominal spot was measured off a screenshot, so a refused click
    # on a space that must be open is retried a little to each side, and the offset that worked is remembered per space.
    SPACE_RETRY_OFFSETS = ((0, 0), (0, 14), (0, -14), (16, 0), (-16, 0), (0, 28))

    def _space_retry_offsets(self):
        sx, sy = screen_scale(getattr(self, "cfg", None) or {})
        offsets = getattr(self, "SPACE_RETRY_OFFSETS", RealEnv.SPACE_RETRY_OFFSETS)
        return tuple((int(round(dx * sx)), int(round(dy * sy))) for dx, dy in offsets)
    PLACE_NEAR_TRIES = 12          # a refused placement keeps trying the nearest valid cells until this many clicks

    def _offsets_for(self, slot):
        m = self.model
        gate = m.slot_gate[slot] if slot < len(m.slot_gate) else None
        if gate is None:
            return [(0, 0)]
        saved = m.k.space_off.get(str(slot))
        offs = [tuple(saved)] if saved else []
        if m.hud_rounds_done() < gate:
            return offs or [(0, 0)]               # its tree may not have fallen yet: one try, no hunting around
        if hasattr(self, "_space_retry_offsets"):
            retry = self._space_retry_offsets()
        else:
            retry = getattr(self, "SPACE_RETRY_OFFSETS", ())
        return offs + [o for o in retry if o not in offs]

    def _may_hunt(self, slot):
        """A closed tower space is one click only. An open space, and every ordinary slot, may look nearby."""
        m = self.model
        gates = getattr(m, "slot_gate", None) or []
        gate = gates[slot] if slot < len(gates) else None
        if gate is None:
            return True
        return m.hud_rounds_done() >= gate

    def _point(self, slot):
        """Where the tower on `slot` actually stands. A placement that had to move off the spot is remembered for this game."""
        stood = getattr(self.model, "stood", None)
        if isinstance(stood, dict) and slot in stood:
            return stood[slot]
        return self.model.slots[slot]

    def _valid_points(self):
        """(land cells, water cells) from this map's last sweep, in screen pixels. Empty when there is no sweep."""
        cached = getattr(self, "_valid_pts", None)
        if cached is not None:
            return cached
        empty = ([], [])
        self._valid_pts = empty
        # Distributed play uses the server grid already transformed onto this screen.
        # A local maps/<slug>.json must not change where a refused placement may move.
        server = getattr(self, "_server_terrain", None)
        if server is not None:
            land, water, step = server
            self._valid_step = int(step or 20)
            self._valid_pts = (list(land), list(water))
            return self._valid_pts
        cfg = getattr(self, "cfg", None)
        if not cfg:
            return empty
        slug = str(cfg.get("run_name") or "").split("__", 1)[0]
        if not slug:
            return empty
        try:
            import numpy as np
            from .slotscan import load_scan, zone_arrays
            info = load_scan(slug)
            if not info:
                return empty
            sc = cfg.get("screen") or {}
            w, h = int(sc.get("w") or 0), int(sc.get("h") or 0)
            if w < 100 or h < 100:
                scr = getattr(getattr(self, "game", None), "screen", None)
                if scr is not None:
                    w, h = int(scr.w), int(scr.h)
            got = zone_arrays(info, w, h) if w > 100 and h > 100 else None
            if not got:
                return empty
            land, water, xs, ys, hud, step = got[:6]

            def cells(mask):
                out = []
                jj, ii = np.nonzero(mask)
                for j, i in zip(jj.tolist(), ii.tolist()):
                    x, y = int(xs[i]), int(ys[j])
                    if any(a <= x <= c and b <= y <= d for a, b, c, d in hud):
                        continue
                    out.append((x, y))
                return out

            self._valid_step = int(step)
            self._valid_pts = (cells(land), cells(water))
        except Exception as e:
            log.warning("could not load the map's valid spots: %s", e)
        return self._valid_pts

    def _nearby_points(self, x0, y0, near, limit, skip):
        """The closest cells the last sweep called valid, of the kind this tower needs, that are not already under a tower."""
        if limit <= 0:
            return []
        land, water = self._valid_points()
        if near == "water":
            pool = water
        elif near == "both":
            pool = list(land) + list(water)
        else:
            pool = land
        if not pool:
            return []
        blocked = []
        for s in getattr(self.model, "taken", ()) or ():
            blocked.append(tuple(self._point(s)))
        hero = getattr(self, "hero_slot", None)
        if hero is not None:
            blocked.append(tuple(self._point(hero)))
        step = int(getattr(self, "_valid_step", 60) or 60)
        # 40 px let a refused slot spend all 29 nearby tries on cells the game still refuses. Live, a Glue Gunner
        # would not stand 80 px from a Skywarden, and the free cell 100 px away was never reached once two
        # neighbours boxed the slot in. 90 px keeps the hunt on spots a tower can actually occupy.
        gap = max(90, int(step * 0.55))
        gap2 = gap * gap
        ranked = sorted(pool, key=lambda p: (p[0] - x0) ** 2 + (p[1] - y0) ** 2)
        out = []
        for x, y in ranked:
            if any(abs(x - sx) <= 12 and abs(y - sy) <= 12 for sx, sy in skip):
                continue
            if any((x - bx) ** 2 + (y - by) ** 2 < gap2 for bx, by in blocked):
                continue
            out.append((int(x), int(y)))
            if len(out) >= limit:
                break
        return out

    def _place_key(self, hotkey, slot, expect_cost, allow_free=True, near="land"):
        self.cash_short = False
        sync = getattr(self, "sync_bank", None)
        if sync is not None:
            sync()
        self.bank_before = self.money
        expect_cost = int(expect_cost or 0)
        # A short bank fails the same way on every cell. Do not hunt, and do not click at all unless this tower
        # can be free (the first Dart on some modes): one click then, to see if the game gave it away.
        short = expect_cost > 0 and self.money < max(20, int(0.5 * expect_cost))
        if short and not allow_free:
            log.info("not placing: bank is $%d, this tower costs about $%d", self.money, expect_cost)
            self.cash_short = True
            return False, self.money
        g = self.game
        g.clear_placement()
        g.ensure_closed()               # an open tower panel can cover the slot we are about to click
        x0, y0 = self.model.slots[slot]
        after = self.money
        offsets = self._offsets_for(slot)
        planned = [(x0 + dx, y0 + dy, dx, dy) for dx, dy in offsets]
        can_pay = not short
        if self._may_hunt(slot) and can_pay:
            extra = self._nearby_points(x0, y0, near, self.PLACE_NEAR_TRIES - len(planned),
                                        [(x, y) for x, y, _, _ in planned])
            planned += [(x, y, x - x0, y - y0) for x, y in extra]
        planned = planned[: self.PLACE_NEAR_TRIES]
        if short:
            planned = planned[:1]
            self.cash_short = True
        n_off = len(offsets)
        for n, (x, y, dx, dy) in enumerate(planned):
            ok, after, spent = self._place_try(hotkey, x, y, expect_cost, allow_free)
            from .dist.trace import note
            note("place_attempt", slot=int(slot), intended=[int(x0), int(y0)], actual=[int(x), int(y)],
                 ok=bool(ok), price=int(spent))
            if ok:
                if n < n_off and (dx, dy) != (0, 0):
                    self.model.k.space_off[str(slot)] = [dx, dy]
                    log.info("tower space at slot %d takes the click at offset (%+d,%+d) - remembered", slot, dx, dy)
                elif n >= n_off:
                    stood = getattr(self.model, "stood", None)
                    if isinstance(stood, dict):
                        stood[slot] = (int(x), int(y))
                    log.info("slot %d refused the click - placed %d px away at (%d,%d) on try %d",
                             slot, int(math.hypot(x - x0, y - y0)), x, y, n + 1)
                return True, after
            if spent > 5:
                break                   # money moved: not a refused click, so do not try again
            if n == 0 and len(planned) > 1:
                log.info("placement at slot %d (%d,%d) was refused - trying %d nearby valid spots",
                         slot, x0, y0, len(planned) - 1)
            g.clear_placement()
        return False, after

    def _place_try(self, hotkey, x, y, expect_cost, allow_free):
        g = self.game
        before = self.money
        try:
            g.key(hotkey)
            g.sleep(self.tm["after_hotkey"])
            g.move(x, y)
            g.sleep(self.tm["after_move"])
            g.click()
            g.sleep(self.tm["after_click"])
            self._expect_spend = expect_cost or None
            after = self._money_after(before)
        except AutomationHeld:
            g.cancel_placement()
            raise
        except GameStateError:
            g.cancel_placement()   # don't leave a tower glued to the cursor
            raise
        spent = before - after
        ok = spent >= max(20, 0.5 * expect_cost)
        if getattr(self, "money_estimated", False):
            # The counter could not be read, so 'spent' is only the price we expected. Believe it only if the screen agrees: the
            # ghost is off the cursor (the red cancel-X is gone) and the new tower's own panel is open. Otherwise it was refused.
            self.money_estimated = False
            ok = bool(ok and g.placing_calibrated() and g.placing_visible() is False and g.wait_panel(0.8) is not None)
            if ok:
                log.info("placement confirmed from the screen (tower panel open, nothing on the cursor); bank estimated at $%d", after)
            else:
                after, spent = before, 0
                log.warning("could not confirm the placement from the screen - counted as not placed")
        if not ok and allow_free and spent <= 5 and g.placing_calibrated():
            # Some towers can be free (e.g. the first Dart Monkey): money didn't move, but if the red
            # cancel-X is gone the placement went through.
            g.sleep(0.15)
            # ... but only if the new tower really exists: a freshly placed tower is auto-selected, so its info
            # panel must show. (A lost hotkey leaves nothing on the cursor either - seen as a phantom 'ok'.)
            ok = g.placing_visible() is False and g.wait_panel(0.8) is not None
            if not ok and g.placing_visible() is False:
                # The ghost is gone (a refused click leaves it on the cursor) but the panel did not show in time. Seen on One Two
                # Tree: the free first Glue Gunner went onto a tower space, was logged as a failed buy and never recorded, and the
                # bot then tried to buy onto the occupied space. Click the tower itself: a panel that opens means it is there.
                sy = screen_scale(getattr(self, "cfg", None) or {})[1]
                for dy in (int(round(-42 * sy)), int(round(-22 * sy)), 0):
                    g.click(x, y + dy)
                    if g.wait_panel(0.8) is not None:
                        ok = True
                        break
        if ok:
            g.deselect()
        else:
            self._save_place_fail()
            g.cancel_placement()
        return ok, after, spent

    def _save_place_fail(self):
        """A big tower (Heli, Ace, Super, Farm) that would not place: keep what the screen looked like with its ghost still on
        the cursor (red outline or not), so the reason can be seen. Three pictures per tower and slot at most."""
        tag = getattr(self, "_place_tag", None)
        self._place_tag = None
        if not tag:
            return
        try:
            import os
            import cv2
            seen = self.__dict__.setdefault("_place_fail_pics", {})
            if seen.get(tag, 0) >= 1 or len(seen) >= 2:
                return
            seen[tag] = seen.get(tag, 0) + 1
            save_debug_image("place_fail_%s_%d.png" % (tag, seen[tag]), self.game.frame(), keep_prefix="place_fail_", keep=2)
        except Exception:
            pass          # a picture must never cost a placement

    def _upgrade(self, tw, path):
        self._maybe_hide_abilities()
        self._maybe_aim_mod_target()
        g = self.game
        self.cash_short = False
        self.blameless_fail = False
        self.select_failed = False
        self.wrong_panel = False
        self.last_upgrade_price = None         # the price printed on the button, when it could be read (see below)
        self.panel_tiers = None                # owned levels re-read off the panel after this attempt
        sync = getattr(self, "sync_bank", None)
        if sync is not None:
            sync()
        before = self.money
        self.bank_before = before
        key = self.model.ukey(tw.t, path, tw.tiers[path] + 1)
        known = self.k.upg_cost.get(key)
        tier = tw.tiers[path] + 1
        if known is not None and int(known) > before:
            # The price is already known and the bank is short. Opening the panel and pressing the key only
            # burns the gap between rounds (the game flashes the counter and refuses).
            log.info("upgrade %s@slot %s path %d costs $%d, bank is $%d - not opened", self.model.name(tw.t),
                     tw.slot, path + 1, int(known), before)
            self.cash_short = True
            return False, before
        if (known is None and tier >= 2 and self.model.table_knows(tw.t)
                and before < self.model.place_cost(tw.t)):
            log.info("upgrade %s@slot %s path %d tier %d has no listed price and the bank is $%d "
                     "(below the tower's $%d) - not opened", self.model.name(tw.t), tw.slot, path + 1, tier,
                     before, self.model.place_cost(tw.t))
            self.cash_short = True
            return False, before
        seen_price = None
        bought_by_button = None
        g.clear_placement()
        try:
            g.ensure_closed()                  # a panel left open could be sitting on top of this tower
            selected = self._select_tower(tw.slot)     # its info panel opens only if the click really hit the tower
            if not selected:
                self.select_failed = True
                # Click missed (or something covers the tower). Do NOT press the hotkey blind, and don't blame the
                # upgrade itself - the knowledge base must not learn 'this upgrade can't be bought' from a misclick.
                log.warning("clicking slot %s did not select a tower - skipping this upgrade", tw.slot)
                self.blameless_fail = True
                return False, before
            g.sleep(0.15)
            seen_price = self._learn_prices(tw, path)
            self.last_upgrade_price = seen_price
            if self._wrong_panel(path):
                # The panel that opened is another tower's (seen live: a click on a Tack Shooter's slot opened the Sniper's panel
                # and the upgrade key bought the SNIPER's $1,405 upgrade). Do not press anything.
                log.warning("slot %s (%s): the panel that opened is not this tower's (its buttons read %s, no price of this "
                            "tower) - not pressing, leaving this slot alone for a few rounds", tw.slot, self.model.name(tw.t),
                            {q: int(v) for q, v in self._ignored_reads.items()})
                self.stats["wrong_panel"] = self.stats.get("wrong_panel", 0) + 1
                self.blameless_fail = True
                self.wrong_panel = True
                self.last_upgrade_price = None
                self.panel_tiers = None
                return False, before
            known = self.k.upg_cost.get(key)
            if seen_price is not None and seen_price > before:
                # The button says what it costs and the bank is short: do not press it (the game would refuse, and the old
                # code learnt the price by being refused over and over). The price is now remembered, so the mask holds
                # this upgrade back until the money is there. Not the agent's fault: no penalty, no 'can't buy' lesson.
                log.info("upgrade %s@slot %s path %d costs $%d, bank is $%d - not pressed", self.model.name(tw.t), tw.slot,
                         path + 1, seen_price, before)
                self.stats["price_skip"] = self.stats.get("price_skip", 0) + 1
                self.blameless_fail = True
                self.panel_tiers = self._read_panel_tiers()
                return False, before
            # The three path hotkeys (comma, period, slash by default). The tower is already selected;
            # the upgrade button itself is not clicked.
            with actions.doing("upgrade path %d" % (path + 1)):
                g.key(self.cfg["keys"]["upgrade"][path])
            g.sleep(self.tm["after_click"])
            if seen_price is not None:
                # The money counter can not tell a purchase from a refusal while a round runs (pops pay in at the same moment: a
                # $160 upgrade with $200 coming in reads as the bank going UP). The button can: its price moves on to the next tier.
                bought_by_button = self._button_moved(path, seen_price, tw.tiers[path] + 1)
            self.panel_tiers = self._read_panel_tiers()
        finally:
            g.deselect()      # click off and verify the panel closed (it covers other slots and the pop digits)
        if self.panel_tiers is not None:
            owned = int(self.panel_tiers[path])
            was = int(tw.tiers[path])
            if owned != was:
                log.info("panel levels for %s@slot %s: %s (path %d was tier %d, now %d)",
                         self.model.name(tw.t), tw.slot, self.panel_tiers, path + 1, was, owned)
            # The pips are the tower's real levels. A purchase is whatever raised this path.
            if owned > was:
                return True, self._money_after(before)
            self._reread_cash_after_failed_upgrade(before, seen_price or known)
            return False, self.money
        # What the button said beats a remembered price that income may have skewed: a stale $500 in memory for a $205 upgrade
        # made a real $205 drop look too small to be a purchase (seen live: the record of the tower fell a tier behind).
        ref = seen_price if seen_price else known
        after = self._money_after(before)
        ok = (before - after) >= max(20, 0.5 * ref if ref else 0)
        if not ok and bought_by_button:
            log.info("upgrade %s@slot %s path %d: the bank did not drop ($%d -> $%d, income lands during a round) but the price on "
                     "the button moved on from $%d - the purchase went through", self.model.name(tw.t), tw.slot, path + 1,
                     before, after, seen_price)
            self.stats["upg_rescued"] = self.stats.get("upg_rescued", 0) + 1
            return True, after
        if not ok and getattr(self, "income_jump", False):
            # Income landed during the click, so the balance says nothing about whether the purchase went through:
            # don't let the knowledge base learn 'can't buy this' from it.
            self.blameless_fail = True
        if ok:
            # Looks like a purchase. A refused upgrade makes the counter flash red and the OCR has misread that
            # as a small number (e.g. '20'), which looked like a huge purchase. Look again once the flash is over.
            g.sleep(1.0)
            after2 = self._money_after(before)
            if abs(after2 - after) > 5:
                log.info("money read %s then %s - using the settled value", after, after2)
                after = after2
                ok = (before - after) >= max(20, 0.5 * ref if ref else 0)
        if not ok:
            self._reread_cash_after_failed_upgrade(before, ref)
            after = int(self.money)
        return ok, after

    def _reread_cash_after_failed_upgrade(self, before, price):
        """A refused upgrade that the bank seemed to cover is often a high cash misread."""
        try:
            before = int(before)
        except (TypeError, ValueError):
            return
        try:
            price = int(price) if price is not None else 0
        except (TypeError, ValueError):
            price = 0
        if price > 0 and before < price:
            return
        recover = getattr(getattr(self, "game", None), "recover_cash", None)
        got = None
        if recover is not None:
            try:
                got = recover(required=False, recent=None)
            except Exception:
                got = None
        if got is None:
            peek = getattr(self, "sync_bank", None)
            if peek is not None:
                try:
                    peek()
                except Exception:
                    pass
            return
        got = int(got)
        if got != int(self.money):
            log.info("upgrade failed while the bank looked like $%d - cash reread is $%d", before, got)
        self._set_bank(got)

    def _read_panel_tiers(self):
        """Owned levels from the open tower panel. None when the pips cannot be read."""
        reader = getattr(self.game, "read_upgrade_tiers", None)
        if reader is None:
            return None
        try:
            got = reader()
        except Exception as exc:
            log.warning("could not read the owned upgrade levels: %s", exc)
            return None
        if not got or len(got) != 3:
            return None
        try:
            tiers = [int(v) for v in got]
        except (TypeError, ValueError):
            return None
        if any(v < 0 or v > 5 for v in tiers):
            return None
        return tiers

    def _wrong_panel(self, path):
        """True when the last panel read (see _learn_prices) holds a price that fits no tier of this tower - and a second look at
        the panel says the same number (one OCR misread would not repeat). A Monkey Village's discount is not 'wrong'."""
        bad = getattr(self, "_ignored_reads", None)
        if not bad:
            return False
        try:
            again = self.game.read_upgrade_prices(want={path}, tries=2)
        except Exception:
            return False
        return any(q in again and abs(again[q] - v) <= max(2, 0.02 * v) for q, v in bad.items())

    def _button_moved(self, path, price_before, new_tier):
        """Right after an upgrade key press, with the tower's panel still open: True = the price on that button moved (or the
        button is gone because the path is maxed out) so the upgrade was bought, False = it still shows the same price,
        None = nothing readable to go by (never guess). Only ever used to rescue a purchase the money counter missed."""
        try:
            later = self.game.read_upgrade_prices(want={path}, tries=2)
        except Exception:
            return None
        if not later:
            return None
        p = later.get(path)
        if p is None:
            return True if new_tier >= 5 else None
        return abs(p - price_before) > max(2, 0.02 * price_before)

    def _learn_prices(self, tw, path):
        """With the tower's panel open, read the prices printed on its three upgrade buttons and remember every price the
        knowledge base does not have yet (key = tower|path|next tier). Returns the price of `path`'s button or None (not
        readable: locked, closed, maxed, or the reader is switched off) - the caller then falls back to learning by buying."""
        self._ignored_reads = {}                     # q -> price: reads that fit no tier of this tower (see _check_against_table)
        if not (self.cfg.get("upgrade_prices") or {}).get("enabled", True):
            return None
        try:
            prices = self.game.read_upgrade_prices(want={path})
        except Exception as e:                       # a reading problem must never cost an upgrade
            log.warning("could not read the upgrade prices: %s", e)
            return None
        n_seen = getattr(self, "_price_seen_log", 0)
        if n_seen < 60:                              # the first reads of a run: shows that the reader works on live frames
            self._price_seen_log = n_seen + 1
            log.info("panel prices for %s@slot %s (wanted path %d): %s", tw.t, tw.slot, path,
                     {q: int(p) for q, p in prices.items()} or "nothing readable")
        for q, price in prices.items():
            if tw.tiers[q] >= 5:
                continue
            k = self.model.ukey(tw.t, q, tw.tiers[q] + 1)
            if self.model.table_knows(tw.t) and self._check_against_table(tw, q, k, price):
                continue
            old = self.k.upg_cost.get(k)
            if old is None:
                if not self._learned_price_ok(tw, q, price):
                    log.warning("price read off the panel: %s = $%d is below the previous tier or the tier-5 floor - not saved",
                                k, price)
                    continue
                self.k.upg_cost[k] = int(price)
                self.stats["price_read"] = self.stats.get("price_read", 0) + 1
                log.info("price read off the panel: %s = $%d", k, price)
            elif abs(old - price) > max(2, 0.02 * old):
                pend = self.__dict__.setdefault("_price_pending", {})
                if pend.get(k) == int(price):
                    # the button said the same different price on two separate looks: the remembered one (measured from
                    # a money change, which income or a lagging counter can skew) is the wrong one
                    if not self._learned_price_ok(tw, q, price):
                        log.warning("price corrected: %s = $%d is below the previous tier or the tier-5 floor - not saved",
                                    k, price)
                        continue
                    self.k.upg_cost[k] = int(price)
                    pend.pop(k, None)
                    self.stats["price_fixed"] = self.stats.get("price_fixed", 0) + 1
                    log.info("price corrected: %s was $%d, the panel says $%d", k, old, price)
                else:
                    pend[k] = int(price)
                    n = getattr(self, "_price_mismatch", 0)
                    self._price_mismatch = n + 1
                    if n < 20:
                        log.warning("price check: %s reads $%d on the panel but $%d is remembered", k, price, old)
            else:
                self.__dict__.setdefault("_price_pending", {}).pop(k, None)
        if path in self._ignored_reads:              # the panel was another tower's: its number says nothing about this purchase
            return None
        return prices.get(path)

    def _check_against_table(self, tw, q, key, price):
        """With the wiki's price table on: judge one price read off the panel against it. True = dealt with here (the caller must
        not learn it the old way); False = the table has nothing for this tower/path (learn it as before).
          * it is the price of the tier the bot expects -> keep the exact number the game shows (rounding can differ by $5)
          * it is another tier's price of this path -> the bot's tier record is out of step with the tower (a purchase the
            money counter misjudged): after two identical looks the record is corrected
          * it is nothing like any tier -> the panel belongs to another tower (a slot click can select a neighbour) or was
            misread: ignored, never stored or 'corrected' into the knowledge base"""
        name = self.model.name(tw.t)
        mult = self.model.cost_mult
        exp = tw.tiers[q] + 1
        if price_table.upgrade_price(name, q, exp, mult) is None:
            return False                             # the table has a gap at this tier: nothing to judge by, learn it as before
        near = price_table.tiers_matching(name, q, price, mult)
        if exp in near:
            self.k.upg_cost[key] = int(price)
            self.__dict__.setdefault("_lag_pending", {}).pop((id(tw), q), None)
            return True
        if not near:
            if price_table.plausible_tiers(name, q, price, mult):
                return True                          # a price cut (Monkey Village in range): this tower's panel; keep the table price
            self._ignored_reads[q] = price
            n = getattr(self, "_price_odd", 0)
            self._price_odd = n + 1
            if n < 40:
                log.warning("price check: %s reads $%d on the panel, which is no price of this tower - another tower's "
                            "panel or a misread", key, price)
            return True
        if len(near) == 1 and near[0] > exp:
            # the panel is ahead of the record: purchases the bot thought had failed went through. (A panel BEHIND the record
            # is left alone - it is as likely a neighbouring tower of the same kind as a wrong record.)
            pend = self.__dict__.setdefault("_lag_pending", {})
            true_next = near[0]
            if pend.get((id(tw), q)) == true_next:
                was = tw.tiers[q]
                tw.tiers[q] = true_next - 1
                pend.pop((id(tw), q), None)
                self.stats["tier_healed"] = self.stats.get("tier_healed", 0) + 1
                log.warning("tier record corrected: %s@slot %s path %d was tier %d, but the panel's $%d is the price of tier %d "
                            "- now tier %d", name, tw.slot, q + 1, was, price, true_next, true_next - 1)
            else:
                pend[(id(tw), q)] = true_next
        return True

    def _merge(self, donor, recipient, path):
        """Select the donor Beast Handler, press its purple Merge button, then click the handler to merge into.
        The game shows the same red X as for a tower on the cursor while it waits for that click, so the X going away
        again means the merge went through."""
        g = self.game
        self._maybe_aim_mod_target()
        g.clear_placement()
        x, y = self._point(donor.slot)
        rx, ry = self._point(recipient.slot)
        try:
            g.ensure_closed()
            side = None
            for _ in range(2):
                with actions.doing("merge"):
                    g.click(x, y)
                side = g.wait_panel(1.0)
                if side:
                    break
            if not side:
                log.warning("merge: clicking slot %s did not select the donor", donor.slot)
                return False
            g.sleep(0.3)
            btn = g.find_merge_button(g.frame(), side)
            if btn is None:
                log.warning("merge: no Merge button next to the panel of slot %s (the game sees no handler to merge into)",
                            donor.slot)
                return False
            with actions.doing("merge"):
                g.click(*btn)
            g.sleep(0.6)
            if g.placing_visible() is False:
                log.warning("merge: the Merge button did not start merge mode")
                return False
            with actions.doing("merge"):
                g.click(rx, ry)
            g.sleep(1.0)
            if g.placing_visible() is True:            # still waiting for a target: that click was not on the handler
                log.warning("merge: the click on slot %s did not complete the merge", recipient.slot)
                g.cancel_placement()
                return False
            return True
        finally:
            g.clear_placement()
            g.deselect()

    # ---- one round -----------------------------------------------------------------------
    def _hover_farms(self):
        """Bananas from a Banana Farm are only collected while the mouse is over them: park the cursor on the farm(s) while
        a round runs (see BuildModel.hover_point)."""
        try:
            self._hover_i = getattr(self, "_hover_i", -1) + 1
            pt = self.model.hover_point(self._hover_i)
            if pt is not None:
                with actions.doing("collect bananas"):
                    self.game.move(*pt)
        except Exception as e:                          # a stray mouse move must never cost a round
            logging.getLogger("env").warning("could not move the mouse onto the farm: %s", e)

    def _maybe_hide_abilities(self):
        """Click the blue down-arrow once, then leave the ability bar hidden for the rest of the game.

        The arrow only appears after an ability is ready, so a miss at the start of the game is normal.
        Off-menu clicks were landing on those ability buttons.
        """
        if getattr(self, "_abilities_hidden", False):
            return
        g = getattr(self, "game", None)
        finder = getattr(g, "ability_hide_button", None)
        if finder is None:
            return
        try:
            pt = finder()
        except Exception:
            return
        if not pt:
            return
        try:
            with actions.doing("hide abilities"):
                g.click(int(pt[0]), int(pt[1]))
            g.sleep(0.2)
        except Exception as exc:
            log.warning("could not hide the ability bar (%s)", exc)
            return
        self._abilities_hidden = True
        log.info("hid the ability bar at (%s, %s)", pt[0], pt[1])

    def _fire_abilities(self, ab):
        """Press the ability hotkeys (1..0). Abilities that are cooling down, or don't exist, ignore the key.
        AutoAbilityMod already clicks those buttons, so this only finishes a target the mod left waiting."""
        g = self.game
        if self._auto_ability_mod_on():
            if not getattr(self, "_ab_logged", False):
                self._ab_logged = True
                logging.getLogger("env").info("abilities: AutoAbilityMod is on, number keys stay unused")
            if g.placing_visible() is True:
                self._aim_ability()
            return
        if not getattr(self, "_ab_logged", False):
            self._ab_logged = True
            logging.getLogger("env").info("abilities: pressing %s every %.0fs while a round runs",
                                          "/".join(ab["keys"]), ab.get("interval", 4.0))
        for k in ab["keys"]:
            with actions.doing("ability"):
                g.key(k)
            g.sleep(ab.get("gap", 0.12))
            if g.placing_visible() is True:
                self._aim_ability()

    def _aim_ability(self):
        """Some abilities ask for a target (Desperado's Take Aim: 'select any tower'). The game then waits for a click,
        which looks just like a tower stuck to the cursor. Click the tower that has popped the most (not one still
        under the buff from an earlier press); with no candidate, cancel so the ability stays ready."""
        g = self.game
        now = time.time()
        aimed = self.__dict__.setdefault("_aimed", {})
        cands = [tw for tw in self.model.towers if now - aimed.get(tw.slot, -1e9) > TAKE_AIM_SECS + 1.0]
        if not cands:
            g.cancel_placement()
            return
        tw = max(cands, key=lambda t: (t.pops or 0, sum(t.tiers)))
        x, y = self._point(tw.slot)
        with actions.doing("ability target"):
            g.click(x, y)
        g.sleep(0.25)
        if g.placing_visible() is True:        # still waiting for a target: that click did not land on a tower
            g.cancel_placement()
            return
        aimed[tw.slot] = now
        g.ensure_closed()                      # the target click may have opened that tower's panel
        if not getattr(self, "_aim_logged", False):
            self._aim_logged = True
            logging.getLogger("env").info("ability asked for a target (Take Aim): buffing %s at slot %d",
                                          self.model.name(tw.t), tw.slot)

    def _press_play(self):
        """Press the start key until the Play button is gone (the round runs). Raises if it never does."""
        from btd6ai import winutil
        g = self.game
        tm = self.tm
        presses, waits = 0, 0
        while presses < 3:
            g.press_start()
            presses += 1
            t0 = time.time()
            while time.time() - t0 < tm["start_confirm_timeout"]:
                g.sleep(0.25)
                if g.state() != "idle":
                    return
            if winutil.foreground_state() is False and waits < 3:
                # Another window (a dialog, Spotify, ...) is in front, so the key went there and the game is fine. Seen live: a
                # pop-up at round 13 made the bot "lose track" and restart its best game. Wait for BTD6 to be in front again
                # (the focus guard tries too) and press again; this does not count as a failed press.
                waits += 1
                presses -= 1
                log.warning("the start key went to another window (%s) - waiting for BTD6 to come back to the front",
                            winutil.foreground_name() or "?")
                t_wait = time.time()
                while winutil.foreground_state() is False and time.time() - t_wait < 150:
                    g.focus()
                    g.sleep(3.0)
        raise GameStateError("pressed the start key but the round never started (game not focused? "
                             "start key wrong? Play button anchor wrong?)")

    def _play_continuous(self):
        """Apopalypse: rounds start by themselves and never wait for the player, so there is no idle Play button to wait
        for. Play is pressed once per game; after that a 'round' here is: let the game run until the HUD round counter
        moves on (the bot buys and upgrades in real time between these calls), or until the game is won or lost."""
        g = self.game
        tm = self.tm
        gc = self.cfg["game"]
        self._maybe_aim_mod_target()
        g.clear_placement()
        self._retry_aim_locks()
        if not self._cont_started:
            self._press_play()
            self._cont_started = True
            if gc.get("continuous_ff") and not self._ff:
                g.press_start()          # Space toggles fast-forward; off by default: every purchase takes real time here
                g.sleep(0.4)
                self._ff = True
        first = int(gc.get("first_round", 1))
        last = int(gc.get("last_round", first + gc["max_round"] - 1))
        ab = self.cfg.get("abilities") or {}
        ab_on = ((self._auto_ability_mod_on() or (bool(ab.get("enabled")) and bool(ab.get("keys"))))
                 and self.rounds_done + 1 >= ab.get("from_round", 1))
        ab_last = last_read = hover_last = 0.0
        t0 = time.time()
        idle_hits = 0
        last_hud = 0.0
        while True:
            g.sleep(tm["poll"])
            st = self._poll_state()
            if time.time() - last_hud >= 1.0:
                last_hud = time.time()
                self._publish_hud()
                self._maybe_hide_abilities()
            if st == "defeat":
                self._publish_hud(force=True)
                first = int(gc.get("first_round", 1))
                hud_r = getattr(self, "hud_round", None)
                jumped = 0 if hud_r is None else max(0, int(hud_r) - first - self.rounds_done)
                if jumped > 40:
                    jumped = 0
                return {"status": "defeat", "money": int(getattr(self, "hud_money", 0) or 0),
                        "lives": 0, "rounds": jumped}
            if st == "victory":
                return {"status": "victory", "money": self.money, "lives": self.lives}
            if st == "reward":
                g.dismiss_reward()
                idle_hits = 0
                continue
            idle_hits = idle_hits + 1 if st == "idle" else 0
            if idle_hits >= max(3, tm["idle_confirm"]):
                # a Play button that stays: the game is waiting for us (a popup closed it, or round 1 was not started)
                log.info("Apopalypse: the Play button is showing again - pressing it")
                g.press_start()
                idle_hits = 0
            if st != "idle" and self._auto_ability_mod_on():
                if g.placing_visible() is True:
                    self._aim_ability()
            elif ab_on and st != "idle" and time.time() - ab_last >= ab.get("interval", 4.0):
                self._fire_abilities(ab)
                ab_last = time.time()
            if st != "idle" and time.time() - hover_last >= 0.5:
                self._hover_farms()
                hover_last = time.time()
            if time.time() - last_read >= gc.get("hud_poll", 1.0):
                try:
                    r = g.read_round(tries=2)
                except GameStateError:
                    r = None
                last_read = time.time()
                # a plausible forward step only: OCR junk (a lone digit, a far jump) is ignored
                if r is not None and self._cont_hud < r <= min(last, self._cont_hud + 6):
                    n = r - self._cont_hud
                    self._cont_hud = r
                    money = self._confirmed_money(self._read_money_or_carry_on())
                    raw_lives = g.read_lives(default=self.lives)
                    lives = min(raw_lives, self.lives)
                    return {"status": "ok", "money": money, "lives": lives, "lives_seen": int(raw_lives), "rounds": n}
            if time.time() - t0 > tm["round_timeout"]:
                if self._cont_hud >= last and "victory" not in g.anchors:
                    return {"status": "victory", "money": self.money, "lives": self.lives}
                raise GameStateError(f"Apopalypse: the round counter did not move for {tm['round_timeout']:.0f}s "
                                     f"(stuck at round {self._cont_hud} of {last}; first={first})")

    BLIND_ROUNDS_MAX = 3

    def _read_money_or_carry_on(self):
        """The balance at the end of a round. Some amounts will not OCR: two thin 1s ('$11') fuse into a blob that reads as '30'
        or '33', and nothing changes between retries, so 'lost track of the game' six times ended the stage at round 12 of
        One Two Tree. Carry on with the last balance instead - the bot then buys nothing it cannot afford and starts the next
        round - and read the counter again when the round is over. Only a counter that stays unreadable for a few rounds in a
        row is a real problem."""
        try:
            closer = getattr(self.game, "ensure_closed", None)
            if closer is not None:
                closer()
            val = self.game.read_money()
            self._blind_rounds = 0
            note = getattr(self, "_note_cash_state", None)
            if note is not None:
                note()
            return val
        except GameStateError:
            note = getattr(self, "_note_cash_state", None)
            if note is not None:
                note()
            self._blind_rounds = getattr(self, "_blind_rounds", 0) + 1
            if self._blind_rounds > self.BLIND_ROUNDS_MAX:
                raise
            log.warning("money counter unreadable at the end of the round (%d/%d in a row) - carrying on with the last balance, $%s",
                        self._blind_rounds, self.BLIND_ROUNDS_MAX, self.money)
            return self.money

    def _heat_obj(self):
        """The learned track of this map (maps/<slug>_track.json), or None for a run without one (not a campaign stage)."""
        if self._heat is None:
            path = self.cfg.get("track_file")
            if not path:
                return None
            self._heat = trackscan.TrackHeat(path)
            log.info("track map: %d bloon sightings so far%s", int(self._heat.total()),
                     " - ready" if self._heat.ready() else "")
        return self._heat

    def _watch_track(self):
        """While a round runs: compare this frame with the last one and count where coloured things moved (= the bloons'
        path). Never allowed to disturb the game: any error switches the watching off for this run."""
        if self._heat_err:
            return
        try:
            heat = self._heat_obj()
            if heat is None or heat.done():
                return
            now = time.time()
            cur = self.game.frame()
            prev = self._heat_prev
            self._heat_prev = (cur, now)
            if prev is not None and now - prev[1] <= trackscan.MAX_GAP:
                towers = [self._point(tw.slot) for tw in self.model.towers]
                was_ready = heat.ready()
                heat.add_points(trackscan.moving_points(prev[0], cur, towers))
                if not was_ready and heat.ready():
                    log.info("track map ready: %d sightings on %d cells", int(heat.total()), len(heat.cells()))
            if now - self._heat_saved > 30.0:
                heat.save()
                self._heat_saved = now
        except Exception as e:                      # (a picture problem must never stop a game)
            self._heat_err = True
            log.warning("track watching switched off: %s", e)

    def _heat_flush(self):
        heat = self._heat
        if heat is not None:
            heat.save()
            self._heat_saved = time.time()
        self._heat_prev = None

    def _play_round(self):
        g = self.game
        tm = self.tm
        if self.cfg["game"].get("continuous"):
            return self._play_continuous()
        self._maybe_aim_mod_target()
        g.clear_placement()
        if self._retry_aim_locks():
            g.clear_placement()
        self._press_play()
        if not self._ff:
            # Space toggles fast-forward and the speed sticks for the rest of the game, so press it once per game.
            g.press_start()
            g.sleep(0.4)
            self._ff = True

        last_round = (self.rounds_done + 1) >= self.cfg["game"]["max_round"]
        ab = self.cfg.get("abilities") or {}
        ab_on = ((self._auto_ability_mod_on() or (bool(ab.get("enabled")) and bool(ab.get("keys"))))
                 and (self.rounds_done + 1) >= ab.get("from_round", 1))
        ab_last = hover_last = 0.0
        t0 = time.time()
        idle_hits = 0
        last_hud = 0.0
        while True:
            g.sleep(tm["poll"])
            st = self._poll_state()
            if time.time() - last_hud >= 1.0:
                last_hud = time.time()
                self._publish_hud()
                self._maybe_hide_abilities()
            if st == "defeat":
                self._heat_flush()
                self._publish_hud(force=True)
                first = int(self.cfg["game"].get("first_round", 1))
                hud_r = getattr(self, "hud_round", None)
                jumped = 0 if hud_r is None else max(0, int(hud_r) - first - self.rounds_done)
                if jumped > 40:
                    jumped = 0
                return {"status": "defeat", "money": int(getattr(self, "hud_money", self.money) or 0),
                        "lives": 0, "rounds": jumped}
            if st == "victory":
                self._heat_flush()
                return {"status": "victory", "money": self.money, "lives": self.lives}
            if st == "reward":                  # level-up / Insta Monkey splash: click through, the Victory card follows
                g.dismiss_reward()
                idle_hits = 0
                continue
            if st != "idle":
                self._watch_track()
            idle_hits = idle_hits + 1 if st == "idle" else 0
            # The last round never ends in an idle Play button - it ends in the Victory card, which can lag a few
            # seconds behind the splash. So on the last round an 'idle' look must persist much longer to count.
            if idle_hits >= tm["idle_confirm"] * (15 if last_round else 1):
                break
            if st != "idle" and self._auto_ability_mod_on():
                if g.placing_visible() is True:
                    self._aim_ability()
            elif ab_on and st != "idle" and time.time() - ab_last >= ab.get("interval", 4.0):
                self._fire_abilities(ab)
                ab_last = time.time()
            if st != "idle" and time.time() - hover_last >= 0.5:
                self._hover_farms()
                hover_last = time.time()
            if time.time() - t0 > tm["round_timeout"]:
                if last_round and "victory" not in g.anchors:
                    return {"status": "victory", "money": self.money, "lives": self.lives}
                raise GameStateError(f"round took longer than {tm['round_timeout']:.0f}s - game stuck or on an unknown screen")
        self._heat_flush()
        g.sleep(0.3)
        money = self._confirmed_money(self._read_money_or_carry_on())
        raw_lives = g.read_lives(default=self.lives)
        # Gameplay keeps the lower figure so one high misread does not look like a pile of lives.
        # lives_seen is the number on the counter, so a real gain still scores.
        lives = min(raw_lives, self.lives)
        return {"status": "ok", "money": money, "lives": lives, "lives_seen": int(raw_lives)}
