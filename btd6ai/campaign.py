"""The medal campaign: every Beginner map x every mode (14 medals per map), run without a human.

What lives here:
  * the data: the 26 Beginner maps (where their card sits in the map list), the 14 modes (where their node sits on the
    Easy / Medium / Hard screens, what must be won first, which towers are allowed, the price multiplier);
  * the eyes: from a screenshot of a mode screen, tell for every mode whether it is LOCKED (padlock), DONE (medal badge) or
    OPEN (neither) - so medals the account already holds are skipped and the unlock order is followed automatically.
    A CHIMPS medal won with 'Retry Last Round' is not black: it shows as REDO and the mode is played again;
  * the hands: Navigator = main menu -> Play -> map -> difficulty -> mode -> a fresh game on screen, and the way back home;
  * the memory: campaign.json (what the bot has won / given up on), and the planner that picks the next (map, mode).

All menu coordinates are written in the 1456x819 reference frame the screens were measured in and converted to the real
screen size, so they hold at 1920x1080 and (scaled) at other resolutions.
"""
import json
import logging
import os
import re
import time

import cv2
import numpy as np

log = logging.getLogger("campaign")

REF_W, REF_H = 1456, 819
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def px(x, y, w=1920, h=1080):
    """Reference-frame point -> real screen pixel."""
    return int(round(x * w / REF_W)), int(round(y * h / REF_H))


# ------------------------------------------------------------------------------------------------- the towers
# One fixed list for every mode (the network's size depends on it): the first ten are in the order the old brains were
# trained with, so they still load. Modes that restrict towers just mask the others. Water towers need water slots.
TOWER_LIST = [
    {"name": "dart_monkey", "hotkey": "q", "base_cost": 200},
    {"name": "boomerang", "hotkey": "w", "base_cost": 315},
    {"name": "bomb_shooter", "hotkey": "e", "base_cost": 525},
    {"name": "tack_shooter", "hotkey": "r", "base_cost": 280},
    {"name": "ice_monkey", "hotkey": "t", "base_cost": 500, "amphibious": True},      # land or water
    {"name": "sniper_monkey", "hotkey": "z", "base_cost": 350},
    {"name": "wizard_monkey", "hotkey": "a", "base_cost": 400},
    {"name": "banana_farm", "hotkey": "h", "base_cost": 1250, "no_pops": True, "income": True, "big": True, "min_room": 4, "hover": True, "no_target": True},
    {"name": "glue_gunner", "hotkey": "y", "base_cost": 225, "no_pops": True},      # slows, doesn't pop: exempt from the 0-pop punishment
    {"name": "desperado", "hotkey": "o", "base_cost": 300},
    {"name": "monkey_sub", "hotkey": "x", "base_cost": 325, "water": True},
    {"name": "monkey_buccaneer", "hotkey": "c", "base_cost": 500, "water": True},
    {"name": "monkey_ace", "hotkey": "v", "base_cost": 800, "big": True},
    # buy_with: do not offer the Heli until the bank covers the place plus Quad Darts and Pursuit (Hard: 1620+865+540 = 3025).
    # Those two are bought in the same action as the placement. Buying Pursuit already selects Pursuit, so targeting is left alone.
    # must_have is the fallback if one of those buys does not go through.
    {"name": "heli_pilot", "hotkey": "b", "base_cost": 1600, "big": True, "must_have": [[0, 2]],
     "buy_with": [[0, 2]], "pursuit_tabs": 0, "no_target": True},
    {"name": "super_monkey", "hotkey": "s", "base_cost": 2500, "big": True},
    {"name": "ninja_monkey", "hotkey": "d", "base_cost": 500},
    {"name": "alchemist", "hotkey": "f", "base_cost": 550},
    {"name": "druid", "hotkey": "g", "base_cost": 400},
    # Added in updates 44 and 56. Neither has a default hotkey: they were bound in Settings > Hotkeys on this PC
    # (Mermonkey = ;  Sky Warden = P; both read back after leaving the menu). A tower with "hotkey": None is skipped by
    # the bot. (An old guess of "i" for the Mermonkey opened the Beast Handler.) Both are Magic towers. The Mermonkey
    # goes on land OR water (best in water: x1.35 range).
    {"name": "mermonkey", "hotkey": ";", "base_cost": 300, "amphibious": True},
    {"name": "skywarden", "hotkey": "p", "base_cost": 205},
    # The last seven, handed out one per black border (EXTRA_LADDER); their hotkeys are set in the game's Hotkeys menu
    # (Beast Handler = I is the game's own key; Bloonscrapper = ' was bound by hand, see above). Dartling Gunner (hotkey M) follows the
    # mouse, so after placing it the bot aims it at the track and presses Tab to lock it there ("aim"). The Mortar's
    # reticle starts at the beginning of the track by itself and the bot leaves it there (a "target_point" flag would make the
    # bot set it with Tab and a click on the busiest bit of track; it is not set - the Mortar's own targeting stays).
    {"name": "spike_factory", "hotkey": "j", "base_cost": 750},
    {"name": "monkey_village", "hotkey": "k", "base_cost": 1200, "no_pops": True, "no_target": True, "big": True},
    {"name": "engineer", "hotkey": "l", "base_cost": 350},
    {"name": "bloonscrapper", "hotkey": "'", "base_cost": 850, "pop_dx": 60},
    {"name": "beast_handler", "hotkey": "i", "base_cost": 250, "no_target": True, "tier5_others": 3,
     "water_path": 0},      # its top path (Piranha ... Megalodon) handles aquatic beasts: the game refuses it unless water is in range
    {"name": "mortar", "hotkey": "n", "base_cost": 750, "no_target": True, "big": True},     # (its own targeting is left alone)
    {"name": "dartling", "hotkey": "m", "base_cost": 800, "aim": True, "no_target": True},
]
TOWER_BY_NAME = {t["name"]: t for t in TOWER_LIST}

PRIMARY = ["dart_monkey", "boomerang", "bomb_shooter", "tack_shooter", "ice_monkey", "glue_gunner", "desperado"]
# Mortar and Dartling are in the list but locked behind the black-border ladder below.
MILITARY = ["sniper_monkey", "monkey_sub", "monkey_buccaneer", "monkey_ace", "heli_pilot", "mortar", "dartling"]
MAGIC = ["wizard_monkey", "super_monkey", "ninja_monkey", "alchemist", "druid", "mermonkey", "skywarden"]
EVERYTHING = [t["name"] for t in TOWER_LIST]
# Deflation (nothing earns money) and CHIMPS (Banana Farms are disabled: the shop does not even offer them) have no farm
NO_INCOME = [n for n in EVERYTHING if n != "banana_farm"]

# Which tower class each tower belongs to. One Two Tree's tower spaces only take towers of the class on their sign.
# (The Bloonscrapper's class is not known here: it is left out, and a tower without a class is tried on any space.)
SUPPORT = ["banana_farm", "spike_factory", "monkey_village", "engineer", "beast_handler"]
CATEGORY = {n: c for c, names in (("primary", PRIMARY), ("military", MILITARY), ("magic", MAGIC), ("support", SUPPORT))
            for n in names}
for _t in TOWER_LIST:
    if _t["name"] in CATEGORY:
        _t["category"] = CATEGORY[_t["name"]]

ROSTERS = {"all": EVERYTHING, "primary": PRIMARY, "military": MILITARY, "magic": MAGIC, "no_income": NO_INCOME}

# Towers the bot is not allowed to use yet. Every NEW black border (a map with all 14 medals, black CHIMPS included) hands
# it the next one. Three Mines 'Round was the first black border and does not count.
EXTRA_LADDER = ["spike_factory", "monkey_village", "engineer", "bloonscrapper", "beast_handler", "mortar", "dartling"]
BASELINE_BLACK = ("three_mines_round",)
# Evan (2026-12-08): "add in the rest of the missing towers" - every ladder tower is open from the start (so they can all be
# the new-type trial tower). Set False to hand them out one per new black border again.
EXTRAS_ALL_UNLOCKED = True


def extras_count(n_gained):
    """How many ladder towers are open: all of them, or one per new black border."""
    return len(EXTRA_LADDER) if EXTRAS_ALL_UNLOCKED else max(0, n_gained)


def extras_unlocked(n_gained):
    return EXTRA_LADDER[:max(0, n_gained)]


def roster_for(mode, n_gained=0):
    """The towers the bot may use in `mode` after n_gained new black borders."""
    locked = set(EXTRA_LADDER[max(0, n_gained):])
    return [n for n in ROSTERS[mode["roster"]] if n not in locked]

HERO_BASE_COST = 850        # Silas: $920 on CHIMPS / Hard (x1.08) - read off the shop card; the bot also learns the real price


# ------------------------------------------------------------------------------------------------- the maps
_PAGES = [
    ["Monkey Meadow", "In The Loop", "Skull Tweak", "Three Mines 'Round", "Spa Pits", "Tinkerton"],
    ["Tree Stump", "Town Center", "Middle Of The Road", "One Two Tree", "Scrapyard", "The Cabin"],
    ["Resort", "Skates", "Lotus Island", "Candy Falls", "Winter Park", "Carved"],
    ["Park Path", "Alpine Run", "Frozen Over", "Cubism", "Four Circles", "Hedge"],
    ["Logs", "End Of The Road"],
]
CARD_X = (406, 726, 1048)       # reference-frame centres of the three card columns
CARD_Y = (190, 430)             # ... and the two rows
DOT0_X, DOT_DX, DOT_Y = 504, 28, 565    # page dots under the cards


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


MAPS = []
for _p, _names in enumerate(_PAGES):
    for _i, _n in enumerate(_names):
        MAPS.append({"slug": slugify(_n), "name": _n, "page": _p, "row": _i // 3, "col": _i % 3})
MAP_BY_SLUG = {m["slug"]: m for m in MAPS}


# ------------------------------------------------------------------------------------------------- the modes
DIFF_BTN = {"easy": (475, 300), "medium": (728, 300), "hard": (980, 300)}
BACK_BTN = (58, 42)
PLAY_BTN = (728, 716)
OK_BTN = (860, 550)             # 'Overwrite Save?' -> OK (appears when the map has a saved game)
SANDBOX_NODE = (237, 334)        # the Sandbox node: first of the top row on every difficulty's mode screen (measured on Hard)
INFO_PLAY_BTN = (727, 572)       # the green Play button on a mode's info sign (Apopalypse shows one: 'saved games will start as soon as you select Play')
PAUSE_HOME = (642, 628)         # Home button of the pause menu
COG_BTN = (1211, 29)            # the blue settings cog of the in-game HUD: it opens the pause menu (the bot never presses Esc)
COG_ALT = (912, 28)             # where the cog slides to while a tower's upgrade panel is open

# cost_mult: Easy 0.85 / Medium 1.0 / Hard 1.08 / Impoppable 1.2 (CHIMPS has no Monkey Knowledge: 1.08)
# budget: no longer used (the bot stays on a stage until it wins; parking stages stopped it from learning)
MODES = [
    {"id": "easy_standard", "diff": "easy", "name": "Standard", "node": (483, 437), "needs": None,
     "roster": "all", "cost_mult": 0.85, "budget": 25},
    {"id": "easy_primary", "diff": "easy", "name": "Primary Only", "node": (728, 333), "needs": "easy_standard",
     "roster": "primary", "cost_mult": 0.85, "budget": 30},
    {"id": "easy_deflation", "diff": "easy", "name": "Deflation", "node": (972, 333), "needs": "easy_primary",
     "roster": "no_income", "cost_mult": 0.85, "budget": 40},
    {"id": "medium_standard", "diff": "medium", "name": "Standard", "node": (483, 437), "needs": "easy_standard",
     "roster": "all", "cost_mult": 1.0, "budget": 30},
    {"id": "medium_military", "diff": "medium", "name": "Military Only", "node": (728, 333),
     "needs": "medium_standard", "roster": "military", "cost_mult": 1.0, "budget": 50},
    {"id": "medium_apopalypse", "diff": "medium", "name": "Apopalypse", "node": (972, 333),
     "needs": "medium_military", "roster": "all", "cost_mult": 1.0, "budget": 60, "continuous": True,
     "info_sign": True,
     # Parked until it is tried by hand: seen live (Scrapyard) - after the info sign's Play the game starts its rounds by
     # itself, so there is never an idle Play button for launch() to wait for, and the bot was still waiting at round 4
     # with 25 of 150 lives left and nothing placed. The launch/place flow for it has to be rebuilt around that.
     "supported": False},
    {"id": "medium_reverse", "diff": "medium", "name": "Reverse", "node": (728, 550), "needs": "medium_standard",
     "roster": "all", "cost_mult": 1.0, "budget": 40},
    {"id": "hard_standard", "diff": "hard", "name": "Standard", "node": (483, 437), "needs": "medium_standard",
     "roster": "all", "cost_mult": 1.08, "budget": 50},
    {"id": "hard_magic", "diff": "hard", "name": "Magic Monkeys Only", "node": (727, 333), "needs": "hard_standard",
     "roster": "magic", "cost_mult": 1.08, "budget": 70},
    {"id": "hard_doublehp", "diff": "hard", "name": "Double HP MOABs", "node": (980, 333), "needs": "hard_magic",
     "roster": "all", "cost_mult": 1.08, "budget": 60},
    {"id": "hard_halfcash", "diff": "hard", "name": "Half Cash", "node": (1218, 333), "needs": "hard_doublehp",
     "roster": "all", "cost_mult": 1.08, "budget": 70},
    {"id": "hard_alt", "diff": "hard", "name": "Alternate Bloons Rounds", "node": (728, 550),
     "needs": "hard_standard", "roster": "all", "cost_mult": 1.08, "budget": 60},
    {"id": "hard_impoppable", "diff": "hard", "name": "Impoppable", "node": (980, 550), "needs": "hard_alt",
     "roster": "all", "cost_mult": 1.2, "budget": 100, "one_life": True},
    {"id": "hard_chimps", "diff": "hard", "name": "CHIMPS", "node": (1218, 550), "needs": "hard_impoppable",
     "roster": "no_income", "cost_mult": 1.08, "budget": 150, "one_life": True},
]
# Not a medal. Plays whatever game is already on screen (a CHIMPS game with 200 lives included) and does not
# check that the lives, cash or round match a real mode. With nothing on screen it opens Hard Standard.
TEST_MODE = {"id": "test", "diff": "hard", "name": "Test", "node": (483, 437), "needs": None,
             "roster": "no_income", "cost_mult": 1.08, "budget": 150, "test": True}
MODE_BY_ID = {m["id"]: m for m in MODES}
MODE_BY_ID[TEST_MODE["id"]] = TEST_MODE
MODES_OF = {d: [m for m in MODES if m["diff"] == d] for d in ("easy", "medium", "hard")}


def stage_id(map_slug, mode_id):
    return "%s:%s" % (map_slug, mode_id)


def run_name(map_slug, mode_id):
    return "%s__%s" % (map_slug, mode_id)


# ------------------------------------------------------------------------------------------------- the eyes
def to_ref(frame):
    return cv2.resize(frame, (REF_W, REF_H), interpolation=cv2.INTER_AREA)


_tmpl_cache = {}


def _tmpl(name):
    if name not in _tmpl_cache:
        img = cv2.imread(os.path.join(ASSETS, name))
        if img is None:
            raise RuntimeError("missing campaign asset %s" % name)
        _tmpl_cache[name] = img
    return _tmpl_cache[name]


def _match(ref, name, cx, cy, half):
    t = _tmpl(name)
    th, tw = t.shape[:2]
    y0, y1 = max(0, cy - half), min(ref.shape[0], cy + half)
    x0, x1 = max(0, cx - half), min(ref.shape[1], cx + half)
    reg = ref[y0:y1, x0:x1]
    if reg.shape[0] < th or reg.shape[1] < tw:
        return 0.0
    return float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max())


def is_main_menu(frame):
    """The big green Play button of the main menu (it is on no other screen)."""
    return _match(to_ref(frame), "menu_play.png", 728, 716, 70) >= 0.5


def cog_position(frame):
    """Where the blue settings cog of the in-game HUD is, or None. It sits at the top right, but slides left to
    COG_ALT while a tower's upgrade panel is open, and it is hidden while a tower is glued to the cursor. It is on no
    menu screen, and the pause menu dims it.

    The click itself is converted from this reference point to the live screen size."""
    ref = to_ref(frame)
    for pos in (COG_BTN, COG_ALT):
        if _match(ref, "cog.png", pos[0], pos[1], 40) >= 0.7:
            return pos
    return None


def is_in_game(frame):
    return cog_position(frame) is not None


def is_mode_screen(frame):
    """Easy / Medium / Hard mode screen: the cyan 'Standard' play circle."""
    return _match(to_ref(frame), "mode_std.png", 483, 437, 70) >= 0.55


def is_mode_info_dialog(frame):
    """The info sign a mode shows before it starts (Apopalypse): dark chain-link background, a pale grey sign and one big
    green Play button in the middle. The map itself (green grass included) never has all three."""
    ref = to_ref(frame)
    if float(ref[0:60, 0:60].mean()) > 80 or float(ref[759:819, 0:60].mean()) > 110:
        return False                                        # the corners of the sign screen are dark
    sign = ref[290:320, 430:520].astype(int)
    if not (sign.mean() > 185 and (sign.max(axis=2) - sign.min(axis=2)).mean() < 25):
        return False                                        # the pale grey sign
    hsv = cv2.cvtColor(ref[524:620, 680:776], cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] >= 40) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 120)
    return float(green.mean()) >= 0.5


REVIEW_BACK_REF = (1340, 745)      # the 'Continue' button of the Review Map view (reference frame): back to the Defeat screen
_REVIEW_TPL = {}


def is_review_view(frame):
    """The Review Map view (towers shown again after a defeat): a big blue 'Continue' button with a magnifier in the bottom-right
    corner. Seen live: the bot was stopped while on it, and the next start could not find its way home - the view has a settings
    cog but no pause-menu Home. Template of that button, cut from a real frame; other screens score below 0.15, it scores 0.9+."""
    tpl = _REVIEW_TPL.get("t")
    if tpl is None:
        tpl = cv2.imread(os.path.join(ASSETS, "review_continue.png"))
        _REVIEW_TPL["t"] = tpl if tpl is not None else False
    if tpl is False or tpl is None:
        return False
    h, w = frame.shape[:2]
    if (w, h) != (1920, 1080):
        frame = cv2.resize(frame, (1920, 1080))
    crop = frame[880:1080, 1650:1920]
    if crop.shape[:2] != tpl.shape[:2]:
        return False
    return float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)[0, 0]) >= 0.6


LOCK_T = 0.65        # padlock template score
EDGE_T = 0.14        # edge density in the badge corner: a medal is a sharp, outlined picture, the blurred village is not


RED_FRAC_T = 0.012   # CHIMPS badge: share of strict-red pixels. Black medal ~0.003, the retried (non-black) one ~0.039


def chimps_is_black(ref, node):
    """The CHIMPS node shows a skull medal either way. The BLACK medal (no 'Retry Last Round' used) is a dark skull; the
    ordinary one that a retry leaves behind has red eyes and a red star. Only the black one counts for the black border."""
    cx, cy = node
    bx, by = cx - 52, cy - 44
    w = ref[by - 35: by + 35, bx - 35: bx + 35].astype(int)
    red = (w[..., 2] >= 170) & (w[..., 1] <= 100) & (w[..., 0] <= 100)
    return float(red.mean()) < RED_FRAC_T


def node_state(ref, node, mode_id=None):
    """'locked' / 'done' / 'open' / 'redo' for the mode node centred at `node` (reference frame).
    'redo' = CHIMPS medal present but not the black one: the map's border stays gold until it is won again."""
    cx, cy = node
    bx, by = cx - 52, cy - 42                       # where the badge or the padlock sits relative to the node centre
    lock = _tmpl("lock.png")
    r = 44
    reg = ref[by - r: by + r, bx - r: bx + r]
    if reg.shape[0] >= lock.shape[0] and reg.shape[1] >= lock.shape[1]:
        if float(cv2.matchTemplate(reg, lock, cv2.TM_CCOEFF_NORMED).max()) >= LOCK_T:
            return "locked"
    w = ref[by - 22: by + 22, bx - 22: bx + 22]
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
    edges = float((cv2.Canny(g, 60, 140) > 0).mean())
    if edges < EDGE_T:
        return "open"
    if mode_id == "hard_chimps" and not chimps_is_black(ref, node):
        return "redo"
    return "done"


def reconcile_states(states, log_=None):
    """A mode can only be locked while the mode it needs is still unfinished. When a mode reads LOCKED but its prerequisite
    reads DONE, the 'done' read is the wrong one (a busy map background gives the badge corner enough edges to pass for a
    medal; seen live: One Two Tree Primary Only read as done while Deflation, which it unlocks, was locked) - treat the
    prerequisite as open. Returns the corrected dict (same dict, edited)."""
    for md in MODES:
        need = md.get("needs")
        if need and states.get(md["id"]) == "locked" and states.get(need) == "done":
            states[need] = "open"
            if log_ is not None:
                log_.warning("%s reads locked but %s read as done - that medal is not really there, taking it as open",
                             md["name"], MODE_BY_ID[need]["name"])
    return states


def mode_states(frame, diff):
    """{mode_id: 'locked'|'done'|'open'} for the modes of this difficulty, from a screenshot of its mode screen."""
    ref = to_ref(frame)
    return {m["id"]: node_state(ref, m["node"], m["id"]) for m in MODES_OF[diff]}


# ------------------------------------------------------------------------------------------------- the hands
class CampaignError(RuntimeError):
    pass


class Navigator:
    """Menu navigation on top of a Game (screen + mouse + state detection)."""

    def __init__(self, game, log_=None):
        self.g = game
        self.log = log_ or log

    # -- helpers
    def _click_ref(self, pt, wait, what="menu"):
        x, y = px(*pt, w=self.g.screen.w, h=self.g.screen.h)
        from . import actions
        with actions.doing(what):
            self.g.click(x, y)
        self.g.sleep(wait)

    def _frame(self):
        return self.g.frame()

    def _black(self, frame):
        return float(frame.mean()) < 12.0

    def _snap_frame(self, tag, frame):
        if frame is None:
            return
        try:
            d = os.path.join("runs", "_campaign", "debug")
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, tag + ".png"), frame)
        except Exception:
            pass

    def _snap(self, tag):
        """Save the screen to runs/_campaign/debug/launch_<tag>.png (overwritten each launch) so a wrong launch can be seen
        afterwards without anyone watching. Diagnostics never break navigation."""
        try:
            d = os.path.join("runs", "_campaign", "debug")
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, "launch_%s.png" % tag), self._frame())
        except Exception:
            pass

    # -- going home
    def _front(self):
        getattr(self.g, "bring_to_front", lambda: None)()

    def _probe(self, step, f, st):
        """What go_home sees on its first steps - written to the log (and the frame to runs/_campaign/debug) so a failed
        way home can be diagnosed from the files."""
        a = (getattr(self.g, "anchors", None) or {}).get("placing")
        try:
            score = round(a.score(f), 3) if a is not None else None
        except Exception as e:          # diagnostics must never break navigation
            score = "err %s" % e
        self.log.info("home step %d: state=%s cog=%s placing_score=%s frame=%s mean=%.0f",
                      step, st, cog_position(f), score, getattr(f, "shape", None), float(f.mean()))
        if step == 0:
            try:
                import cv2
                d = os.path.join("runs", "_campaign", "debug")
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, "home_step0.png"), f)
            except Exception:
                pass

    def go_home(self, max_steps=16):
        g = self.g
        for step in range(max_steps):
            if step % 4 == 0:
                self._front()           # the game may sit behind a console / Explorer window: keys would go there
            g.sleep(0.5)
            f = self._frame()
            if is_mode_info_dialog(f):          # left over from an aborted launch: no way back from it but Play. (Checked
                #                                 first: its big green Play button reads as the main menu's.)
                self.log.info("home: a mode's info sign is up -> pressing its Play button, then leaving the game")
                self._click_ref(INFO_PLAY_BTN, 3.0, "play")
                continue
            if is_main_menu(f):
                return True
            if self._black(f):                  # loading screen
                g.sleep(2.0)
                continue
            st = g.state(f)
            if step < 3:
                self._probe(step, f, st)
            if st == "reward":
                g.dismiss_reward()
                continue
            if st == "victory":
                self.log.info("home: victory card -> Next, Home")
                seq = (g.cfg.get("reset") or {}).get("victory_home") or [
                    {"type": "click", "x": 957, "y": 899, "wait": 3.5, "what": "next"},
                    {"type": "click", "x": 717, "y": 844, "wait": 6.0, "what": "home"}]
                from . import actions
                with actions.doing("victory"):
                    g.run_sequence(seq)
                continue
            if st == "defeat":
                self.log.info("home: defeat screen -> restart, then pause menu -> Home")
                g.end_screen_reset("defeat")
                continue
            if is_review_view(f):
                self.log.info("home: the Review Map view is up -> its Continue button (back to the Defeat screen)")
                self._click_ref(REVIEW_BACK_REF, 2.5, "continue")
                continue
            # A tower glued to the cursor (picked from the shop, not placed yet): the settings cog is hidden and the rest
            # of the HUD ignores clicks until it is dropped. Seen live on the first restart of the no-Escape build, where
            # sixteen cog / Home clicks did nothing. The red cancel-X above the shop drops it.
            if g.placing_visible(f) is True:
                self.log.info("home: a tower is stuck to the cursor -> clicking the red cancel-X")
                g.cancel_placement()
                continue
            # In a game, on the pause menu, or on a menu screen. The bot never presses Escape - the Claude app on this PC
            # reads that key as 'the user wants to stop' and kills its own screen control - so: in a game click the settings
            # cog (pause menu), then the pause menu's Home button; on a menu screen the back arrow below does the work.
            # (If the cog is not recognised, try it blind on every other step after the first few.)
            cog = cog_position(f)
            if cog is not None or (step >= 4 and step % 2 == 1):
                self._click_ref(cog or COG_BTN, 1.2, "settings")
            self._click_ref(PAUSE_HOME, 4.0, "home")
            f = self._frame()
            if not is_main_menu(f) and not self._black(f):
                self._click_ref(BACK_BTN, 1.2, "back")      # a menu screen: the back arrow
        raise CampaignError("could not get back to the main menu")

    # -- map list
    def open_map(self, m):
        """main menu -> Play -> map list -> the map's difficulty screen."""
        self._click_ref(PLAY_BTN, 2.8, "play")
        if m["page"] > 0:
            self._click_ref((DOT0_X + DOT_DX * m["page"], DOT_Y), 1.6, "map page")
        self._click_ref((CARD_X[m["col"]], CARD_Y[m["row"]]), 2.2, "map")

    def open_difficulty(self, diff):
        """difficulty screen -> that difficulty's mode screen. False if it did not open (locked)."""
        self._click_ref(DIFF_BTN[diff], 2.2, "difficulty")
        return is_mode_screen(self._frame())

    # -- reading a map
    def _read_states(self, diff):
        """mode_states of the mode screen on show, read twice a moment apart: a screen that was still settling once made a
        black CHIMPS medal read as the retried one (Skull Tweak), which sent the bot into a map that was already done. A node
        the two reads disagree on gets a third look and the majority wins (a tie goes to the latest read)."""
        fa = self._frame()
        a = mode_states(fa, diff)
        self.g.sleep(0.7)
        fb = self._frame()
        b = mode_states(fb, diff)
        self._last_read_frame = fb
        if a == b:
            return a
        self.g.sleep(0.7)
        fc = self._frame()
        c = mode_states(fc, diff)
        self._last_read_frame = fc
        out = {}
        for k in a:
            vals = [a[k], b[k], c[k]]
            out[k] = max(set(vals), key=lambda v: (vals.count(v), v == c[k]))
        return out

    def scan_map(self, m):
        """Open the map and read the state of all 14 modes. Returns {mode_id: 'locked'|'done'|'open'}; a difficulty
        that will not open counts as all-locked."""
        for attempt in range(2):
            self.go_home()
            self.open_map(m)
            states = {}
            shots = [("0_map", self._frame())]
            for diff in ("easy", "medium", "hard"):
                opened = self.open_difficulty(diff)
                if not opened:
                    shots.append((diff + "_not_opened", self._frame()))
                if opened:
                    read = self._read_states(diff)
                    states.update(read)
                    if "redo" in read.values():          # keep the screen a 'retried CHIMPS medal' was read from
                        self._snap_frame("scan_%s_redo" % m["slug"], getattr(self, "_last_read_frame", None))
                    self._click_ref(BACK_BTN, 1.8, "back")                 # back to the difficulty screen
                else:
                    for md in MODES_OF[diff]:
                        states[md["id"]] = "locked"
            if states.get("easy_standard") != "locked":
                return reconcile_states(states, self.log)
            # A suspicious read: keep what the screens showed (runs/_campaign/debug/scan_<map>_<attempt>_<step>.png)
            for tag, fr in shots:
                self._snap_frame("scan_%s_%d_%s" % (m["slug"], attempt, tag), fr)
            # Easy Standard is never locked on a map the account can open. Seen live: a whole map read as 14 padlocks
            # right after a map that really was complete - the screens had not opened, so read it again.
            log.warning("%s: every mode read as locked - the map screens probably did not open%s", m["name"],
                        "; trying once more" if attempt == 0 else "")
        raise CampaignError("%s: the map's mode screens would not open (every mode read as locked)" % m["name"])

    # -- starting a game
    def launch(self, m, mode, idle_timeout=150):
        """From anywhere: end up on round 1 of `mode` on map `m` with the Play button showing."""
        g = self.g
        self.go_home()
        self.open_map(m)
        if not self.open_difficulty(mode["diff"]):
            raise CampaignError("%s: the %s screen did not open" % (m["name"], mode["diff"]))
        shown = self._frame()
        self._snap_frame("launch_%s_%s_1_modes" % (m["slug"], mode["id"]), shown)
        self._click_ref(mode["node"], 1.4, "mode")
        self._snap("%s_%s_2_clicked" % (m["slug"], mode["id"]))
        self._click_ref(OK_BTN, 1.0, "confirm")        # 'Overwrite Save?' (harmless if the dialog is not there)
        self._snap("%s_%s_3_after_ok" % (m["slug"], mode["id"]))
        # A mode with an info sign (Apopalypse): the sign slides in a few seconds after the click, so look for it for a
        # while, then press its green Play button. (Seen live: a single look right after the click missed it and the bot
        # waited 150 s for a Play button that only comes after the sign.)
        t_end = time.time() + (14.0 if mode.get("info_sign") else 0.0)
        while True:
            if is_mode_info_dialog(self._frame()):
                self.log.info("%s / %s: the mode's info sign is up - pressing its Play button", m["name"], mode["name"])
                self._click_ref(INFO_PLAY_BTN, 2.5, "play")
                break
            if time.time() >= t_end:
                break
            g.sleep(0.7)
        st = g.wait_state(("idle",), idle_timeout)
        if st != "idle":
            raise CampaignError("%s / %s: the game never reached its Play button (screen state %r)"
                                % (m["name"], mode["name"], st))
        g.sleep(1.0)
        g.dismiss_popup()
        g.focus()
        return True

    def launch_sandbox(self, m, diff, idle_timeout=90):
        """From anywhere: a Sandbox game of map `m` (every tower unlocked, unlimited money) on screen at round 1. Sandbox is the
        first node on every difficulty screen. Only the big-tower scan plays there: nothing is bought, nothing is trained."""
        g = self.g
        self.go_home()
        self.open_map(m)
        if not self.open_difficulty(diff):
            raise CampaignError("%s: the %s screen did not open (sandbox)" % (m["name"], diff))
        self._snap_frame("sandbox_%s_1_modes" % m["slug"], self._frame())
        self._click_ref(SANDBOX_NODE, 1.6, "sandbox")
        self._snap("sandbox_%s_2_clicked" % m["slug"])
        self._click_ref(OK_BTN, 1.0, "confirm")        # 'Overwrite Save?' (harmless if the dialog is not there)
        end = time.time() + idle_timeout
        while True:
            f = self._frame()
            if is_mode_info_dialog(f):
                self._click_ref(INFO_PLAY_BTN, 2.5, "play")
                continue
            st = g.state(f)
            if st == "reward":
                g.dismiss_reward()
                continue
            if st == "idle" or (is_in_game(f) and not self._black(f)):
                break
            if time.time() > end:
                self._snap_frame("sandbox_%s_3_never_started" % m["slug"], f)
                raise CampaignError("%s: the sandbox game never started (screen state %r)" % (m["name"], st))
            g.sleep(0.7)
        g.sleep(2.0)
        g.dismiss_popup()
        g.focus()
        self._snap_frame("sandbox_%s_3_in_game" % m["slug"], self._frame())
        return True

    REAL_FIRST_ROUNDS = (1, 3, 6, 31)

    def read_hud(self):
        """(money, lives, first_round, last_round) of the game on screen at round 1."""
        g = self.g
        rr = g.read_round_range()
        if not rr:
            raise CampaignError("could not read the round counter (a/b) at the start of the game")
        money = g.read_money()
        lives = g.read_lives(default=None)
        if lives is None:
            raise CampaignError("could not read the lives counter")
        first, last = rr
        if first not in self.REAL_FIRST_ROUNDS:
            # The real starts: Easy/Medium Standard 1 or 3, Hard 3, Impoppable/CHIMPS 6, and Easy Deflation 31 (rounds 31-60). Seen
            # live on One Two Tree: '1/40' read as '11/40' (the round counter box is widened to the left for '6/100'), which made the
            # game 30 rounds long. Anything else is a fused digit: keep its last digit.
            fixed = first % 10 or 1
            log.warning("round counter read %d/%d: no mode starts there - taking %d/%d", first, last, fixed, last)
            first = fixed
        return money, lives, first, last

    def read_playing_hud(self):
        """The counters as they are now. A game that is not at its first round, or that does not have the mode's usual
        lives, is left as it reads. Test mode uses this so a 200-life game is played instead of rejected."""
        g = self.g
        rr = g.read_round_range()
        if not rr:
            raise CampaignError("could not read the round counter")
        money = g.read_money()
        lives = g.read_lives(default=None)
        if money is None or lives is None:
            raise CampaignError("could not read the money or the lives")
        first, last = int(rr[0]), int(rr[1])
        if last < first:
            raise CampaignError("the round counter reads %d/%d" % (first, last))
        return int(money), int(lives), first, last


# ------------------------------------------------------------------------------------------------- the memory
class CampaignState:
    """campaign.json: {"won": {stage_id: time}, "gave_up": {stage_id: n}, "pass": n}. The game's own medal badges are the
    source of truth for what is done; this file only covers what the badges can't (wins not yet visible, give-ups)."""

    def __init__(self, path):
        self.path = path
        self.won, self.gave_up, self.pass_no = {}, {}, 1
        self.black, self.census, self.owned = {}, {}, {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                self.won = dict(d.get("won", {}))
                self.gave_up = dict(d.get("gave_up", {}))
                self.pass_no = int(d.get("pass", 1))
                self.black = dict(d.get("black", {}))
                self.owned = dict(d.get("owned_black", {}))
                self.census = {slug: reconcile_states(dict(st)) for slug, st in dict(d.get("census", {})).items()}
                if d.get("ladder_v", 1) < 2 and self.black:
                    # v1 credited black borders that were already on the account when the census first read them. This
                    # campaign had played nothing by then, so every entry written by v1 was a pre-existing border.
                    self.owned.update(self.black)
                    self.black = {}
            except (OSError, ValueError):
                pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"won": self.won, "gave_up": self.gave_up, "pass": self.pass_no, "black": self.black,
                       "owned_black": self.owned, "ladder_v": 2, "census": self.census, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        os.replace(tmp, self.path)

    def mark_won(self, sid):
        self.won[sid] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()

    def black_gained(self):
        """New black borders earned (Three Mines, the first one, is not counted): each one unlocks a tower."""
        return len([s for s in self.black if s not in BASELINE_BLACK])

    def mark_black(self, slug):
        """Record a black border. True if it is a new one."""
        if slug in self.black or slug in self.owned:
            return False
        self.black[slug] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()
        return slug not in BASELINE_BLACK

    def observe_map(self, slug, states):
        """Store a map's medal states and decide what a black border on it means. Returns 'earned' for a border this bot
        just finished (it had open medals when first read) - the only kind that unlocks a tower - 'owned' for one that was
        already complete the first time the map was read (the player's own, or Three Mines), else None."""
        first = slug not in self.census
        self.census[slug] = states
        self.save()
        if not is_black_border(slug, states, self) or slug in self.black or slug in self.owned:
            return None
        if first or slug in BASELINE_BLACK:
            self.owned[slug] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save()
            return "owned"
        return "earned" if self.mark_black(slug) else None


def is_black_border(map_slug, states, state):
    """Every one of the 14 modes held (the CHIMPS medal must be the black one: 'redo' does not count). A win made by this
    campaign counts even before the game's badge shows it; the bot never presses Retry Last Round."""
    return all(states.get(mo["id"]) == "done" or stage_id(map_slug, mo["id"]) in state.won for mo in MODES)


def map_priority(slug, states, state, page_index):
    """Maps closest to a black border first; maps with a mode the bot cannot play yet go last."""
    open_ok = open_unsupported = 0
    for mo in MODES:
        if states.get(mo["id"]) == "done" or stage_id(slug, mo["id"]) in state.won:
            continue
        if mo.get("supported") is False:
            open_unsupported += 1
        else:
            open_ok += 1
    return (open_unsupported > 0, open_ok, page_index)


def episodes_in_run(runs_dir, name):
    p = os.path.join(runs_dir, name, "episodes.csv")
    if not os.path.exists(p):
        return 0
    try:
        with open(p, encoding="utf-8") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def budget_for(mode, pass_no):
    return int(mode["budget"] * pass_no)


def pick_next_mode(map_slug, states, state, runs_dir, pass_no, unsupported_logged=None, skip=()):
    """The next mode to work on for this map, or None. `states` comes from scan_map. Order = unlock order; modes the
    game shows as DONE (or this campaign has won) are skipped. Nothing else parks a mode: the bot keeps at it until the
    medal is won (budgets only used to move it on, which stopped it from learning)."""
    for mode in MODES:
        sid = stage_id(map_slug, mode["id"])
        st = states.get(mode["id"], "locked")
        if st not in ("open", "redo") or sid in state.won or sid in skip:
            continue                    # (skip: stages that failed to run twice this session - parked until the next restart)
        if mode.get("supported") is False:
            if unsupported_logged is not None and sid not in unsupported_logged:
                unsupported_logged.add(sid)
                log.info("%s: %s is not supported by the bot yet - skipping it", map_slug, mode["name"])
            continue
        # No parking: a stage stays the next one until its medal is won - no episode budget, no skipping after errors
        # (a stage that lost track of the game is simply started again).
        return mode
    return None


def visit_plan(map_slug, cached, state, runs_dir, pass_no, trust_cache=True, force_scan=False, unsupported_logged=None):
    """What to do on a map visit: 'scan' (read the 14 medal badges off the game's screens), 'skip' (nothing playable there
    according to the saved read) or 'cached' (play the next mode straight from the saved read, no re-scan). The saved read
    (campaign.json 'census') is updated after every scan and after every win, so it only goes stale when the player changes
    medals by hand; a whole pass that played nothing forces one fresh read of every map."""
    if force_scan or not trust_cache or not cached:
        return "scan"
    if cached.get("easy_standard", "locked") == "locked":
        return "scan"          # Easy Standard is never locked on a map the account can open: that read was a bad one
    if pick_next_mode(map_slug, cached, state, runs_dir, pass_no, unsupported_logged) is None:
        return "skip"
    return "cached"


def remaining_medals(all_states, state):
    """How many (map, mode) pairs are neither DONE in the game nor won here. all_states: {map_slug: {mode_id: st}}"""
    n = 0
    for slug, states in all_states.items():
        for mode in MODES:
            if states.get(mode["id"]) != "done" and stage_id(slug, mode["id"]) not in state.won:
                n += 1
    return n


# ------------------------------------------------------------------------------------------ tower spaces (One Two Tree)
# One Two Tree is a "spaces" map: the green islands between the lanes hold 24 numbered spaces, each under a tree (or a snowman,
# for the two water spaces). Space 1 is open from the start; the trees fall one at a time, and space N opens once round N has
# been played (bloonswiki One_Two_Tree; seen live: space 4 open after round 4). Each space takes towers of ONE class only,
# shown by the ornaments on its tree (blue = Primary, purple = Magic, green = Military, orange = Support; a snowman = water
# towers only); the four undecorated pairs of trees (6, 11, 16, 20) take small-footprint towers only and are left out here.
# Positions: the number sign sits at the lower left of its space (reference 1920x1080 frame, read off a round-1 screenshot).
SPACE_SIGNS = {
    "one_two_tree": {
        1: ((188, 860), None), 2: ((425, 468), "primary"), 3: ((665, 867), "water"), 4: ((898, 457), "magic"),
        5: ((1143, 853), "support"), 7: ((188, 405), "primary"), 8: ((428, 922), "military"), 9: ((665, 393), "magic"),
        10: ((902, 922), "support"), 12: ((1380, 898), "primary"), 13: ((188, 555), "water"), 14: ((425, 775), "magic"),
        15: ((665, 555), "support"), 17: ((1150, 545), "primary"), 18: ((1380, 740), "military"),
        19: ((188, 707), "magic"), 21: ((665, 718), "primary"), 22: ((898, 622), "military"),
        23: ((1145, 695), "magic"), 24: ((1380, 602), "support"),
    },
}
SPACE_TILE_DX, SPACE_TILE_DY = 60, -45          # sign -> the middle of its space (nominal; real_env retries a few px around it)
SPACE_AIM_DX = 130                               # the lane beside the island, for towers that are aimed by hand


def space_slots(slug):
    """The tower spaces of a 'spaces' map as extra slots: [{x, y, kind, gate, cat, aim}] ([] for every other map).
    gate = the number of rounds that must have been played before the space is open (None = open from the start)."""
    out = []
    for n, ((sx, sy), cat) in sorted(SPACE_SIGNS.get(slug, {}).items()):
        x, y = sx + SPACE_TILE_DX, sy + SPACE_TILE_DY
        out.append({"n": n, "x": x, "y": y, "kind": "water" if cat == "water" else "land",
                    "gate": None if n == 1 else (0 if n == 2 else n),       # 2 is open from the start too (seen live)
                    "cat": "water_only" if cat == "water" else cat, "aim": [x + SPACE_AIM_DX, y]})
    return out


def hero_cost(cost_mult):
    return int(round(HERO_BASE_COST * cost_mult / 5.0) * 5)


def check_hud_matches_mode(mode, hud):
    """A freshly launched game must look like the mode that was clicked: Impoppable and CHIMPS have 1 life, every other mode
    has many. Seen live (Logs, Hard - Magic Monkeys Only): the launch ended up in a 1-life game of a mode that was already
    won, and the bot trained in it as if it were the stage. `hud` = (money, lives, first_round, last_round).
    Test mode plays the game it is handed, including a CHIMPS game whose lives were changed."""
    if mode.get("test"):
        return
    lives = hud[1]
    if bool(mode.get("one_life")) != (lives <= 1):
        raise CampaignError("the game on screen has %s life(s) but %s should have %s - the wrong mode seems to have started"
                            % (lives, mode["name"], "1" if mode.get("one_life") else "more than 1"))


# ---- which map is on screen? --------------------------------------------------------------------------------------
# Seen live: the launch of Skull Tweak silently failed (BTD6 was not the front window), the Middle Of The Road game that was
# still on screen passed the HUD check ($650, 1 life look the same on every CHIMPS map), and the slot scan stored Middle Of The
# Road's spots as Skull Tweak's. The bot then placed towers for the wrong map for 40 games. So a fresh game is compared with a
# small picture of every map the bot knows: it must not look like another map, and must look like its own when it has one.
FP_W, FP_H = 40, 24
SAME_MAP_T = 15.0        # mean colour difference below this = the same map (two views of one map differ by ~6, two maps by > 30)
OWN_MAP_MAX = 30.0       # a map that differs from its own saved picture by more than this is not that map


def map_fingerprint(frame):
    """A 40x24 colour thumbnail of the play field (HUD, shop and the hero panel cropped away)."""
    h, w = frame.shape[:2]
    crop = frame[int(0.12 * h):int(0.95 * h), int(0.04 * w):int(0.78 * w)]
    return cv2.resize(crop, (FP_W, FP_H), interpolation=cv2.INTER_AREA).astype(np.float32)


def fingerprint_distance(a, b):
    return float(np.abs(a - b).mean())


def map_json_slugs(maps_dir):
    """Map ids that have a maps/<slug>.json. Slot backups (slug_kept.json) are not maps."""
    try:
        names = os.listdir(maps_dir)
    except OSError:
        return []
    out = []
    for name in names:
        if not name.endswith(".json") or name.endswith("_ref.json") or name.endswith("_kept.json"):
            continue
        out.append(name[:-5])
    return sorted(out)


def _map_picture(maps_dir, slug):
    """The saved picture of a map: its ref file, else the slot-scan overlay - but only for a map whose slots were scanned
    (a discarded scan leaves no slots, and its picture must not be trusted)."""
    ref = os.path.join(maps_dir, slug + "_ref.json")
    try:
        with open(ref, encoding="utf-8") as f:
            d = json.load(f)
        return np.array(d["fp"], dtype=np.float32).reshape(FP_H, FP_W, 3)
    except (OSError, ValueError, KeyError):
        pass
    try:
        with open(os.path.join(maps_dir, slug + ".json"), encoding="utf-8") as f:
            if not json.load(f).get("slots"):
                return None
    except (OSError, ValueError):
        return None
    png_path = os.path.join(maps_dir, slug + "_scan.png")
    if not os.path.isfile(png_path):
        return None
    png = cv2.imread(png_path)
    return None if png is None else map_fingerprint(png)


def check_map_identity(frame, slug, maps_dir):
    """Raise CampaignError when the fresh game on screen is another map's (or clearly not this one's). Returns the
    fingerprint of the frame."""
    fp = map_fingerprint(frame)
    names = map_json_slugs(maps_dir)
    for other in names:
        if other == slug:
            continue
        pic = _map_picture(maps_dir, other)
        if pic is not None and fingerprint_distance(fp, pic) < SAME_MAP_T:
            raise CampaignError("the game on screen looks like %s, not %s - the map did not launch (BTD6 not in front?)"
                                % (other, slug))
    own = _map_picture(maps_dir, slug)
    if own is not None and fingerprint_distance(fp, own) > OWN_MAP_MAX:
        raise CampaignError("the game on screen does not look like the saved picture of %s (difference %.0f)"
                            % (slug, fingerprint_distance(fp, own)))
    return fp


def save_map_ref(maps_dir, slug, fp):
    try:
        os.makedirs(maps_dir, exist_ok=True)
        with open(os.path.join(maps_dir, slug + "_ref.json"), "w", encoding="utf-8") as f:
            json.dump({"slug": slug, "fp": [int(round(v)) for v in fp.reshape(-1)]}, f)
    except OSError as e:
        log.warning("could not save the picture of %s: %s", slug, e)


def has_slots(maps_dir, slug):
    try:
        with open(os.path.join(maps_dir, slug + ".json"), encoding="utf-8") as f:
            return bool(json.load(f).get("slots"))
    except (OSError, ValueError):
        return False


def retire_runs(runs_dir, slug):
    """A map was scanned afresh: every per-slot number of its old runs (brain inputs, slot knowledge) points at other places
    now. Move those run folders aside (kept, not deleted) so the stage starts from a warm-started brain. Returns the names."""
    moved = []
    try:
        entries = sorted(os.listdir(runs_dir))
    except OSError:
        return moved
    stamp = time.strftime("%m%d_%H%M%S")
    for name in entries:
        if name.startswith(slug + "__") and "__retired_" not in name and os.path.isdir(os.path.join(runs_dir, name)):
            try:
                os.rename(os.path.join(runs_dir, name), os.path.join(runs_dir, "%s__retired_%s" % (name, stamp)))
                moved.append(name)
            except OSError as e:
                log.warning("could not move %s aside: %s", name, e)
    return moved


def stage_overrides(m, mode, hud, map_info, seed_from, base_cfg, budget_total=None, roster=None):
    """Config overrides for one (map, mode) stage, to be deep-merged over the base config."""
    from .rounds import set_for_mode
    money, lives, first, last = hud
    played = last - first + 1
    roster = ROSTERS[mode["roster"]] if roster is None else roster
    roster = [n for n in roster if TOWER_BY_NAME[n].get("hotkey")]      # towers without a bound hotkey can't be bought
    hero = dict(base_cfg.get("hero") or {})
    if hero:
        hero["cost"] = hero_cost(mode["cost_mult"])
    slots = [list(p) for p in map_info["slots"]]
    kinds = list(map_info["slot_kinds"])
    aim = list(map_info.get("aim") or [])
    room = list(map_info.get("room") or [])
    gate, cat = [None] * len(slots), [None] * len(slots)
    spaces = space_slots(m["slug"])
    if spaces:
        aim = (aim + [list(p) for p in slots[len(aim):]])[: len(slots)] if aim else []
        for sp in spaces:
            slots.append([sp["x"], sp["y"]])
            kinds.append(sp["kind"])
            gate.append(sp["gate"])
            cat.append(sp["cat"])
            if aim:
                aim.append(sp["aim"])
            if room:
                room.append(8)
    if aim:
        aim = (aim + [list(p) for p in slots[len(aim):]])[: len(slots)]
    big = [None] * len(slots)                  # True = a spot found for big towers only (after the spaces: their numbers stay)
    for k, (bx, by) in enumerate(map_info.get("big_slots") or []):
        slots.append([int(bx), int(by)])
        kinds.append("land")
        gate.append(None)
        cat.append(None)
        big.append(True)
        if aim:
            ba = map_info.get("big_aim") or []
            aim.append(list(ba[k]) if k < len(ba) else [int(bx), int(by)])
        if room:
            room.append(8)
    ov = {
        "id": stage_id(m["slug"], mode["id"]),
        "name": "%s - %s %s" % (m["name"], mode["diff"].title(), mode["name"]),
        "run_name": run_name(m["slug"], mode["id"]),
        "towers": TOWER_LIST,
        "allowed_towers": roster,
        "slots": slots,
        "slot_kinds": kinds,
        "safe_click": map_info["safe_click"],
        "slot_aim": aim,
        "slot_room": room,
        "slot_gate": gate,
        "slot_cat": cat,
        "slot_big": [bool(b) for b in big],
        # where each tower that was refused somewhere really fits (its own Sandbox scan, see sandbox_tower_scan)
        "slot_allow": _fit_allow(map_info, slots),
        "tower_scanned": scanned_towers(map_info),
        "game": {"max_round": played, "start_lives": lives, "start_money": money, "cost_mult": mode["cost_mult"],
                 "max_tier": 5, "fresh_launch": True, "first_round": first, "last_round": last,
                 "continuous": bool(mode.get("continuous")),
                 "spend_all_first": mode.get("roster") == "no_income",      # Deflation: buy everything before round one
                 "mode_id": mode["id"],
                 "round_set": set_for_mode(mode["id"]),
                 "round_alt": set_for_mode(mode["id"]) == "alt",
                 "label": "%s - %s - %s (rounds %d-%d, %d played, %d lives, $%d)"
                          % (m["name"], mode["diff"].title(), mode["name"], first, last, played, lives, money)},
        # a stage never starts from a leftover Victory card: the campaign itself walks home after a win
        "reset": {"victory": [], "from_menu": []},
    }
    if hero:
        ov["hero"] = hero
    if mode.get("one_life") or lives <= 1:
        ov["anchors"] = {"defeat": {"pad": 60}, "victory": {"pad": 60}}
        ov["reset"]["defeat_alt"] = [[{"type": "click", "x": 957, "y": 806, "wait": 2.5},
                                      {"type": "click", "x": 1134, "y": 728, "wait": 2.5}]]
    if seed_from:
        ov["seed_from"] = seed_from
    if budget_total:
        ov["budget_total_episodes"] = int(budget_total)
    return ov


def pick_seed(runs_dir, mode_id, exclude=None):
    """Warm-start source for a new run.

    The control panel's default algorithm wins when it is set: that brain is the foundation, whichever map it
    came from. Otherwise the newest finished brain of the same mode on another map, else the CHIMPS brain,
    else the Half Cash brain from the Three Mines work.
    """
    try:
        from .brains import get_default
        default = get_default(runs_dir)
    except Exception:
        default = None
    if default and default != exclude and os.path.isfile(os.path.join(runs_dir, default, "model.npz")):
        return default
    best, best_t = None, -1
    if os.path.isdir(runs_dir):
        for d in os.listdir(runs_dir):
            if d == exclude or not d.endswith("__" + mode_id):
                continue
            mp = os.path.join(runs_dir, d, "model.npz")
            if os.path.exists(mp) and os.path.getmtime(mp) > best_t:
                best, best_t = d, os.path.getmtime(mp)
    if best:
        return best
    for d in ("chimps2", "halfcash"):
        if os.path.exists(os.path.join(runs_dir, d, "model.npz")):
            return d
    return None


def scan_probe_keys(roster):
    """Hotkeys for a map sweep. Land spots are probed with a Mortar Monkey, water spots with a Monkey Buccaneer.
    A mode that does not allow one of those falls back to the first land or water tower it does allow."""
    names = set(roster or [])
    if "mortar" in names and TOWER_BY_NAME["mortar"].get("hotkey"):
        land_key, land_name = TOWER_BY_NAME["mortar"]["hotkey"], "mortar"
    else:
        land_name = next((n for n in roster or []
                          if not TOWER_BY_NAME[n].get("water") and n != "banana_farm" and TOWER_BY_NAME[n].get("hotkey")), None)
        land_key = TOWER_BY_NAME[land_name]["hotkey"] if land_name else None
    if "monkey_buccaneer" in names and TOWER_BY_NAME["monkey_buccaneer"].get("hotkey"):
        water_key, water_name = TOWER_BY_NAME["monkey_buccaneer"]["hotkey"], "monkey_buccaneer"
    else:
        water_name = next((n for n in roster or [] if TOWER_BY_NAME[n].get("water") and TOWER_BY_NAME[n].get("hotkey")), None)
        water_key = TOWER_BY_NAME[water_name]["hotkey"] if water_name else None
    log.info("map sweep: land spots with %s, water spots with %s", land_name or "none", water_name or "none")
    return land_key, water_key


def ensure_map_slots(game, m, mode, maps_dir, roster=None):
    """The tower slots of map `m`: loaded from maps/<slug>.json, or scanned now (the game must be on round 1 of `mode`).
    A map first scanned in a mode without naval towers is scanned again later, when a mode with them comes up, and only
    the water slots are added."""
    path = os.path.join(maps_dir, m["slug"] + ".json")
    info = None
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                info = json.load(f)
        except (OSError, ValueError):
            info = None
    roster = ROSTERS[mode["roster"]] if roster is None else roster
    roster = [n for n in roster if TOWER_BY_NAME[n].get("hotkey")]
    land_key, water_key = scan_probe_keys(roster)
    need_water = bool(water_key) and not (info and info.get("water_scanned"))
    if info and info.get("slots") and not need_water:
        from . import slotscan
        if "big_slots" not in info and land_key:    # cached before the big-tower scan existed: sweep once, now (also gives 'room')
            try:
                info = slotscan.add_big(game, info, land_key, maps_dir)
            except Exception as e:                  # a scan problem must never stop the stage
                logging.getLogger("campaign").warning("big-tower scan failed (%s) - no big-tower spots on this map", e)
        if "room" not in info and land_key:         # cached before clearance was recorded: measure it once, now
            try:
                info = slotscan.add_room(game, info, land_key, maps_dir)
            except Exception as e:                  # a probe problem must never stop the stage
                logging.getLogger("campaign").warning("slot clearance probe failed (%s) - big towers unrestricted", e)
        return info
    from . import slotscan
    # Land comes from the Mortar's ghost and water from the boat's. An amphibious tower is not used as a stand-in,
    # or the land sweep would be skipped and the Mortar would never be placed on the cursor.
    return slotscan.scan_map(game, land_key, water_key, maps_dir, m["slug"], existing=info if info and info.get("slots") else None,
                             amph_keys=())


# ------------------------------------------------------------------------------------------------- the big-tower scan
# Big spots used to come from a Dart Monkey's ghost plus a guess about free ground, and the Monkey Ace was then refused on
# all four of them (Skull Tweak). Now each map is scanned once in a Sandbox game with the real Monkey Ace and Heli Pilot
# ghosts (slotscan.add_big_real); maps/<slug>.json says big_real: true afterwards.
# (The Super Monkey is not swept: it fits anywhere the Ace or the Heli fits, and its red cape fooled the red-ghost test.)
BIG_PROBES = ("monkey_ace", "heli_pilot")


def big_scan_wanted(info, roster):
    """True if the map's big spots still come from the old guess and some tower of this mode's roster is a big one (a Banana
    Farm is big but keeps to the ordinary slots). Two failed tries and it is left alone."""
    if not info or not info.get("slots") or info.get("big_real") or int(info.get("big_real_tries", 0)) >= 2:
        return False
    return any(TOWER_BY_NAME[n].get("big") and not TOWER_BY_NAME[n].get("income") for n in roster if n in TOWER_BY_NAME)


def _save_map_info(maps_dir, info):
    with open(os.path.join(maps_dir, info["slug"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


def sandbox_big_scan(game, nav, m, mode, maps_dir, info):
    """Open the map in Sandbox and scan it with the real big towers. Returns the new map info; on any failure the old info comes
    back with big_real_tries + 1 (it is saved, so a broken Sandbox screen costs two tries, not a loop). The game is left in
    the Sandbox game either way: the caller launches the real stage again."""
    from . import slotscan
    probes = [(n, TOWER_BY_NAME[n]["hotkey"]) for n in BIG_PROBES if TOWER_BY_NAME[n].get("hotkey")]
    land_key = TOWER_BY_NAME["dart_monkey"].get("hotkey")
    try:
        nav.launch_sandbox(m, mode["diff"])
        return slotscan.add_big_real(game, info, probes, maps_dir, land_key=land_key)
    except Exception as e:
        if type(e).__name__ in ("UserStop", "FailSafeException"):
            raise
        log.warning("%s: the sandbox big-tower scan failed (%s: %s) - keeping the old big-tower spots", m["slug"],
                    type(e).__name__, e)
        out = dict(info)
        out["big_real_tries"] = int(info.get("big_real_tries", 0)) + 1
        try:
            _save_map_info(maps_dir, out)
        except OSError:
            pass
        return out


def forget_big_slot_stats(runs_dir, run, first_big):
    """The big spots moved: whatever the run's knowledge says about slot numbers `first_big` and up (failures, pops, 'dead')
    belongs to the old spots. Removes it; returns how many entries went."""
    path = os.path.join(runs_dir, run, "knowledge.json")
    if not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as f:
            k = json.load(f)
    except (OSError, ValueError):
        return 0
    gone = 0
    for key in ("slot_fail", "slot_eff", "slot_dead", "space_off", "path_closed", "combo_eff"):
        d = k.get(key)
        if not isinstance(d, dict):
            continue
        for name in list(d):
            parts = name.split("|")
            tail = parts[1] if key in ("path_closed", "combo_eff") and len(parts) == 3 else parts[-1]      # "name|slot|path" / "name|slot" / "slot"
            if tail.isdigit() and int(tail) >= first_big:
                del d[name]
                gone += 1
    if gone:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(k, f)
        os.replace(tmp, path)
    return gone


# ------------------------------------------------------------------------------------------------- tower-specific scans
# A tower that was refused somewhere gets a scan of its own after that game: one Sandbox visit, its real ghost on every slot.
def _fit_allow(info, slots):
    from . import slotscan
    return slotscan.fit_allow(info, slots)


def scanned_towers(info):
    """Names that need no (more) tower scan on this map: scanned already, or two tries that found no ghost. A tower marked big
    (Heli, Ace, Super Monkey, Mortar, Monkey Village, Banana Farm) is covered by the big-tower scan's Ace/Heli result and is
    never scanned on its own."""
    done = set((info.get("tower_fit") or {}))
    done |= {n for n, t in (info.get("tower_scan_tries") or {}).items() if int(t) >= 2}
    done |= {n for n, t in TOWER_BY_NAME.items() if t.get("big")}
    return sorted(done)


def sandbox_tower_scan(game, nav, m, mode, maps_dir, info, names):
    """Open the map in Sandbox and scan the towers in `names` (the ones that were refused) with their real ghosts. Returns the
    new map info; on any failure the old info comes back with each name's try counted (saved, so a broken Sandbox screen
    costs two tries per tower, not a loop). The game is left in the Sandbox game either way: the caller launches the stage again."""
    from . import slotscan
    towers = [(n, TOWER_BY_NAME[n]["hotkey"]) for n in names if n in TOWER_BY_NAME and TOWER_BY_NAME[n].get("hotkey")]
    mute = [n for n in names if n not in {t for t, _ in towers}]        # no hotkey: nothing to scan, never ask again
    try:
        nav.launch_sandbox(m, mode["diff"])
        out = slotscan.add_tower_fits(game, info, towers, maps_dir)
    except Exception as e:
        if type(e).__name__ in ("UserStop", "FailSafeException"):
            raise
        log.warning("%s: the sandbox tower scan (%s) failed (%s: %s)", m["slug"], ", ".join(names), type(e).__name__, e)
        out = dict(info)
        tries = dict(info.get("tower_scan_tries") or {})
        for n, _ in towers:
            tries[n] = int(tries.get(n, 0)) + 1
        out["tower_scan_tries"] = tries
    if mute:
        tries = dict(out.get("tower_scan_tries") or {})
        for n in mute:
            tries[n] = 2
        out["tower_scan_tries"] = tries
    try:
        _save_map_info(maps_dir, out)
    except OSError:
        pass
    return out
