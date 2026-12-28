"""Config handling: built-in defaults, overridden by config.json (written by calibrate.py)."""
import copy
import json
import os

# Base prices are Medium-difficulty guesses. They only seed the bot's cost estimate:
# the real price is measured from the money drop the first time each tower is bought.
# Hotkeys are the Steam defaults for the primary/military/magic/support rows - but Ninja Kiwi
# lets you rebind them (Settings -> Hotkeys), so check them there and edit config.json.
DEFAULT_TOWERS = [
    {"name": "dart_monkey",   "hotkey": "q", "base_cost": 200},
    {"name": "boomerang",     "hotkey": "w", "base_cost": 315},
    {"name": "bomb_shooter",  "hotkey": "e", "base_cost": 525},
    {"name": "tack_shooter",  "hotkey": "r", "base_cost": 280},
    {"name": "ice_monkey",    "hotkey": "t", "base_cost": 500},
    {"name": "sniper_monkey", "hotkey": "z", "base_cost": 350},
    {"name": "wizard_monkey", "hotkey": "a", "base_cost": 400},
    {"name": "banana_farm",   "hotkey": "h", "base_cost": 1250, "no_pops": True, "income": True, "big": True, "min_room": 4, "hover": True, "no_target": True},
]

DEFAULT_CONFIG = {
    "run_name": "default",
    # Screen areas [x, y, w, h] that clicks must never touch on the Defeat screen: the "Retry Last Round" button
    # (x ~1229-1350, y ~770-920 incl. its label). Using it would void the CHIMPS black medal.
    "never_click": [[1215, 770, 150, 150]],
    "stop_keys": ["ctrl+alt+f10", "f10"],   # global hotkeys that stop the trainer (after its current action)
    "game": {
        "max_round": 40,        # Easy = 40, Medium = 60, Hard = 80 (the round that ends the game in a win)
        "start_lives": 200,     # Easy 200, Medium 150, Hard 100
        "start_money": 850,
        "cost_mult": 0.85,      # Easy 0.85, Medium 1.0, Hard 1.08, Impoppable 1.2
        "max_tier": 4,          # cap upgrade tier (tiers 3-5 may be XP-locked on your account)
    },
    "towers": DEFAULT_TOWERS,
    "hero": None,       # e.g. {"name": "silas", "hotkey": "u", "cost": 650}: placed first in every game
    "keys": {"start": "space", "upgrade": [",", ".", "/"]},
    "screen": {"w": 1920, "h": 1080},
    "regions": {},     # "money" / "lives" / "round" -> [x, y, w, h]   (set by calibrate.py)
    "anchors": {},     # name -> {"rect": [x, y, w, h], "file": "calibration/<name>.png", "threshold": 0.8}
    "slots": [],       # [[x, y], ...] candidate tower spots, best first (set by calibrate.py)
    "safe_click": None,  # [x, y] empty ground used to deselect towers
    "reset": {"defeat": [], "victory": [], "restart": [], "recover": []},
    "ocr": {"backend": "auto", "threshold": 190, "scale": 3},
    # Activated abilities (Snowstorm / Absolute Zero, Turbo / Perma Charge, Glue Strike, Blade Maelstrom, hero, ...).
    # BTD6 binds them to the number keys in the order they sit in the ability bar. While a round runs the bot presses
    # these keys every `interval` seconds: a key whose ability is on cooldown (or doesn't exist) does nothing.
    # The Mod tab's Auto Ability box turns those key presses off and leaves the clicks to AutoAbilityMod.
    "abilities": {"enabled": True, "keys": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
                  "interval": 4.0, "gap": 0.12, "from_round": 1},
    "timing": {
        "key_hold": 0.05, "after_hotkey": 0.12, "after_move": 0.12, "after_click": 0.35,
        "poll": 0.4, "round_timeout": 900.0, "start_confirm_timeout": 6.0, "idle_confirm": 2,
        "after_end_wait": 3.0, "reset_idle_timeout": 120.0,
    },
    "targeting": {              # the agent may switch the targeting of every tower of a type (Tab cycles it)
        "enabled": True,
        "per_round": 2,         # at most this many switches between two START presses
    },
    "pops": {                   # read each tower's pop counter once, after the game ends
        "enabled": True,
        "every": 5,             # kept so an old config still loads; rounds no longer trigger a scan
        "low_lives_frac": 0.4,  # kept so an old config still loads; low lives no longer trigger a scan
        "y": 96, "h": 38,       # strip under the panel title, physical px
        "left_cx": 226, "right_cx": 1443,   # horizontal centre of the info panel when it is on the left / right
        "half_w": 110,
        "bar_y": 56, "bar_h": 44,           # purple title bar rows used to tell which side the panel is on
        # On the Defeat screen the 'Review Map' button shows the towers again, so their final pops can be read.
        # 'open' = that button, 'back' = the Continue button of the review view (physical px).
        # 'open_alt' = the same button when the panel has 3 buttons (Home / Restart / Review Map: no 'Retry Last Round', e.g.
        # after losing the first round of a CHIMPS game). Measured on a real defeat screenshot: Review Map is at (1179, 805).
        "review": {"open": [1065, 801], "open_alt": [1179, 806], "back": [1767, 983], "wait": 2.0},
    },
    # Where the price sits on each of the three upgrade buttons of the tower panel (physical px): y of the three rows, the
    # offset from the panel's centre (pops.left_cx / right_cx), half width / height of the strip that is read.
    "upgrade_prices": {"enabled": True, "rows": [537, 687, 836], "dx": 108, "half_w": 64, "half_h": 20},
    # a text file saying what the bot is saving up for (keep it open in Notepad on the other monitor); path is relative to the
    # bot's folder
    "notepad": {"enabled": True, "file": "saving_for.txt"},
    # The live score is btd6ai/scoring.py: +1 a round, +1.1 when that round loses no lives,
    # +50 for a win, -20 for a loss, -0.1 per life lost, +0.1 per life gained.
    # The keys below stay so an older config.json still loads. The trainer does not pay them.
    # Failsafe: a build action (buy, upgrade, merge, target) that has not finished after this many seconds is given up, what is on
    # the cursor is dropped, and the next action is START ROUND. 0 or enabled false = off.
    "failsafe": {"enabled": True, "action_timeout_s": 300},
    # Playing together with another PC through a shared cloud folder (btd6ai/sync.py, btd6ai/pool.py). Off until "dir" is set.
    "sync": {"enabled": True, "dir": "", "machine": "", "pool": True, "interval_s": 120},
    "reward": {
        "progress": 1.0,        # unused by the trainer; the round points live in scoring.py
        "life_penalty": 0.02,   # per life leaked
        "defeat_penalty": 10.0,       # losing the game: this flat part (was 3.0 in all: a loss cost less than three rounds of progress) ...
        "defeat_per_round": 0.5,      # ... plus this for every round of the mode that was never played (the mode's own last round counts)
        "victory_bonus": 20.0,
        "fail_penalty": 0.05,   # a click that did not land (bad spot, misread). Kept small so trying things is not punished hard.
        # End of a game that really ended (not a stop): every tower that never got a path to `low_tier_min_tier` (after being on
        # the board `low_tier_min_rounds` rounds) costs this, taken off the step that bought it. 0 = off.
        "low_tier_penalty": 0.5,
        "low_tier_min_tier": 3,
        "low_tier_min_rounds": 2,
        # A tower that finishes with 0 pops. Flat `zero_pop_penalty` when cash_scale is 0. A scale above 0 charges
        # penalty * dollars / scale, then `zero_pop_cap` (if above 0) stops one tower from being worth more than the whole game.
        # One point per dollar made a $5,000 miss cost more than fifty wins, and the learner stopped trying.
        "zero_pop_penalty": 1.0,
        "zero_pop_cash_scale": 0.0,
        "zero_pop_cap": 2.0,
        # Paid on the upgrade step itself, for ANY tower: the upgrade that takes a path to tier 4, and a bigger one for the
        # upgrade that takes it to tier 5 (a tower that gets all the way there earns both). 0 = off.
        "tier4_bonus": 2.0,
        "tier5_bonus": 6.0,
        # At the end of a game, for every tower with a tier-5 path AND a cross path at tier 2 (a 5-2-0):
        #   raw = its pops (as of its last counter reading) ;  reward = coef x raw / scale   (NO cap)
        # booked on the step that bought its tier 5. No rounds-as-tier-5 factor and no division by cost. scale = the pops that count as
        # 1 (with coef 2.0: a tower that pops 10k pays +1, one that pops 100k pays +10). 0 = off.
        "tier5_end_coef": 2.0,
        "tier5_end_scale": 20000.0,
        "tier5_end_cross_min": 2,
        # End of a game: each tower that popped (or a farm that made cash) and stood at least 2 rounds earns
        # min(cap, coef * log(pops per round stood) / log(money spent)) on the step that bought it.
        # Per round, so a tower placed early is not paid more than one placed later for the same rate.
        # Bounded, so a full board cannot drown the +1 per round. 0 = off.
        "outcome_coef": 0.45,
        "outcome_cap": 1.25,
        # When on, the three lessons above (0 pops, stuck below tier 3, the log outcome) are replaced by one grade:
        # pops per $1,000 per round the tower stood, split across the buy and its upgrades, capped so it stays in the tens.
        # A tower with 0 pops scores 0. Village and Glue have their own grades (see btd6ai/grading.py).
        "job_grade": True,
        "grade_per_eff": 0.15,
        "grade_cap": 20.0,
        "special_penalty": 3.0,
        "village_per_neighbor": 1.5,
        "village_place_cap": 8.0,
        "village_lift_scale": 0.12,
        "village_lift_cap": 12.0,
        "glue_min_games": 3,
        "glue_cap": 12.0,
        "glue_lead_bonus": 4.0,
        # While playing: the first time this map tries an action it earns `curiosity_bonus` (start earns the smaller
        # `curiosity_start`). Repeats pay bonus/sqrt(times tried). The whole game cannot earn more than `curiosity_cap`.
        "curiosity_bonus": 0.30,
        "curiosity_start": 0.04,
        "curiosity_step_cap": 0.35,
        "curiosity_cap": 6.0,
        # Optional immediate edit of one output bias for a dud buy. Off: the bounded penalty above is learned from replay,
        # and a bias edit would push that buy down in every situation at once. Set above 0 to turn the edit back on.
        "dud_q_shove": 0.0,
        "dud_q_shove_max": 20.0,
        "trial_upgrade_bonus": 0.15,   # small bonus for each upgrade bought on the new-type trial tower, ...
        "trial_upgrade_bonus_max": 5,  # ... for its first this-many upgrades of a game (5 x 0.15 = 0.75, less than one round); 0 = off
    },
    "episode": {
        "max_actions_per_round": 10,   # after this many build actions the bot must start the round
        "slot_explore_prob": 0.25,     # (the old way of picking the slot, used when net_picks_slot is off:) chance to pick one of the next few free slots instead of the best
        "slot_explore_top": 4,
        # True: the network picks the SLOT too - one action 'buy tower t on slot s' per pair, so each tower+slot pair has its own value
        # (BuildModel.SLOT0). False: the network picks the type and pick_slot (ranking by what the spots popped) picks the slot.
        "net_picks_slot": True,
        # the opening (towers bought before the first round) learns from how the game went (BuildModel.learn_opening)
        "opening_explore_prob": 0.12,  # chance to try a spot with little evidence for an opening tower instead of the best-proven
        "opening_repeat_limit": 1,     # a whole opening that lost this often and never got past the first rounds is never played again
        "opening_prior_n": 2.0,        # an unseen opening starts at 50%, worth this many games
        "opening_min_tries": 3,        # spots tried in fewer games than this are still worth a try ...
        "opening_bad_rate": 0.3,       # ... unless their record already looks this bad
        "min_upgrade_money": 100,
        # Tier-5 prices are unknown until bought; they are never below this (Hard prices run ~$20-35k for the big ones)
        "tier5_min_price": 14000,     # the cheapest tier 5 seen so far costs 17,820 (CHIMPS prices); 8,000 failed ~30 probes a night
        "force_spend": True,           # once the board is built out AND the bank covers every upgrade on offer, the most expensive is bought
        "force_spend_needs_all": True, # False = the old rule: buy the priciest affordable upgrade as soon as the board is built out
        "max_towers": 15,              # HARD cap on towers bought per game (the hero is extra); 0 = no cap
        "trial_new_type": True,        # by trial_by_round the board must hold a tower type not bought in the last trial_gap_games games
        "trial_gap_games": 10,
        "trial_from_round": 14,        # from here the bot saves for the trial tower (everything else is on hold) ...
        "trial_by_round": 20,          # ... so that it is on the board by here
        "trial_give_up_round": 30,     # still not bought by here (e.g. too dear): forget the trial this game
        "trial_exclude": [],           # tower names never to pick as the trial tower (empty: any type may be picked)
        "trial_max_fails": 3,          # refused placements of the trial tower before it is dropped for this game
        "trial_max_price": 3000,       # only types that cost at most this are forced; dearer ones can still be bought freely
        "hero_explore_prob": 0.3,      # Silas: chance to stand on a spot he has not stood on yet (the rest of the time: his best spot)
        "hero_pool": 8,                # ... among this many best-looking spots
        "hero_alpha": 0.4,
        "force_spend_min_towers": 15,  # "built out" = this many towers placed (0 = force from the very first upgrade)
        "tier5_prev_mult": 4.0,        # ...nor below this multiple of the tier-4 price on the same path
        "early_loss_rounds": 2,        # a game lost with at most this many rounds finished counts hard against the spots it used ...
        "early_loss_factor": 0.25,     # ... their pops-per-$ are learned as only this fraction (a few such losses and a spot is avoided)
        "big_min_room": 8,             # towers marked "big" (Heli, Ace, Super, Banana Farm) need this many of the 8 cells around a slot free
        "neighbor_px": 95,             # a failed placement this close to another tower is not blamed on the spot
    },
    # Server-owned brain. Off by default, so a normal launch keeps training on this PC.
    # The template with every field explained is distributed.template.json.
    "distributed": {
        "enabled": False,
        "base_url": "http://127.0.0.1:8765",
        "map_id": "skull_tweak",
        "mode": "test",
        "hero": "",
        "display_name": "",
        "allow_offline_cache": True,
        "heartbeat_s": 5,
        "background": True,
    },
    "agent": {
        "hidden": [128, 128], "lr": 5e-4, "gamma": 0.98, "batch": 64, "tau": 0.01,
        "replay_size": 50000, "learn_start": 300, "updates_per_step": 4, "episode_updates": 200,
        # Stay near eps_start for eps_hold_episodes games, then ease down to eps_end across eps_decay_episodes games.
        # The floor stays high enough that a map keeps trying new buys; 8% after 30 games never saw the action space.
        "eps_start": 0.9, "eps_end": 0.22, "eps_hold_episodes": 120, "eps_decay_episodes": 800,
        "explore_novel": True,   # while exploring, actions this map has rarely tried are more likely
        "explore_start_prob": 0.12, "grad_clip": 10.0, "n_step": 8,
    },
}


def deep_merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


# What shared_settings.json may change. These are the settings both PCs should agree on. Everything else (screen size, regions,
# hotkeys, slots, timing, the game mode and the run name, ...) stays in this PC's config.json: it describes this PC.
SHARED_KEYS = ("agent", "episode", "allowed_towers", "hero", "targeting", "failsafe", "reward_points")
LOCAL_LEAVES = (("episode", "neighbor_px"),)          # a distance in screen pixels, so it belongs to this PC's screen


def shared_settings(root):
    """The shared settings of the bot that lives in `root`, cut down to the keys above ({} if there is no file)."""
    try:
        with open(os.path.join(root, "shared_settings.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {k: copy.deepcopy(v) for k, v in data.items() if k in SHARED_KEYS}
    for top, leaf in LOCAL_LEAVES:
        if isinstance(out.get(top), dict):
            out[top].pop(leaf, None)
    return out


def load_config(path="config.json"):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            deep_merge(cfg, json.load(f))
        # the settings both PCs share are laid over this PC's own file; they are read here, never written into config.json
        deep_merge(cfg, shared_settings(os.path.dirname(os.path.abspath(path))))
    return cfg


def save_config(cfg, path="config.json"):
    from .hudmap import for_disk
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(for_disk(cfg), f, indent=2)
    os.replace(tmp, path)
