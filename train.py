#!/usr/bin/env python
"""Overnight trainer for the BTD6 bot.

    python train.py                         # open the control panel; Start and Stop live there
    python ui.py                             # the same panel
    python train.py --now                    # start training immediately in this terminal
    python train.py --sim --episodes 300     # smoke test on the fake game (no BTD6 needed, ~1 min)
    python train.py --now --hours 9          # real game, no panel; stop with F10 or the mouse in the top-left corner

Everything is checkpointed after every episode (network, replay buffer, learned game knowledge),
so you can stop and resume at any time - runs/<run_name>/ is the bot's whole "brain".
"""
import argparse
import copy
import csv
import json
import logging
import os
import shutil
import sys
import threading
import time

import numpy as np

from btd6ai.buildmodel import BuildModel, Knowledge
from btd6ai.config import deep_merge, load_config
from btd6ai import brains, livefeed
from btd6ai.dqn import (DQNAgent, Replay, expand_brain, widen_for_slots, widen_for_targets, widen_for_threats,
                        widen_replay_for_slots, widen_replay_for_targets, widen_replay_for_threats)
from btd6ai.envbase import AutomationHeld, GameStateError, UserStop
from btd6ai import failsafe, savingnote, winutil

CSV_FIELDS = ["episode", "wallclock", "seconds", "steps", "rounds_done", "status", "ret", "lives",
              "eps", "loss", "place_ok", "place_fail", "upg_ok", "upg_fail", "towers"]


class Notes:
    """Plain-text diary the bot keeps for whoever reads it next (runs/<run>/NOTES.md): one line per
    episode, every error with a screenshot folder, and why/when it stopped. Appends only."""

    def __init__(self, path):
        self.path = path

    def _write(self, text):
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass

    def head(self, text):
        self._write("\n## " + time.strftime("%Y-%m-%d %H:%M:%S") + "  " + text)

    def add(self, text):
        self._write("- " + time.strftime("%H:%M:%S") + "  " + text)


MAX_ERRORS_IN_A_ROW = 6


def _distributed_requested(args, cfg):
    """Standalone is the default. --distributed, the panel's launch file, or config can turn the server brain on."""
    if getattr(args, "standalone", False):
        return False
    if getattr(args, "distributed", False):
        return True
    path = os.path.join(getattr(args, "runs", "runs"), "_ui", "launch_mode.json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "distributed" in data:
            return bool(data["distributed"])
    except (OSError, ValueError):
        pass
    return bool((cfg.get("distributed") or {}).get("enabled"))


def _launch_mode(runs):
    path = os.path.join(runs, "_ui", "launch_mode.json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _fast_forward_mod_requested(args, cfg):
    data = _launch_mode(getattr(args, "runs", "runs"))
    if "fast_forward_mod" in data:
        return bool(data.get("fast_forward_mod"))
    return bool((cfg.get("game") or {}).get("fast_forward_mod"))


def _auto_ability_mod_requested(args, cfg):
    data = _launch_mode(getattr(args, "runs", "runs"))
    if "auto_ability_mod" in data:
        return bool(data.get("auto_ability_mod"))
    return bool((cfg.get("game") or {}).get("auto_ability_mod"))


def _map_switched_flag(runs):
    return os.path.join(runs, "_ui", "map_switched")


def _write_launch_mode(runs, distributed):
    folder = os.path.join(runs, "_ui")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "launch_mode.json")
    data = _launch_mode(runs)
    data["distributed"] = bool(distributed)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def build_env(args, cfg, knowledge, rng, stop):
    if args.sim:
        from btd6ai.sim_env import SimEnv
        if not cfg["slots"]:
            cfg["slots"] = [[100 + 110 * (i % 6), 100 + 110 * (i // 6)] for i in range(30)]
        return SimEnv(cfg, knowledge, rng)
    from btd6ai.real_env import RealEnv
    return RealEnv(cfg, knowledge, rng, stop_check=stop.is_set, calib_dir=args.calib_dir)


def pop_lessons(env, agent, cfg, ended=True):
    """Fold the pop readings into the notebook, then apply the end-of-game constraints.

    The points were already paid as each round finished (rounds, lives, win or loss). This does not
    add or remove any. A finished game bans towers that ended on 0 pops from that exact slot, and the
    startup was already excluded if the first round moved the life total.
    Returns (0, report). `agent` is unused for points; it stays in the signature so callers do not change.
    """
    del agent, cfg
    pops_report = env.finish_episode()
    notes = []
    model = getattr(env, "model", None)
    if model is not None:
        model.k.drop_retired()
    mismatches = list(getattr(env, "target_mismatches", None) or [])
    if mismatches:
        shown = ", ".join("%s@%d believed %s, screen %s" % (
            row["tower"], row["slot"], row["believed"], row["seen"]) for row in mismatches[:8])
        notes.append("targeting mismatches: " + shown)
    ledger = getattr(env, "ledger", None)
    score_text = ledger.explain() if ledger is not None else ""
    if ledger is not None and model is not None and ended:
        model.k.note_score(ledger.as_dict())
    if score_text and notes:
        score_text = score_text + "\n" + "\n".join(notes)
    elif notes and not score_text:
        score_text = "\n".join(notes)
    env.score_text = score_text
    if score_text:
        from btd6ai.rewardlog import publish_text
        runs = getattr(getattr(env, "feed", None), "runs", None)
        if runs:
            publish_text(runs, score_text)
    one = ""
    if ledger is not None:
        one = "score: " + ledger.one_line()
    report = pops_report or ""
    extra = " | ".join([p for p in (one, " | ".join(notes) if notes else "") if p])
    if extra:
        report = (report + " | " if report else "") + extra
    return 0.0, report


def run_episode(env, agent, cfg, stop, max_steps=3000, verbose=False, session=None):
    savingnote.NOTE.say("New game starting.", "   (nothing to save for yet)")
    if getattr(agent, "visits", None) is not None:
        env.visits = agent.visits
    obs = env.reset()
    agent.begin_episode()
    if hasattr(env, "sync_bank"):
        env.sync_bank()
        obs = env.features()
    if verbose:
        logging.getLogger("train").info("new game started: money %s, lives %s", env.money, env.lives)
    eps = agent.epsilon()
    ret, steps, losses = 0.0, 0, []
    info = {"status": "ok"}
    feed = getattr(env, "feed", None)
    last = None
    fs_cfg = cfg.get("failsafe") or {}
    wd = failsafe.get()
    wd.limit_s = float(fs_cfg.get("action_timeout_s", 300)) if fs_cfg.get("enabled", True) else 0.0   # 0 = no timeout
    if feed is not None and getattr(feed, "runs", None):
        wd.watch(feed.runs)                   # the Discord panel's "Skip action" button works even with the timeout off
    force_start = False                   # set by the failsafe: the next action is START ROUND
    while True:
        if stop.is_set():
            raise UserStop()
        if feed is not None and feed.commands_due():
            poll = getattr(env, "ui_poll", None)
            if poll is not None:
                poll()
            if stop.is_set():
                raise UserStop()
        if session is not None:
            session.poll(env, agent)
            if session.automation_held():
                if feed is not None:
                    feed.note_status(env, agent, "killed" if session.killed else "paused")
                time.sleep(0.25)
                continue
            if session.take_skip():
                force_start = True
        elif feed is not None and getattr(feed, "runs", None):
            now = time.time()
            if now - float(getattr(env, "_trouble_at", 0.0) or 0.0) >= 0.4:
                env._trouble_at = now
                try:
                    from btd6ai import troubleshoot
                    troubleshoot.collect(feed.runs, env=env, extra={"in_game": True})
                except Exception:
                    pass
        if feed is not None and feed.paused():
            feed.note_status(env, agent, "paused")
            time.sleep(0.25)
            continue
        if hasattr(env, "sync_bank"):
            # The mask and the network both see the counter as it is now, not the end-of-round reading.
            env.sync_bank()
            obs = env.features()
        mask = env.valid_mask()
        a = env.forced_action() if hasattr(env, "forced_action") else None
        reason = "rule" if a is not None else "network"
        if force_start:
            a, reason, force_start = 0, "failsafe", False      # the last action ran past the limit: start the round
        if savingnote.NOTE.path:
            savingnote.NOTE.step(env, agent, obs, mask, a)      # what it is saving up for, shown in the trainer window
        if a is not None and getattr(env.model, "slot_pick", False) and 1 <= a <= env.model.T:
            # a forced purchase of a tower type (the new-type trial): the network still picks the slot, by its own values
            mdl = env.model
            lo = mdl.buy_action(a - 1, 0)
            b = agent.best_in(obs, mask, lo, lo + mdl.n_slots)
            if b is not None:
                a = b
        if a is None:
            a, explored = agent.act(obs, mask, eps)
            reason = "explore" if explored else "network"
            if a == 0 and hasattr(env, "forced_if_declined"):         # it chose to start the round: with the bank covering every
                f = env.forced_if_declined()                          # upgrade on offer, the priciest one is bought instead
                if f is not None:
                    a = f
                    reason = "rule"
                    if verbose:
                        logging.getLogger("train").info("  forced buy (the bank covers every upgrade on offer and it chose to "
                                                        "start the round instead): bank $%d", env.money)
        elif verbose:
            logging.getLogger("train").info("  forced buy (spend rule, new-type trial or must-have upgrade): bank $%d", env.money)
        try:
            if a != 0:                            # a build action (START has its own round timeout)
                try:
                    what = " ".join(str(x) for x in env.model.decode(a))
                except Exception:
                    what = ""
                wd.arm("action %s %s" % (a, what))
            try:
                obs2, r, done, info = env.step(a)
            finally:
                wd.disarm()
        except failsafe.ActionTimeout:
            skipped = wd.last_why == "skip"
            logging.getLogger("train").error(
                "failsafe: action %s %s - given up; dropping what is on the cursor and starting the round",
                a, "skipped from the Discord panel" if skipped else "ran past %.0f s" % wd.limit_s)
            failsafe.recover(env)
            if session is not None and session.recorder is not None:
                session.recorder.watchdog_fires += 1
            force_start = True
            if feed is not None:
                try:
                    feed.note_decision(env, agent, obs, mask, a, "failsafe", {
                        "event": "failsafe", "status": "ok", "reward": 0.0,
                        "desc": ("skipped an action from the Discord panel - starting the round" if skipped else
                                 "gave up an action that ran past %d s - starting the round" % int(wd.limit_s)),
                        "rounds_done": env.rounds_done, "lives": env.lives, "money": env.money})
                except Exception:
                    pass
            continue
        if isinstance(info, dict):
            info["reward"] = float(r)
        last = (obs, mask, a, reason, info)
        if feed is not None:
            feed.note_decision(env, agent, obs, mask, a, reason, info)
        if verbose:
            logging.getLogger("train").info("  %-44s -> %-9s money %5d | round %2d | lives %3d | r=%+.2f",
                                            info["desc"], info["event"], info["money"], info["rounds_done"],
                                            info["lives"], r)
        agent.remember(obs, a, r, obs2, env.valid_mask(), float(done))
        if session is not None:
            session.note_step(env, obs, mask, a, reason, info)
        obs, ret, steps = obs2, ret + r, steps + 1
        if done or steps >= max_steps:
            break
    if feed is not None and last is not None:
        feed.note_decision(env, agent, last[0], last[1], last[2], last[3], last[4], force=True)
    agent.flush()
    if info.get("status") == "defeat" and info.get("death_round"):
        lost = ", ".join(info.get("lost_to") or [])
        savingnote.NOTE.say("Game over on round %d." % info["death_round"],
                            "   Lost to %s." % lost if lost else "   No special bloon in that round.")
    else:
        savingnote.NOTE.say("Game over (round %d)." % env.rounds_done, "   (starting the next game)")
    d_ret, pops_report = pop_lessons(env, agent, cfg)
    ret += d_ret
    # Standalone: the weights move once the score is final. Distributed: the replay is uploaded as it stands.
    if session is None and not getattr(agent, "distributed", False):
        for _ in range(int(cfg["agent"].get("episode_updates", 0))):
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
    return {"steps": steps, "ret": ret, "losses": losses, "status": info["status"] if done else "truncated",
            "rounds_done": env.rounds_done, "lives": env.lives, "eps": eps, "pops": pops_report,
            "lost_to": info.get("lost_to") or [], "death_round": info.get("death_round")}


def _learn_from_stopped_game(env, agent, cfg, log):
    """The bot was stopped in the middle of a game: it never reaches the end-of-game pop check.
    Report whatever readings are already on the towers. Rounds themselves do not scan pops."""
    try:
        if not getattr(env, "model", None) or not env.model.towers or env.rounds_done < 2:
            return
        agent.flush()
        d_ret, report = pop_lessons(env, agent, cfg, ended=False)
        log.info("stopped in the middle of a game (round %d): learned from the last pop readings%s",
                 env.rounds_done, (" - " + report) if report else "")
    except Exception as e:           # never let bookkeeping get in the way of a clean stop
        log.warning("could not learn from the stopped game: %s", e)


_file_handler = None


def setup_logging(run_dir):
    """Console + <run_dir>/train.log. Called once per stage (each medal has its own run folder)."""
    global _file_handler
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    if _file_handler is not None:
        root.removeHandler(_file_handler)
        _file_handler.close()
    _file_handler = logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8")
    _file_handler.setFormatter(fmt)
    root.addHandler(_file_handler)


# ---- medal curriculum --------------------------------------------------------------------
# config.json may hold "stages": [{"id": "halfcash", "name": ..., <config overrides>}, {"id": "chimps", ...}].
# The bot works on the first stage whose medal is not won yet; the first victory in it earns the medal and the
# bot goes straight on to the next stage (its own run folder, optionally warm-started from an earlier brain).
MEDALS_FILE = "medals.json"


def load_medals(path, stages, runs_dir):
    done = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                done = list(json.load(f).get("done", []))
        except (OSError, ValueError):
            done = []
    else:   # first time: any stage whose run already contains a victory counts as won
        for st in stages:
            csv_p = os.path.join(runs_dir, st["run_name"], "episodes.csv")
            if os.path.exists(csv_p):
                with open(csv_p, newline="", encoding="utf-8") as f:
                    if any(r.get("status") == "victory" for r in csv.DictReader(f)):
                        done.append(st["id"])
    return done


def save_medals(path, done):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"done": done, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    os.replace(tmp, path)


def stage_config(base, stage):
    cfg = copy.deepcopy(base)
    deep_merge(cfg, {k: v for k, v in stage.items() if k not in ("id", "name")})
    cfg["stage_id"], cfg["stage_name"] = stage["id"], stage.get("name", stage["id"])
    return cfg


def seed_run_from(src_dir, dst_dir, log, n_towers, fresh_slots=False):
    """Warm start: copy the network weights and the useful game knowledge of an earlier brain into a new run folder."""
    sm = os.path.join(src_dir, "model.npz")
    if not os.path.exists(sm):
        log.warning("seed_from: %s has no model.npz - starting from scratch", src_dir)
        return False
    T_old, T_new = expand_brain(sm, os.path.join(dst_dir, "model.npz"), n_towers)
    if T_new != T_old:
        log.info("Network expanded for the longer tower list: %d -> %d tower types", T_old, T_new)
    sk = os.path.join(src_dir, "knowledge.json")
    if os.path.exists(sk):
        with open(sk, encoding="utf-8") as f:
            k = json.load(f)
        k["upg_fail"] = {}       # 'failures' recorded while a tower panel covered the slots were misclicks
        k["place_cost"] = {}     # prices differ without Monkey Knowledge (CHIMPS): measure them again
        k["upg_cost"] = {}
        k["action_visits"] = {}  # which actions were tried is this map's own record, not the foundation's
        from btd6ai.buildmodel import RETIRED_KNOWLEDGE
        for key in RETIRED_KNOWLEDGE:
            k.pop(key, None)
        if fresh_slots:                  # another map: slot numbers mean other places there
            k["slot_fail"] = {}
            k.pop("path_closed", None)   # (slot numbers of another map mean nothing here)
            k.pop("score_log", None)
        with open(os.path.join(dst_dir, "knowledge.json"), "w", encoding="utf-8") as f:
            json.dump(k, f, indent=1)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--calib-dir", default="calibration")
    ap.add_argument("--sim", action="store_true", help="train on the built-in fake game")
    ap.add_argument("--hours", type=float, default=0, help="stop after the current episode once this long (0 = no limit)")
    ap.add_argument("--episodes", type=int, default=0, help="stop after this many episodes (0 = no limit)")
    ap.add_argument("--fresh", action="store_true", help="ignore any saved brain and start from scratch")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stage", default=None, help="work on this stage id (e.g. chimps) instead of the first unfinished one")
    ap.add_argument("--no-curriculum", action="store_true", help="ignore 'stages' in config.json; train the top-level config only")
    ap.add_argument("--map", default=None, help="campaign: only work on this map slug (e.g. skull_tweak)")
    ap.add_argument("--now", action="store_true",
                    help="start training in this terminal instead of opening the control panel")
    ap.add_argument("--distributed", action="store_true",
                    help="play with the server-owned brain and upload finished games")
    ap.add_argument("--standalone", action="store_true",
                    help="train on this PC (the default), even if config or the panel asked for distributed")
    args = ap.parse_args()
    if args.distributed or args.standalone:
        _write_launch_mode(args.runs, args.distributed and not args.standalone)
    # Before the panel's window exists. A scaled display ignores a later call, and the
    # settings-gear click then misses.
    winutil.enable_dpi_awareness()
    # A plain `python train.py` opens the panel. Flags that mean "run it now" (--now, --sim, a time
    # or episode limit) keep the old terminal behaviour so a smoke test does not wait for a click.
    if not args.now and not args.sim and not args.episodes and not args.hours:
        from ui import open_panel
        open_panel()
        return 0
    return run_training(threading.Event(), args)


def run_training(stop, args=None, runs=None, config=None, sim=False, hours=0.0, episodes=0, fresh=False, seed=None):
    """Train until `stop` is set. The panel calls this on a background thread; `python train.py --now` calls it directly."""
    if args is None:
        root = os.path.dirname(os.path.abspath(__file__))
        args = argparse.Namespace(
            config=config or os.path.join(root, "config.json"),
            runs=runs or os.path.join(root, "runs"),
            calib_dir=os.path.join(root, "calibration"),
            sim=sim, hours=hours, episodes=episodes, fresh=fresh, seed=seed,
            stage=None, no_curriculum=False, map=None, now=True,
            distributed=False, standalone=False,
        )
    winutil.enable_dpi_awareness()
    base = load_config(args.config)
    presence = livefeed.Presence(args.runs)
    presence.start("starting")
    guard = None
    try:
        if not args.sim:
            # BTD6 ignores the bot while another window is in front of it. The guard puts the game back in front
            # once another window has held the foreground for 10 s. The panel titled "BTD6 trainer" is left alone.
            # "focus_guard_secs" in config.json changes the wait; 0 switches it off.
            guard = winutil.FocusGuard(float(base.get("focus_guard_secs", 10)), logging.getLogger("train")).start()
        return _train_main(args, base, stop, presence)
    finally:
        presence.stop()
        if guard is not None:
            guard.stop()


def _train_main(args, base, stop, presence):
    presence.set_phase("training")
    deadline = time.time() + args.hours * 3600 if args.hours else 0
    if _distributed_requested(args, base):
        # One map, the server's hero. The medal campaign stays a standalone job.
        return train_session(args, base, stop, deadline, None)["code"]
    if (base.get("campaign") or {}).get("enabled") and not args.no_curriculum and not args.sim and not args.stage:
        return campaign_main(args, base, stop, deadline)
    stages = [] if args.no_curriculum else (base.get("stages") or [])
    for st in stages:
        st.setdefault("run_name", st["id"])
    if not stages:
        return train_session(args, base, stop, deadline, None)["code"]

    medals_path = os.path.join(os.path.dirname(os.path.abspath(args.config)), MEDALS_FILE)
    done = load_medals(medals_path, stages, args.runs)
    just_won = False
    while not stop.is_set():
        todo = [st for st in stages if st["id"] not in done]
        if args.stage:
            todo = [st for st in stages if st["id"] == args.stage]
        if not todo:
            logging.getLogger("train").info("GOAL COMPLETE - all medals in the list are won: %s", ", ".join(done))
            if just_won:
                with open(os.path.join(os.path.dirname(medals_path), "MEDALS.md"), "a", encoding="utf-8") as f:
                    f.write("- %s  ALL MEDALS WON (%s) - goal complete, the bot stopped itself\n"
                            % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(done)))
                try:
                    import winsound
                    for _ in range(3):
                        winsound.Beep(1000, 300)
                        time.sleep(0.15)
                except Exception:
                    pass
            return 0
        st = todo[0]
        cfg = stage_config(base, st)
        out = train_session(args, cfg, stop, deadline, st, completed=list(done))
        if out["code"]:
            return out["code"]
        if out["won"]:
            if st["id"] not in done:
                done.append(st["id"])
            save_medals(medals_path, done)
            with open(os.path.join(os.path.dirname(medals_path), "MEDALS.md"), "a", encoding="utf-8") as f:
                f.write("- %s  MEDAL WON: %s (run folder runs/%s)\n"
                        % (time.strftime("%Y-%m-%d %H:%M:%S"), st.get("name", st["id"]), cfg["run_name"]))
            args.stage = None
            just_won = True
            continue                      # straight on to the next medal
        break                             # stopped / limit / gave up
    return 0


def register_stop_keys(cfg, stop, log):
    # The panel can start a new session in the same process. The hotkey always signals the session
    # that is running now, not the one that first registered it.
    register_stop_keys._stop = stop
    if getattr(register_stop_keys, "_done", False):
        return
    register_stop_keys._done = True
    try:
        import keyboard
        combos = cfg.get("stop_keys") or ["ctrl+alt+f10", "f10"]

        def fire(c):
            log.info("%s pressed - stopping after this action...", c)
            register_stop_keys._stop.set()

        for combo in combos:
            keyboard.add_hotkey(combo, lambda c=combo: fire(c))
        log.info("STOP KEYS: %s (stops after the current action; progress is saved)",
                 " or ".join(k.upper() for k in combos))
    except Exception as e:
        log.warning("stop hotkeys unavailable (%s) - use the mouse-to-top-left-corner failsafe or Ctrl+C", e)


def _apply_explore(agent, cmd):
    for key in ("eps_start", "eps_end"):
        if cmd.get(key) is not None:
            agent.cfg[key] = float(cmd[key])
    for key in ("eps_hold_episodes", "eps_decay_episodes"):
        if cmd.get(key) is not None:
            agent.cfg[key] = int(cmd[key])


def _load_foundation(agent, env, cfg, run_dir, model_path, replay_path, runs_dir, log):
    """Replace the in-memory network if a reseed flag is waiting. Returns True when it did."""
    kept = brains.consume_reseed(run_dir, model_path, replay_path, env.model, runs_dir, log)
    if kept is None:
        return False
    agent.load(model_path, None)
    agent.replay = Replay(cfg["agent"]["replay_size"], env.obs_dim, env.n_actions)
    agent.episodes = kept
    agent.eps_origin = kept
    if getattr(env.model, "slot_pick", False):
        agent.slot_block = (env.model.SLOT0, env.model.T, env.model.n_slots)
    agent.save(model_path, replay_path)
    log.info("this map is learning from the foundation again (exploration held high; %d games already on this map)", kept)
    return True


def apply_panel_commands(feed, agent, env, cfg, args, run_dir, model_path, replay_path, log, stop, between_games=False):
    """Buttons from the control panel. Reseed waits until a game is over so it never swaps brains mid-round."""
    for cmd in feed.drain():
        op = cmd.get("op")
        if op == "set_default":
            name = str(cmd.get("run") or "").strip()
            brains.set_default(args.runs, name)
            feed.meta["default"] = name
            log.info("default algorithm set to %s", name or "(none)")
        elif op == "explore":
            brains.write_settings(args.runs, cmd)
            _apply_explore(agent, cmd)
            log.info("exploration schedule: hold %s games, then %s games down to %.0f%%",
                     agent.cfg.get("eps_hold_episodes"), agent.cfg.get("eps_decay_episodes"),
                     100 * float(agent.cfg.get("eps_end", 0)))
        elif op == "restart_explore":
            agent.eps_origin = int(agent.episodes)
            log.info("exploration held at the start rate again from episode %d", agent.episodes)
        elif op == "reseed":
            if getattr(agent, "distributed", False):
                log.info("reseed ignored: the server owns this brain")
                continue
            src = str(cmd.get("run") or brains.get_default(args.runs) or "").strip()
            if not src:
                log.warning("reseed skipped: set a default algorithm first")
            else:
                with open(os.path.join(run_dir, "reseed.flag"), "w", encoding="utf-8") as f:
                    f.write(src)
                if not between_games:
                    log.info("foundation %s will replace this map's brain after the current game", src)
        elif op == "stop":
            log.info("stop requested from the control panel - stopping after the current action")
            stop.set()
    if between_games and os.path.isfile(os.path.join(run_dir, "reseed.flag")):
        try:
            _load_foundation(agent, env, cfg, run_dir, model_path, replay_path, args.runs, log)
        except Exception as exc:
            log.error("could not load the foundation (%s)", exc)


def _apply_reward(root, log=None):
    """Point values from shared_settings.json ("reward_points", e.g. {"round": 1.2, "win": 60}) for the games that start now. Takes
    effect every game; nothing needs a restart. Missing names go back to the numbers written in btd6ai/scoring.py."""
    from btd6ai import scoring
    from btd6ai.config import shared_settings
    before = scoring.current()
    now = scoring.configure(shared_settings(root).get("reward_points"))
    if log is not None and now != before:
        log.info("Reward values changed from the shared settings: %s",
                 ", ".join("%s %g" % (k, v) for k, v in sorted(now.items()) if before.get(k) != v))
    return now


def _shared_setup(cfg, agent, run_dir, root, log):
    """Shared folder + shared experience for this run. Returns (syncer, pool); either is None when it is not set up.
    Nothing here may stop a game from being played: every problem is logged and the bot carries on alone."""
    syncer = pool = None
    try:
        from btd6ai import sync as syncmod, pool as poolmod, mapswitch
        syncer = syncmod.from_config(root, cfg)
        if syncer is None:
            return None, None
        rep = syncer.run()
        log.info(syncer.summary(rep))
        slug, mode_id = mapswitch.current(cfg)
        why = []
        pool = poolmod.from_config(cfg, agent, run_dir, slug, mode_id, root, why) if slug else None
        if pool is None:
            log.info("Not sharing experience: %s", why[0] if why else "this run is not a campaign map")
        else:
            log.info("Sharing experience under code %s (%s)", pool.fp, pool.summary())
            _pool_pull(pool, agent, log)
    except Exception as exc:
        log.warning("Shared folder is not working (%s: %s) - playing on alone", type(exc).__name__, exc)
    return syncer, pool


def _pool_pull(pool, agent, log):
    got = pool.import_new(agent)
    if got["games"]:
        log.info("Learned from %d game(s) played on the other PC (%d steps added to the replay, %d samples now)",
                 got["games"], got["transitions"], agent.replay.n)
    return got


def _shared_tick(syncer, pool, agent, root, log, notes=None):
    """Between games: the reward values, new files from the other PC, new experience from the other PC."""
    try:
        _apply_reward(root, log)
        if syncer is not None:
            rep = syncer.maybe_run(float((syncer_interval(syncer))))
            if rep is not None and (rep["pulled"] or rep["merged"] or rep["conflicts"] or rep["errors"]):
                msg = syncer.summary(rep)
                log.info(msg)
                if notes is not None:
                    notes.add(msg)
        if pool is not None:
            _pool_pull(pool, agent, log)
    except Exception as exc:
        log.warning("Shared folder step failed (%s: %s)", type(exc).__name__, exc)


def _read_last_report(syncer):
    try:
        with open(syncer.local + os.sep + "last_report.json", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def syncer_interval(syncer):
    return getattr(syncer, "interval_s", 120.0)


def train_session(args, cfg, stop, deadline, stage, completed=()):
    """Train one run folder (one mode) until it wins (curriculum only), the limit is hit, or something stops it.
    Returns {"code": exit code, "won": bool}."""
    run_name = cfg["run_name"] + ("_sim" if args.sim else "")
    distributed = _distributed_requested(args, cfg)
    cfg.setdefault("game", {})["fast_forward_mod"] = _fast_forward_mod_requested(args, cfg)
    cfg.setdefault("game", {})["auto_ability_mod"] = _auto_ability_mod_requested(args, cfg)
    flag = _map_switched_flag(args.runs)
    if os.path.isfile(flag):
        cfg["game"]["map_switched"] = True
        try:
            os.remove(flag)
        except OSError:
            pass
    if distributed:
        from btd6ai.dist.paths import local_dir, safe_id
        map_id = safe_id((cfg.get("distributed") or {}).get("map_id") or "skull_tweak", "map id")
        run_dir = local_dir(args.runs, map_id)
    else:
        run_dir = os.path.join(args.runs, run_name)
    os.makedirs(run_dir, exist_ok=True)

    setup_logging(run_dir)
    npc = cfg.get("notepad") or {}
    savingnote.NOTE.configure(os.path.join(os.path.dirname(os.path.abspath(__file__)), npc.get("file", "saving_for.txt")),
                              bool(npc.get("enabled", True)) and not args.sim)
    log = logging.getLogger("train")
    if savingnote.NOTE.path and not args.sim:
        savingnote.NOTE.say("Starting up...")                  # makes sure the file exists before the trainer window reads it
        closed = savingnote.close_windows()
        if closed:
            log.info("closed %d leftover saving-note window(s); the note stays in the trainer window", closed)
        winutil.focus_window()                                  # hand the keyboard back to the game

    if not distributed:
        _apply_reward(os.path.dirname(os.path.abspath(__file__)), log)
    try:                                   # is this map on the shared spot numbering on this PC, and which spots are off here?
        from btd6ai import screenmap
        if screenmap.apply_shared_state(cfg, os.path.dirname(os.path.abspath(__file__))) and cfg.get("slot_off"):
            log.info("Shared spots: switched off on this screen: %s", ", ".join(str(i) for i in cfg["slot_off"]))
    except Exception as exc:               # noqa: BLE001
        log.warning("Could not read the shared spot state (%s)", exc)
    brains.apply_settings(cfg, args.runs)
    from btd6ai.heroes import apply_hero, reconcile_trained_hero
    apply_hero(cfg, brains.read_settings(args.runs))
    session = None
    if distributed:
        from btd6ai.dist.session import DistSession
        session = DistSession(args, cfg, stop, log, run_dir)
        session.bootstrap()
        session.adopt_published_layout(cfg)
        session.apply_profile(cfg)
        log.info("Distributed mode (%s). This PC will not train or overwrite a local brain. %s",
                 session.connection, session.block_reason or "server cache is the brain")
    rng = np.random.default_rng(args.seed)
    model_path = os.path.join(run_dir, "model.npz")
    warm = False
    if not distributed and not os.path.exists(model_path) and not args.fresh and not cfg.get("seed_from"):
        dflt = brains.get_default(args.runs)
        src = os.path.join(args.runs, dflt) if dflt else ""
        if dflt and dflt != run_name and os.path.isfile(os.path.join(src, "model.npz")):
            warm = seed_run_from(src, run_dir, log, len(cfg["towers"]), fresh_slots=not cfg.get("shared_slots"))   # shared spot numbers: the per-spot knowledge still applies
            if warm:
                cfg["seed_from"] = dflt
                log.info("No brain for this map yet. Foundation copied from runs/%s (the default algorithm). "
                         "This map keeps its own network from here on.", dflt)
    if not distributed and cfg.get("seed_from") and not os.path.exists(model_path) and not args.fresh:
        warm = seed_run_from(os.path.join(args.runs, cfg["seed_from"] + ("_sim" if args.sim else "")), run_dir, log,
                             len(cfg["towers"]), fresh_slots=bool(cfg.get("seed_fresh_slots")))
        if warm:
            log.info("Warm start: weights + knowledge copied from runs/%s", cfg["seed_from"])
    if distributed:
        kpath = session.cache.knowledge_path()
        knowledge = Knowledge(kpath if os.path.exists(kpath) else None)
        # Observations this game makes are not written back over the server's knowledge file.
        knowledge.path = os.path.join(run_dir, "working_knowledge.json")
    else:
        knowledge = Knowledge(os.path.join(run_dir, "knowledge.json"))
        if args.fresh:
            knowledge = Knowledge(None)
            knowledge.path = os.path.join(run_dir, "knowledge.json")
    try:
        env = build_env(args, cfg, knowledge, rng, stop)
    except (GameStateError, RuntimeError, ImportError) as e:
        log.error("Cannot start: %s", e)
        if session is not None:
            session.close()
        return {"code": 2, "won": False}
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    if getattr(env.model, "slot_pick", False):
        agent.slot_block = (env.model.SLOT0, env.model.T, env.model.n_slots)

    agent.attach_visits(knowledge)
    env.visits = agent.visits
    replay_path = os.path.join(run_dir, "replay.npz")
    csv_path = os.path.join(run_dir, "episodes.csv")
    reseeded = None if distributed else brains.consume_reseed(run_dir, model_path, replay_path, env.model, args.runs, log)
    if not distributed and os.path.exists(model_path) and not args.fresh:
        try:
            expanded = False
            with np.load(model_path) as zf:
                old_obs = zf["net0"].shape[0]
                old_out = zf["net2"].shape[1]
            T_cfg = len(cfg["towers"])
            if (old_obs < 7 + 5 * T_cfg or old_out < 2 + 4 * T_cfg) and (old_obs - 7) % 5 == 0:
                # tower types (or the MERGE action) were added since this brain was saved: widen the network
                T_old, T_new = expand_brain(model_path, model_path, T_cfg)
                log.info("Saved brain widened for the new tower types: %d -> %d (replay buffer dropped - old sizes)",
                         T_old, T_new)
                expanded = True
            if env.model.n_target and old_obs == 7 + 5 * T_cfg and old_out == 2 + 4 * T_cfg:
                for keep in (model_path, replay_path):            # one-off backups of the brain as it was before the new actions
                    if os.path.exists(keep) and not os.path.exists(keep + ".before_targets"):
                        shutil.copy2(keep, keep + ".before_targets")
            if env.model.n_target and widen_for_targets(model_path, model_path, T_cfg):
                # the targeting actions were added since this brain was saved: widen it (and the replay buffer) to match
                log.info("Saved brain widened for the targeting actions (%d new actions, %d new inputs)", T_cfg, T_cfg)
                if not expanded and os.path.exists(replay_path) and widen_replay_for_targets(replay_path, replay_path, T_cfg):
                    log.info("Replay buffer widened to match - old samples kept")
            if env.model.slot_pick:
                # the slot actions ('buy tower t on slot s'): a brain saved without them - or with another map's - gets this map's
                # block, every pair starting as its tower's own 'buy' value plus a small prior from the spot records
                mdl = env.model
                if os.path.exists(model_path) and not os.path.exists(model_path + ".before_slots"):
                    shutil.copy2(model_path, model_path + ".before_slots")        # one-off backup of the brain as it was
                    if os.path.exists(replay_path):
                        shutil.copy2(replay_path, replay_path + ".before_slots")
                if widen_for_slots(model_path, model_path, mdl.T, mdl.n_slots, mdl.SLOT0, None):
                    log.info("Saved brain widened for the slot actions (%d tower types x %d slots = %d new actions)",
                             mdl.T, mdl.n_slots, mdl.T * mdl.n_slots)
                    if not expanded and os.path.exists(replay_path) and widen_replay_for_slots(replay_path, replay_path,
                                                                                               mdl.SLOT0, mdl.n_actions):
                        log.info("Replay buffer widened to match - old samples kept")
                elif not expanded and os.path.exists(replay_path) and widen_replay_for_slots(replay_path, replay_path,
                                                                                            mdl.SLOT0, mdl.n_actions):
                    log.info("Replay buffer fitted to this map's slot actions")
                agent.slot_block = (mdl.SLOT0, mdl.T, mdl.n_slots)
            base_obs = 7 + 5 * env.model.T + env.model.n_target
            n_threat = env.model.n_threat
            with np.load(model_path) as zf:
                cur_obs = int(zf["net0"].shape[0])
            if cur_obs == base_obs:
                if not os.path.exists(model_path + ".before_threats"):
                    shutil.copy2(model_path, model_path + ".before_threats")
                    if os.path.exists(replay_path):
                        shutil.copy2(replay_path, replay_path + ".before_threats")
                if widen_for_threats(model_path, model_path, n_threat):
                    log.info("Saved brain widened for the round's bloon types (%d new inputs). Old weights kept.",
                             n_threat)
            if not expanded and os.path.exists(replay_path) and widen_replay_for_threats(
                    replay_path, replay_path, n_threat, base_obs):
                log.info("Replay buffer widened for the round's bloon types - old samples kept")
            with np.load(model_path) as zf:
                grown = int(zf["net0"].shape[0])
            extra = int(env.obs_dim) - grown
            if extra > 0 and widen_for_threats(model_path, model_path, extra):
                log.info("Saved brain widened for the per-tower board (%d new inputs). Old weights kept.", extra)
                if not expanded and os.path.exists(replay_path) and widen_replay_for_threats(
                        replay_path, replay_path, extra, grown):
                    log.info("Replay buffer widened for the per-tower board - old samples kept")
            agent.load(model_path, None if expanded or reseeded is not None else replay_path)
            if reseeded is not None:
                # A map that is only now being founded has not played its own games, even if the copied file says so.
                agent.episodes = 0 if warm else reseeded
                agent.eps_origin = agent.episodes
                agent.replay = Replay(cfg["agent"]["replay_size"], env.obs_dim, env.n_actions)
                agent.save(model_path, replay_path)
            elif warm:
                # The copied file still says how many games the OTHER map played. This map has played none,
                # and its exploration schedule starts over. Write that down now so a restart cannot resume the source count.
                agent.episodes = 0
                agent.eps_origin = 0
                agent.replay = Replay(cfg["agent"]["replay_size"], env.obs_dim, env.n_actions)
                agent.save(model_path, replay_path)
            log.info("%s: %d episodes, %d replay samples, %d updates",
                     "Warm-started brain" if warm else "Resumed brain", agent.episodes, agent.replay.n, agent.updates)
        except Exception as e:  # shape mismatch after editing the tower list, etc.
            log.error("Could not load the saved brain (%s). Use a new run_name in config.json or pass --fresh.", e)
            return {"code": 2, "won": False}
    if distributed:
        agent.distributed = True
        session.attach(agent, env)
        game = getattr(env, "game", None)
        if game is not None:
            game.command_pump = lambda: session.pump(env, agent)
            game.hold_check = session.automation_held
    else:
        reconcile_trained_hero(agent, env.model, knowledge, log)
    if args.fresh and os.path.exists(csv_path):
        os.replace(csv_path, csv_path + ".old")

    history = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            history = [int(float(r["rounds_done"])) for r in csv.DictReader(f)]
    new_csv = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    if new_csv:
        writer.writeheader()

    if not args.sim:
        register_stop_keys(cfg, stop, log)
        winutil.keep_awake(True)

    log.info("Run '%s' | %d actions | %d slots | obs dim %d | %s", run_name, env.n_actions,
             env.model.n_slots, env.obs_dim, "SIMULATOR" if args.sim else "REAL GAME")
    feed = livefeed.LiveFeed(args.runs, run_name, os.path.join(run_dir, "train.log"))
    env.feed = feed
    agent.before_update = feed.note_net_update
    feed.meta["label"] = cfg["game"].get("label", run_name)
    feed.meta["default"] = brains.get_default(args.runs) or ""
    env.ui_poll = lambda: apply_panel_commands(
        feed, agent, env, cfg, args, run_dir, model_path, replay_path, log, stop, between_games=False)
    log.info("Control panel is this window (Start / Stop)  |  default algorithm: %s  |  exploration %.0f%% (holds for %d games, then %d games down to %.0f%%)",
             feed.meta["default"] or "not set", 100 * agent.epsilon(),
             int(agent.cfg.get("eps_hold_episodes", 0)), int(agent.cfg.get("eps_decay_episodes", 0)),
             100 * float(agent.cfg.get("eps_end", 0)))
    notes = Notes(os.path.join(run_dir, "NOTES.md"))
    notes.head("session start (%s) - %s" % ("SIMULATOR" if args.sim else "real game",
                                            cfg["game"].get("label", "map/mode not labelled")))
    if stage is not None:
        notes.add("MEDAL STAGE: %s%s | medals already won: %s" % (cfg.get("stage_name", cfg.get("stage_id")),
                  " (warm-started from runs/%s)" % cfg["seed_from"] if warm else "", ", ".join(completed) or "none"))
    notes.add("limit: %s | brain: %d episodes so far, %d replay samples | actions %d, slots %d"
              % (("%.2f h" % args.hours) if args.hours else "none", agent.episodes, agent.replay.n,
                 env.n_actions, env.model.n_slots))
    notes.add("How to read this: 'ep' lines = finished games; 'ERROR' lines = bot lost track (screenshots in "
              "debug/error_*/full.png); the last line says why it stopped. Full detail is in train.log / episodes.csv.")
    root = os.path.dirname(os.path.abspath(__file__))
    # the simulator never touches a shared folder, unless a test asks for it (it would otherwise mix fake games into the real pile)
    if distributed:
        syncer, pool = None, None
        log.info("Distributed mode: shared-folder import, export and the experience pool are off.")
    else:
        syncer, pool = ((None, None) if args.sim and not os.environ.get("BTD6_SIM_SHARED") else
                        _shared_setup(cfg, agent, run_dir, root, log))
    if syncer is not None:
        syncer.interval_s = float((cfg.get("sync") or {}).get("interval_s", 120))
        rep0 = (_read_last_report(syncer) or {})
        if rep0.get("restart_needed"):
            notes.add("Shared folder: new code arrived from the other PC. Stop and start the trainer to use it.")
    t_start = time.time()
    done_eps = 0
    errors = 0
    total_errors = 0
    wins = 0
    stage_won = False
    gave_up = False
    budget_hit = False
    rescan = []
    stop_reason = "finished"
    try:
        while not stop.is_set():
            apply_panel_commands(feed, agent, env, cfg, args, run_dir, model_path, replay_path, log, stop,
                                 between_games=True)
            try:
                from btd6ai import troubleshoot
                troubleshoot.collect(args.runs, env=env, session=session)
            except Exception:
                pass
            if stop.is_set():
                stop_reason = "stopped from the control panel"
                break
            if not distributed:
                _shared_tick(syncer, pool, agent, root, log, notes)
            if session is not None:
                session.poll(env, agent)
                if session.layout_mismatch(env):
                    session.adopt_published_layout(cfg)
                    session.apply_profile(cfg)
                    env.model = BuildModel(cfg, knowledge, rng)
                    env.n_actions = env.model.n_actions
                    env.obs_dim = env.model.obs_dim
                    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
                    agent.distributed = True
                    agent.attach_visits(knowledge)
                    env.visits = agent.visits
                    if getattr(env.model, "slot_pick", False):
                        agent.slot_block = (env.model.SLOT0, env.model.T, env.model.n_slots)
                    log.info("Rebuilt the brain for %d published slots and %d actions.",
                             env.model.n_slots, env.n_actions)
                    session.attach(agent, env)
                if session.killed:
                    message = session.activity_text()
                    if session.hud.get("task") != message:
                        log.info("%s", message)
                    session.hud["task"] = message
                    session.publish_status()
                    if stop.wait(0.5):
                        break
                    continue
                if session.paused:
                    session.hud["task"] = session.activity_text() or "paused"
                    session.publish_status()
                    if stop.wait(0.5):
                        break
                    continue
                try:
                    session.full_sync()
                    session.attach(agent, env)
                except Exception as exc:
                    log.warning("sync before the game failed (%s)", exc)
                if not session.ready_for_game():
                    session.hud["task"] = session.block_reason or "waiting for a server model"
                    session.publish_status()
                    log.info("Not starting a game: %s", session.hud["task"])
                    if stop.wait(2.0):
                        break
                    try:
                        session.full_sync()
                        session.attach(agent, env)
                    except Exception as exc:
                        log.warning("still waiting for the server (%s)", exc)
                    continue
                if not session.in_game and not session.begin_game(env, agent):
                    if stop.wait(1.0):
                        break
                    continue
            if deadline and time.time() > deadline:
                log.info("Time limit reached.")
                stop_reason = "time limit reached (%.2f h)" % args.hours
                break
            if args.episodes and done_eps >= args.episodes:
                stop_reason = "episode limit reached"
                break
            if cfg.get("budget_total_episodes") and agent.episodes >= cfg["budget_total_episodes"]:
                stop_reason = "episode budget for this pass used up (%d)" % cfg["budget_total_episodes"]
                budget_hit = True
                break
            t0 = time.time()
            try:
                if not args.sim and not distributed:
                    from btd6ai.slotscan import ensure_zone_scan
                    ensure_zone_scan(env, stop)
                res = run_episode(env, agent, cfg, stop, verbose=not args.sim, session=session)
                errors = 0
            except AutomationHeld:
                log.info("Server hold arrived during an action. Placement stopped.")
                continue
            except UserStop:
                stop_reason = "stopped by user (F10)"
                savingnote.NOTE.say("Bot stopped.")
                try:
                    agent.flush()
                except Exception:
                    pass
                _learn_from_stopped_game(env, agent, cfg, log)
                if session is not None and session.in_game:
                    session.finish(env, agent, "abort")
                break
            except GameStateError as e:
                agent.flush()
                cash_only = "money counter" in str(e)
                if cash_only and not args.sim:
                    log.warning("cash counter failed (%s) - keeping the session and carrying on with the last balance $%s",
                                e, getattr(env, "money", "?"))
                    try:
                        env.cash_unreadable = True
                        if getattr(env, "game", None) is not None:
                            env.game.cash_unreadable = True
                    except Exception:
                        pass
                    try:
                        if env.game.state() == "idle":
                            log.warning("money still unreadable in the build phase - starting the round so income comes in")
                            env.game.press_start()
                    except Exception as ex:
                        log.warning("could not start the round blindly: %r", ex)
                    if stop.wait(1.0):
                        stop_reason = "stopped by user (F10)"
                        break
                    continue
                if session is not None and session.in_game:
                    session.finish(env, agent, "tracking_loss")
                errors += 1
                total_errors += 1
                log.error("Lost track of the game (%d/%d): %s", errors, MAX_ERRORS_IN_A_ROW, e)
                shot = ""
                if not args.sim and total_errors <= 30:
                    shot = os.path.join(run_dir, "debug", "error_%02d" % total_errors)
                    try:
                        env.game.dump_debug(shot)
                    except Exception as ex:   # never let a screenshot failure kill the run
                        shot = "(screenshot failed: %s)" % ex
                notes.add("ERROR %d/%d (round %s, money %s): %s  [screenshot: %s]"
                          % (errors, MAX_ERRORS_IN_A_ROW, getattr(env, "rounds_done", "?"),
                             getattr(env, "money", "?"), e, shot))
                if not args.sim and errors == 2 and "money counter" in str(e):
                    # Cash that stays unreadable in the build phase can never change by itself: the build phase pays nothing, so
                    # six retries just wait for the quit (live: '$1' after a $920 buy, four idle minutes, then the trainer gave
                    # up). Start the round once - income makes the counter readable again - like the 5-minute failsafe would.
                    try:
                        if env.game.state() == "idle":
                            log.warning("money still unreadable in the build phase - starting the round so income comes in")
                            env.game.press_start()
                    except Exception as ex:      # best effort: never let this break the retry loop
                        log.warning("could not start the round blindly: %r", ex)
                if errors >= MAX_ERRORS_IN_A_ROW:
                    log.error("Giving up so the bot doesn't click around blindly. "
                              "Run diagnose.py, fix the calibration, then restart train.py (progress is saved).")
                    stop_reason = "GAVE UP after %d errors in a row (last: %s)" % (errors, e)
                    gave_up = True
                    break
                # wait before retrying; the game may be mid-animation or loading
                for _ in range(5 * (30 if errors < 3 else 60)):
                    if stop.is_set():
                        break
                    time.sleep(0.2)
                if stop.is_set():
                    stop_reason = "stopped by user (F10)"
                    break
                continue
            except Exception as e:
                if type(e).__name__ == "FailSafeException":
                    log.info("Mouse failsafe triggered - stopping.")
                    stop_reason = "mouse failsafe (cursor hit the top-left corner)"
                    break
                stop_reason = "CRASH: %s: %s" % (type(e).__name__, e)
                if session is not None and session.in_game:
                    try:
                        agent.flush()
                        session.finish(env, agent, "crash")
                    except Exception:
                        pass
                raise

            agent.episodes += 1
            done_eps += 1
            history.append(res["rounds_done"])
            avg10 = float(np.mean(history[-10:]))
            row = {"episode": agent.episodes, "wallclock": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "seconds": round(time.time() - t0, 1), "steps": res["steps"],
                   "rounds_done": res["rounds_done"], "status": res["status"], "ret": round(res["ret"], 2),
                   "lives": res["lives"], "eps": round(res["eps"], 3),
                   "loss": round(float(np.mean(res["losses"])), 4) if res["losses"] else "",
                   "place_ok": env.stats["place_ok"], "place_fail": env.stats["place_fail"],
                   "upg_ok": env.stats["upg_ok"], "upg_fail": env.stats["upg_fail"],
                   "towers": env.model.describe()}
            writer.writerow(row)
            csv_file.flush()
            agent.flush_visits()
            if session is not None:
                outcome = res["status"] if res["status"] in ("victory", "defeat") else "timeout"
                session.finish(env, agent, outcome, {"rounds_done": res["rounds_done"], "ret": res["ret"]})
                log.info("Uploaded game evidence. Weights were not saved on this PC.")
            try:
                from btd6ai import troubleshoot
                extra = None if session is not None else {"game_finished": True}
                troubleshoot.collect(args.runs, env=env, session=session, extra=extra)
            except Exception:
                pass
            else:
                agent.save(model_path, replay_path)
                knowledge.save()
            if pool is not None:
                try:
                    out = pool.export_game(agent, {"episode": int(agent.episodes), "rounds": int(res["rounds_done"]),
                                                   "status": res["status"], "ret": round(float(res["ret"]), 2)})
                    if out:
                        log.info("Shared this game's experience (%d steps) with the other PC", int(agent._ep_steps))
                except Exception as exc:
                    log.warning("Could not share this game's experience: %s", exc)
            feed.note_net_update(max(0, int(agent.updates) - 1))
            try:
                from btd6ai.rewardlog import learned_summary
                feed.meta["last_score"] = getattr(env, "score_text", "") or ""
                feed.meta["learned"] = learned_summary(knowledge)
            except Exception:
                feed.meta["last_score"] = getattr(env, "score_text", "") or ""
            feed.meta.update(best=int(max(history)) if history else 0, avg10=round(float(avg10), 1), wins=wins,
                             recent=[int(x) for x in history[-12:]], loss=row["loss"],
                             default=brains.get_default(args.runs) or "",
                             last_score=feed.meta.get("last_score") or "",
                             learned=feed.meta.get("learned") or "")
            feed.note_status(env, agent, "between games")
            log.info("ep %4d | rounds %3d (avg10 %.1f, best %d) | %-9s | %4d steps | %5.0fs | eps %.2f | place %d/%d upg %d/%d",
                     agent.episodes, res["rounds_done"], avg10, max(history), res["status"], res["steps"],
                     time.time() - t0, res["eps"], env.stats["place_ok"],
                     env.stats["place_ok"] + env.stats["place_fail"], env.stats["upg_ok"],
                     env.stats["upg_ok"] + env.stats["upg_fail"])
            if knowledge.disabled:
                log.warning("Disabled tower types: %s", knowledge.disabled)
            if res["status"] == "victory":
                wins += 1
            if res.get("lost_to"):
                log.info("lost on round %s to %s", res.get("death_round"), ", ".join(res["lost_to"]))
                notes.add("   lost on round %s to %s" % (res.get("death_round"), ", ".join(res["lost_to"])))
            if res.get("pops"):
                log.info(res["pops"])
            # After the weights are written. The stats channel replaces its message from this file,
            # and also from the log line above, so a game end and a weight save both refresh it.
            try:
                from btd6ai.rewardlog import publish_text, with_weight_note
                body = getattr(env, "score_text", "") or ""
                shown = body if body else "No finished game yet."
                if publish_text(args.runs, with_weight_note(shown, model_path)):
                    log.info("reward update written")
                else:
                    log.warning("could not write the reward update")
            except Exception as exc:
                log.warning("could not write the reward update: %s", exc)
            notes.add("ep %d: %s after %d/%d rounds, lives %s, %.0fs, %d steps | avg10 %.1f, best %d, wins %d | "
                      "place %d/%d upg %d/%d | %s"
                      % (agent.episodes, res["status"].upper(), res["rounds_done"], cfg["game"]["max_round"],
                         res["lives"], time.time() - t0, res["steps"], avg10, max(history), wins,
                         env.stats["place_ok"], env.stats["place_ok"] + env.stats["place_fail"],
                         env.stats["upg_ok"], env.stats["upg_ok"] + env.stats["upg_fail"], env.model.describe()))
            if res.get("pops"):
                notes.add("   " + res["pops"])
            if knowledge.disabled:
                notes.add("disabled tower types so far: %s" % (knowledge.disabled,))
            if stage is not None and res["status"] == "victory":
                stage_won = True
                stop_reason = "MEDAL WON - %s (first victory)" % cfg.get("stage_name", cfg.get("stage_id"))
                log.info("*** %s ***", stop_reason)
                break
            if res["status"] == "victory" and stage is None and cfg.get("stop_on_win", bool(cfg["game"].get("test"))):
                # Test mode: the way back into a game after a win (home menu -> Play -> map -> Hard -> Standard) may not open the
                # game that was being played, so the bot stops on the win and the next game is set up by hand.
                stop_reason = "VICTORY - stopped on the win so the next game can be set up by hand (stop_on_win)"
                log.info("*** %s ***", stop_reason)
                notes.add("   VICTORY: the bot stopped here and left the game on its victory screen")
                break
            if stage is not None and cfg.get("tower_rescan", True) and not args.sim:
                # a tower type was refused somewhere and has no scan of its own on this map: end the session here, between
                # games, so the campaign can test its real ghost in a Sandbox game and then come back to this stage
                rescan = env.model.rescan_wanted(cfg.get("tower_scanned") or [])
                if rescan:
                    stop_reason = "tower scan due: %s" % ", ".join(rescan)
                    log.info("%s - going to a Sandbox game to test where they fit", stop_reason)
                    break
    except KeyboardInterrupt:
        log.info("Ctrl+C")
        stop_reason = "Ctrl+C"
    finally:
        agent.flush_visits()
        if session is None:
            agent.save(model_path, replay_path)
            knowledge.save()
        else:
            session.close()
        csv_file.close()
        if not args.sim:
            winutil.keep_awake(False)
        log.info("Saved. %d episodes this session, %d total.", done_eps, agent.episodes)
        if stop.is_set() and stop_reason == "finished":
            stop_reason = "stopped by user (F10)"
        notes.add("STOPPED - %s. This session: %d episodes, %d wins, %d errors, %.0f min. Brain saved (%d episodes total)."
                  % (stop_reason, done_eps, wins, total_errors, (time.time() - t_start) / 60, agent.episodes))
    return {"code": 0, "won": stage_won, "gave_up": gave_up, "budget": budget_hit, "reason": stop_reason,
            "user_stop": stop.is_set(), "episodes": done_eps, "rescan": rescan}


# ---- the medal campaign: every Beginner map x every mode ----------------------------------------------------------
def campaign_main(args, base, stop, deadline):
    """Work through the Beginner maps one at a time, medal by medal, with nobody at the keyboard. For each map: open it,
    read which modes are locked / already won / open from the game's own badges, play the next open mode until it is
    won (or its episode budget for this pass is used up), then re-read the map and go on. When a pass over all maps is
    done, budgets grow and the unfinished modes get another go. It stops by itself when every medal is held."""
    from btd6ai import campaign as C
    from btd6ai.game_io import Game

    root = os.path.dirname(os.path.abspath(args.config))
    os.makedirs(args.runs, exist_ok=True)
    cdir = os.path.join(args.runs, "_campaign")
    os.makedirs(cdir, exist_ok=True)
    setup_logging(cdir)
    log = logging.getLogger("train")
    diary = Notes(os.path.join(root, "CAMPAIGN.md"))
    state = C.CampaignState(os.path.join(root, "campaign.json"))
    maps_dir = os.path.join(root, "maps")
    register_stop_keys(base, stop, log)
    winutil.keep_awake(True)

    # medals the old Three Mines curriculum already won
    old = os.path.join(root, MEDALS_FILE)
    if os.path.exists(old):
        try:
            with open(old, encoding="utf-8") as f:
                olddone = set(json.load(f).get("done", []))
        except (OSError, ValueError):
            olddone = set()
        for oid, mid in (("halfcash", "hard_halfcash"), ("chimps", "hard_chimps")):
            if oid in olddone and C.stage_id("three_mines_round", mid) not in state.won:
                state.won[C.stage_id("three_mines_round", mid)] = "from medals.json"
        state.save()

    probe_cfg = copy.deepcopy(base)
    probe_cfg["slots"] = [[960, 540]]
    probe_cfg["safe_click"] = probe_cfg.get("safe_click") or [1437, 527]
    try:
        game = Game(probe_cfg, args.calib_dir, stop.is_set)
    except (GameStateError, RuntimeError) as e:
        log.error("Cannot start: %s", e)
        return 2
    nav = C.Navigator(game, log)
    maps = [m for m in C.MAPS if not args.map or m["slug"] == args.map]
    if not maps:
        log.error("no such map slug: %s (try one of: %s)", args.map, ", ".join(m["slug"] for m in C.MAPS))
        return 2
    diary._write("\n## %s  campaign start - %d maps, %d medals each, pass %d"
                 % (time.strftime("%Y-%m-%d %H:%M:%S"), len(maps), len(C.MODES), state.pass_no))
    log.info("CAMPAIGN: %d maps x %d modes. Stop: Ctrl+Alt+F10 (or fling the mouse to the top-left corner).",
             len(maps), len(C.MODES))

    unsupported_logged = set()
    idx = {m["slug"]: i for i, m in enumerate(maps)}
    parked = set()          # stages that failed to run twice in a row this session: skipped until the next restart
    stage_fails = {}
    crashes = 0             # stages that raised an unexpected error this session (the 6th one stops the campaign)
    trust_cache = bool((base.get("campaign") or {}).get("trust_cache", True))
    force_scan = False      # set after a pass that played nothing: re-read every map from the game once
    all_states = {slug: st for slug, st in state.census.items() if slug in idx}
    nav_failures = 0
    code = 0

    def note_states(m, states):
        """Remember a map's medal states; a map that now has all 14 medals is a black border and hands out the next tower."""
        all_states[m["slug"]] = states
        verdict = state.observe_map(m["slug"], states)
        if verdict == "owned":
            log.info("%s is already a black border (all 14 medals held before this run) - it does not unlock a tower",
                     m["name"])
        if verdict == "earned":
            n = state.black_gained()
            tower = C.EXTRA_LADDER[n - 1] if (n <= len(C.EXTRA_LADDER) and not C.EXTRAS_ALL_UNLOCKED) else None
            msg = "BLACK BORDER on %s (%d new)%s" % (m["name"], n, (" - new tower unlocked: %s" % tower) if tower
                                                   else " - every extra tower is already unlocked")
            log.info("*** %s ***", msg)
            diary.add(msg)
            try:
                import winsound
                for _ in range(2):
                    winsound.Beep(1200, 250)
                    time.sleep(0.1)
            except Exception:
                pass

    try:
        # census: read every map once, so the maps closest to a black border can be played first
        for m in maps:
            cached = all_states.get(m["slug"])
            # (a saved read whose Easy Standard is 'locked' is a bad read - a map the account can open never shows that - so
            # it is read again; Skull Tweak and The Cabin sat at 14 padlocks while they were open in the game)
            if (cached is not None and cached.get("easy_standard", "locked") != "locked") or stop.is_set():
                continue
            try:
                note_states(m, nav.scan_map(m))
                nav_failures = 0
            except (C.CampaignError, GameStateError) as e:
                nav_failures += 1
                log.error("%s: could not read the map (%s) [%d]", m["name"], e, nav_failures)
                if nav_failures >= 6:
                    raise
        while not stop.is_set():
            ran_stage = False
            order = sorted(maps, key=lambda mm: C.map_priority(mm["slug"], all_states.get(mm["slug"], {}), state,
                                                               idx[mm["slug"]]))
            log.info("map order this pass: %s", ", ".join(mm["slug"] for mm in order[:8]) + (" ..." if len(order) > 8 else ""))
            for m in order:
                if stop.is_set() or (deadline and time.time() > deadline):
                    break
                if m["slug"] in all_states and C.is_black_border(m["slug"], all_states[m["slug"]], state):
                    continue                              # all 14 medals held: nothing to do here
                plan = C.visit_plan(m["slug"], all_states.get(m["slug"]), state, args.runs, state.pass_no,
                                    trust_cache, force_scan, unsupported_logged)
                if plan == "skip":
                    continue                              # nothing playable there per the saved read: no menu trip
                if plan == "cached":
                    states = all_states[m["slug"]]        # resume straight from the saved read: no re-scan first
                    log.info("%s: playing from the saved medal read (no re-scan)", m["name"])
                else:
                    try:
                        states = nav.scan_map(m)
                        nav_failures = 0
                    except (C.CampaignError, GameStateError) as e:
                        nav_failures += 1
                        log.error("%s: could not read the map (%s) [%d]", m["name"], e, nav_failures)
                        if nav_failures >= 6:
                            raise
                        continue
                    note_states(m, states)
                    log.info("%s: %s", m["name"], " ".join("%s=%s" % (k.split("_", 1)[1], v) for k, v in states.items()))
                while not stop.is_set():
                    mode = C.pick_next_mode(m["slug"], states, state, args.runs, state.pass_no, unsupported_logged,
                                            skip=parked)
                    if mode is None:
                        break
                    ran_stage = True
                    try:
                        outcome = _campaign_stage(args, base, stop, deadline, game, nav, state, m, mode, maps_dir, diary,
                                                  all_states)
                    except Exception as e:
                        if isinstance(e, UserStop) or type(e).__name__ == "FailSafeException":
                            raise
                        # One stage blowing up (a brain that does not fit, a bad map file...) must not stop the whole campaign:
                        # a seeding error once left the bot idle for seven hours. Park the stage and go on with the next one.
                        sid_c = C.stage_id(m["slug"], mode["id"])
                        log.exception("%s crashed (%s: %s) - parked until the next restart, moving on", sid_c, type(e).__name__, e)
                        diary.add("%s crashed: %s: %s - parked, campaign goes on" % (sid_c, type(e).__name__, e))
                        parked.add(sid_c)
                        crashes += 1
                        if crashes >= 6:
                            raise
                        continue
                    if outcome != "nav_failed":
                        nav_failures = 0
                    if outcome == "user_stop":
                        break
                    if outcome == "won":
                        try:
                            states = nav.scan_map(m)          # new modes may have unlocked
                            note_states(m, states)
                        except (C.CampaignError, GameStateError) as e:
                            log.warning("%s: re-reading the map after a win failed (%s)", m["name"], e)
                            break
                    elif outcome == "nav_failed":
                        nav_failures += 1
                        if nav_failures >= 6:
                            raise C.CampaignError("the menus keep failing - giving up so the bot doesn't click around blindly")
                        sid_f = C.stage_id(m["slug"], mode["id"])
                        stage_fails[sid_f] = stage_fails.get(sid_f, 0) + 1
                        if stage_fails[sid_f] >= 2:      # e.g. a new map whose HUD or tower spots the bot cannot read yet
                            parked.add(sid_f)
                            log.warning("%s failed to run twice in a row - parked until the next restart, moving on", sid_f)
                        continue                  # otherwise the same stage is launched again
                    # 'budget' / 'gave_up': this mode is parked for now; the loop picks the next one or moves on
            if stop.is_set() or (deadline and time.time() > deadline):
                break
            left = C.remaining_medals(all_states, state) if len(all_states) == len(maps) else None
            if left == 0:
                log.info("CAMPAIGN COMPLETE - every medal on every map in the list is held.")
                diary.add("CAMPAIGN COMPLETE - all medals held, the bot stopped itself")
                try:
                    import winsound
                    for _ in range(3):
                        winsound.Beep(1000, 300)
                        time.sleep(0.15)
                except Exception:
                    pass
                break
            runnable = any(C.pick_next_mode(slug, st, state, args.runs, 10 ** 6, set())
                           for slug, st in all_states.items())
            if not runnable:
                log.info("Nothing left that the bot can play. Still open: %s medals (modes it doesn't support yet, or "
                         "locked ones). Stopping.", left)
                diary.add("STOPPED - nothing runnable is left (%s medals still open)" % left)
                break
            force_scan = not ran_stage
            state.pass_no += 1
            state.save()
            log.info("Pass done. Starting pass %d (episode budgets x%d) - %s medals still open.", state.pass_no,
                     state.pass_no, left)
            diary.add("pass %d starts - %s medals still open" % (state.pass_no, left))
            if not ran_stage and state.pass_no > 12:
                log.info("No progress for many passes - stopping.")
                break
    except UserStop:
        log.info("Stopped by user.")
    except Exception as e:
        if type(e).__name__ == "FailSafeException":
            log.info("Mouse failsafe triggered - stopping.")
        else:
            log.error("Campaign stopped: %s: %s", type(e).__name__, e)
            diary.add("STOPPED - %s: %s" % (type(e).__name__, e))
            code = 1
    finally:
        winutil.keep_awake(False)
        state.save()
    return code


def _campaign_stage(args, base, stop, deadline, game, nav, state, m, mode, maps_dir, diary, all_states):
    """One (map, mode): launch it, find the tower spots if the map is new, train until it is won or the budget ends.
    Returns 'won' | 'budget' | 'gave_up' | 'nav_failed' | 'user_stop'."""
    from btd6ai import campaign as C
    log = logging.getLogger("train")
    sid, rn = C.stage_id(m["slug"], mode["id"]), C.run_name(m["slug"], mode["id"])
    hud = info = None
    roster = C.roster_for(mode, C.extras_count(state.black_gained()))
    for attempt in (1, 2):
        try:
            nav.launch(m, mode)
            hud = nav.read_hud()
            C.check_hud_matches_mode(mode, hud)
            map_fp = C.check_map_identity(game.frame(), m["slug"], maps_dir)     # the right MAP, not just a game of the right mode
            had_slots = C.has_slots(maps_dir, m["slug"])
            info = C.ensure_map_slots(game, m, mode, maps_dir, roster=roster)
            if not had_slots:
                # slots scanned just now (a discarded scan, or a new map): old run folders of this map used other slot numbers
                moved = C.retire_runs(args.runs, m["slug"])
                if moved:
                    log.info("%s: new slots - moved the old run folder(s) aside: %s", sid, ", ".join(moved))
            if not os.path.exists(os.path.join(maps_dir, m["slug"] + "_ref.json")):
                C.save_map_ref(maps_dir, m["slug"], map_fp)
            if C.big_scan_wanted(info, roster):
                # the big-tower spots still come from the old guess: find them once with the real big towers' ghosts in a
                # Sandbox game of this map, then start the real stage again
                log.info("%s: scanning the big-tower spots in a Sandbox game with the real Monkey Ace / Heli Pilot", sid)
                old_big = info.get("big_slots")
                info = C.sandbox_big_scan(game, nav, m, mode, maps_dir, info)
                if info.get("big_slots") != old_big:
                    gone = C.forget_big_slot_stats(args.runs, rn, len(info["slots"]))
                    log.info("%s: the big-tower spots changed - %d old per-slot records for them dropped", sid, gone)
                nav.launch(m, mode)
                hud = nav.read_hud()
                C.check_hud_matches_mode(mode, hud)
            break
        except UserStop:
            return "user_stop"
        except (C.CampaignError, GameStateError, RuntimeError) as e:
            if type(e).__name__ == "FailSafeException":
                raise
            log.error("%s: launch attempt %d failed: %s", sid, attempt, e)
            try:
                game.dump_debug(os.path.join(args.runs, "_campaign", "debug", "launch_%s_%d" % (sid.replace(":", "_"), attempt)))
            except Exception:
                pass
    if hud is None or info is None:
        diary.add("%s: could not start the game (see train.log)" % sid)
        return "nav_failed"
    log.info("=== %s | %s | HUD: $%s, %s lives, rounds %s-%s | %d land + %d water slots ===", sid, mode["name"], *hud[:1],
             hud[1], hud[2], hud[3], info["slot_kinds"].count("land"), info["slot_kinds"].count("water"))
    has_brain = os.path.exists(os.path.join(args.runs, rn, "model.npz"))
    seed = None if has_brain else C.pick_seed(args.runs, mode["id"], exclude=rn)
    def build_stage():
        ov = C.stage_overrides(m, mode, hud, info, seed, base, budget_total=None, roster=roster)
        ov["track_file"] = os.path.join(maps_dir, m["slug"] + "_track.json")    # where the bloons really travel (learned in play)
        ov["seed_fresh_slots"] = True       # a seed brain from another map/mode: its per-slot knowledge does not apply
        return ov, stage_config(base, ov)

    ov, cfg = build_stage()
    stage = {"id": ov["id"], "name": ov["name"], "run_name": rn}
    done_ids = sorted(state.won)
    diary.add("%s: start (%s, pass %d, no episode limit - stays until won)%s" % (sid, cfg["game"]["label"], state.pass_no,
              (", seeded from runs/%s" % seed) if seed else ""))
    out = train_session(args, cfg, stop, deadline, stage, completed=done_ids)
    while out.get("rescan") and not (out["code"] or out["won"] or out["gave_up"] or out["user_stop"] or stop.is_set()):
        # between two games: test the refused towers' real ghosts in a Sandbox game of this map, then start the stage again
        # (the brain and knowledge are on disk; the next session loads them like after any restart)
        names = out["rescan"]
        try:
            info = C.sandbox_tower_scan(game, nav, m, mode, maps_dir, info, names)
            nav.launch(m, mode)
            hud = nav.read_hud()
            C.check_hud_matches_mode(mode, hud)
        except UserStop:
            return "user_stop"
        except (C.CampaignError, GameStateError, RuntimeError) as e:
            if type(e).__name__ == "FailSafeException":
                raise
            log.error("%s: tower scan / relaunch failed: %s", sid, e)
            return "nav_failed"
        diary.add("%s: tower scan done for %s" % (sid, ", ".join(names)))
        seed = None                      # the run folder has its brain by now
        ov, cfg = build_stage()
        out = train_session(args, cfg, stop, deadline, stage, completed=done_ids)
    if out["code"]:
        return "nav_failed"
    if out["won"]:
        state._stuck_streak = 0
        state.mark_won(sid)
        diary.add("%s: MEDAL WON" % sid)
        log.info("*** MEDAL WON: %s ***", sid)
        return "won"
    if out["user_stop"] or stop.is_set():
        diary.add("%s: stopped by user" % sid)
        return "user_stop"
    if out["gave_up"]:
        state.gave_up[sid] = state.gave_up.get(sid, 0) + 1
        state.save()
        diary.add("%s: lost track of the game after repeated errors (%s) - going home and starting the stage again"
                  % (sid, out["reason"]))
        # Not parked: the campaign loop picks this same stage again. A restart that never gets even one game finished
        # is a broken setup (game closed, window covered, ...), so that - and only that - stops the bot.
        streak = getattr(state, "_stuck_streak", 0)
        streak = 1 if out.get("episodes", 0) > 0 else streak + 1
        state._stuck_streak = streak
        if streak >= 4:
            raise C.CampaignError("%s: 4 restarts in a row without one finished game - stopping so the bot doesn't "
                                  "click around blindly (check the game window and diagnose.py)" % sid)
        for _ in range(150):                       # a 30 s breather: the game may be mid-animation or loading
            if stop.is_set():
                break
            time.sleep(0.2)
        return "gave_up"
    state._stuck_streak = 0
    diary.add("%s: %s" % (sid, out["reason"]))
    return "budget"


if __name__ == "__main__":
    sys.exit(main())
