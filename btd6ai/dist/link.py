"""Keep the server link up while the panel is open and distributed mode is checked.

This connection does not start a game or move the mouse. Training takes the
session over when Start is pressed, because the server allows one session per device.
"""
import logging
import os
import threading

from btd6ai.config import load_config
from btd6ai.dist.paths import local_dir, safe_id
from btd6ai.dist.session import DistSession


class IdleLink:
    def __init__(self, runs, config_path):
        self.runs = runs
        self.config_path = config_path
        self.stop = threading.Event()
        self.session = None
        self.thread = None
        self.log = logging.getLogger("dist-link")

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop.clear()
        self.thread = threading.Thread(target=self._run, name="btd6-dist-link", daemon=True)
        self.thread.start()

    def stop_link(self):
        session = self.session
        if session is not None and getattr(session, "_calibration_active", False):
            session.calibration_cancel = True
        self.stop.set()
        thread = self.thread
        wait = 30.0 if session is not None and getattr(session, "_calibration_active", False) else 8.0
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=wait)
        self._close_session()
        self.thread = None

    def _close_session(self):
        session = self.session
        self.session = None
        if session is not None:
            try:
                session.close()
            except Exception:
                self.log.exception("idle server link did not close cleanly")

    def _run(self):
        while not self.stop.is_set():
            try:
                self._hold()
                return
            except Exception:
                self.log.exception("server link stopped")
                self._close_session()
                if self.stop.wait(2.0):
                    return

    def _hold(self):
        cfg = load_config(self.config_path)
        dist = cfg.setdefault("distributed", {})
        map_id = safe_id(dist.get("map_id") or "skull_tweak", "map id")
        dist.setdefault("map_id", map_id)
        dist.setdefault("mode", (cfg.get("game") or {}).get("mode_id") or "test")
        dist["background"] = True
        run_dir = local_dir(self.runs, map_id)
        os.makedirs(run_dir, exist_ok=True)
        args = type("Args", (), {"runs": self.runs, "sim": False, "distributed": True, "standalone": False})()
        self.session = DistSession(args, cfg, self.stop, self.log, run_dir)
        self.session.play_enabled = False
        self.session.bootstrap()
        if self.session.connected and not self.session.killed:
            self.session.hud["task"] = "connected, not playing"
            self.session.publish_status()
        self.log.info("Server link is up. Training is not running.")
        while not self.stop.is_set():
            session = self.session
            if session is None or session._closed:
                break
            session.poll(None, None)
            scanning = bool(getattr(session, "_calibration_active", False))
            if (session.connected and not session.killed and not session.in_game and not scanning
                    and str((session.calibration_job or {}).get("status") or "") not in ("scanning", "submitting")):
                session.hud["task"] = "connected, not playing"
            self.stop.wait(0.5)
