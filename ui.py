#!/usr/bin/env python
"""Control panel for the BTD6 trainer.

    python ui.py
    python train.py

Start and Stop are on this window, and on a phone page served on this Wi-Fi while the
window is open. Training runs on a background thread so the panel keeps drawing; the
network still gets the CPU. The window only reads a small status file. The saving-up note is in this window too;
training does not open a second one.

Eight tabs:
  Main         what this map's brain is doing, and the knobs (map, mode, default brain, exploration)
  Map          standalone: a still of the map and a sweep. Distributed: the server map, alignment, and assigned sweeps
  Algorithm    a web of the network: darker circles and wires are the nodes firing on this decision
  Mod          checkboxes for the BTD6 mods the trainer can work with
  Server       the shared-brain link, this PC's device id, and the remote controls
  Troubleshooting  where the trainer is reading the screen, last-game tower data, and warnings
  Terminal     the trainer's own log, with errors and warnings marked
  Discord bot  starts discord_bot.py and shows the prints from that process

The phone page has the trainer tabs, plus Stream (a picture of the primary screen).
The Discord bot tab is on this window, because that is the process that starts discord_bot.py.
"""
import atexit
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from btd6ai import brains, livefeed, winutil

# Before Tk exists. On a scaled display a late call is ignored, and every click
# (the settings gear included) then lands in the wrong place.
winutil.enable_dpi_awareness()

import tkinter as tk
from tkinter import messagebox, ttk

BG = "#14161c"
PANEL = "#1c2230"
TEXT = "#e7e2d6"
MUTED = "#93a0b5"
ACCENT = "#e0a45c"
GOOD = "#8dceab"
BAD = "#e07a7a"
WARN = "#e0b15c"
LINE = "#2a3344"

# The Discord bot is a child process. A job with kill-on-close makes Windows stop it
# when this process ends (the window's X, Ctrl+C, or the console closing). The explicit
# kill covers the Turn off button and a handler that runs before the process exits.
_BOT_PROC = None
_BOT_JOB = None
_BOT_LOCK = threading.Lock()
_CTRL_HANDLER = None
_SHUTDOWN_ARMED = False


def _kernel32():
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    lib.CreateJobObjectW.restype = ctypes.c_void_p
    lib.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    lib.SetInformationJobObject.restype = ctypes.c_int
    lib.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.AssignProcessToJobObject.restype = ctypes.c_int
    lib.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    lib.OpenProcess.restype = ctypes.c_void_p
    lib.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.TerminateProcess.restype = ctypes.c_int
    lib.CloseHandle.argtypes = [ctypes.c_void_p]
    lib.CloseHandle.restype = ctypes.c_int
    lib.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.SetConsoleCtrlHandler.restype = ctypes.c_int
    return lib


class _JobLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [("n%d" % i, ctypes.c_uint64) for i in range(6)]


class _JobExtended(ctypes.Structure):
    _fields_ = [
        ("basic", _JobLimits),
        ("io", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _make_kill_job():
    """A Windows job that ends every process in it when the handle is closed. 0 if it cannot be made."""
    if os.name != "nt":
        return None
    lib = _kernel32()
    job = lib.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _JobExtended()
    info.basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not lib.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        lib.CloseHandle(job)
        return None
    return job


def _assign_proc_to_job(job, proc):
    if not job or proc is None or os.name != "nt":
        return False
    handle = getattr(proc, "_handle", None)
    if not handle:
        return False
    return bool(_kernel32().AssignProcessToJobObject(job, ctypes.c_void_p(int(handle))))


def _close_handle(handle):
    if handle and os.name == "nt":
        _kernel32().CloseHandle(ctypes.c_void_p(int(handle)))


def _force_kill(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        lib = _kernel32()
        handle = lib.OpenProcess(0x0001, False, int(proc.pid))  # PROCESS_TERMINATE
        if handle:
            lib.TerminateProcess(handle, 1)
            lib.CloseHandle(handle)
            return
    try:
        proc.kill()
    except OSError:
        pass


def _kill_discord(proc=None):
    """Stop the bot process. Safe to call more than once, including from a console handler."""
    global _BOT_PROC
    with _BOT_LOCK:
        if proc is None:
            proc = _BOT_PROC
        if proc is None:
            return
        _force_kill(proc)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _force_kill(proc)
        if _BOT_PROC is proc:
            _BOT_PROC = None


def _remember_bot(proc):
    """Keep the bot in the kill-on-close job and remember it for Turn off / Ctrl+C."""
    global _BOT_PROC, _BOT_JOB
    with _BOT_LOCK:
        _BOT_PROC = proc
        if os.name == "nt" and _BOT_JOB is None:
            _BOT_JOB = _make_kill_job()
        _assign_proc_to_job(_BOT_JOB, proc)


def _arm_bot_shutdown():
    """Ctrl+C, Ctrl+Break, and closing the console stop the bot before this process goes away."""
    global _CTRL_HANDLER, _SHUTDOWN_ARMED
    if _SHUTDOWN_ARMED:
        return
    _SHUTDOWN_ARMED = True
    atexit.register(_kill_discord)
    if os.name != "nt":
        return
    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)
    def handler(ctrl):
        if ctrl in (0, 1, 2, 5, 6):  # Ctrl+C, Ctrl+Break, console X, logoff, shutdown
            try:
                _kill_discord()
            except Exception:
                pass
        return 0  # the panel still exits
    _CTRL_HANDLER = handler  # a collected callback would crash the next Ctrl+C
    _kernel32().SetConsoleCtrlHandler(handler, True)
ROOT = os.path.dirname(os.path.abspath(__file__))


def runs_dir():
    """The project runs folder, not whatever directory the terminal was in."""
    return os.path.join(ROOT, "runs")


def connection_state(worker_alive, presence_age, live_age, paused):
    """What the header should say.

    'running' means the trainer process is alive but has not published a decision yet
    (it is still opening the game). 'live' means a decision landed in the last few seconds.
    """
    running = bool(worker_alive) or (presence_age is not None and presence_age < 3.0)
    fresh = live_age is not None and live_age < 4.0
    if running and paused and fresh:
        return "paused"
    if running and fresh:
        return "live"
    if running:
        return "running"
    if live_age is None or live_age >= 900:
        return "not_running"
    return "stale"


# The layout was drawn for this window. Fonts and wrapping grow and shrink with the real window.
DESIGN_W, DESIGN_H = 1280, 900


def _parse_font(spec):
    """(family, size, weight) from a Tk font string, or None for a named default font."""
    spec = str(spec or "").strip()
    if not spec or spec.startswith("Tk") or " " not in spec and spec[:1].isalpha() and not spec.startswith("{"):
        return None
    if spec.startswith("{"):
        end = spec.find("}")
        if end < 0:
            return None
        family = spec[1:end]
        rest = spec[end + 1:].split()
    else:
        parts = spec.split()
        family, rest = parts[0], parts[1:]
    if not rest:
        return None
    try:
        size = int(float(rest[0]))
    except ValueError:
        return None
    if size <= 0:
        return None
    weight = rest[1] if len(rest) > 1 else None
    return family, size, weight


class Panel(tk.Tk):
    def __init__(self):
        super().__init__()
        # This process is DPI-aware so mouse clicks match the game's pixels. Tk would then
        # scale every font by the display DPI on top of that, which zooms the whole window in.
        # Fonts stay at their pixel size here, and _apply_scale sizes them from the window.
        try:
            self.tk.call("tk", "scaling", 1.0)
        except tk.TclError:
            pass
        self.title("BTD6 trainer")
        self.configure(bg=BG)
        self.withdraw()
        self.runs = runs_dir()
        self.live = {}
        self._seen_ts = None
        self._worker = None
        self._stop_event = None
        self._discord_proc = None
        self._discord_queue = queue.Queue()
        self._discord_lines = 0
        self._train_error = None
        self._log_queue = []
        self._web_queue = []
        self._log_lock = threading.Lock()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._brains = []
        self._brains_at = 0.0
        self._explore_seeded = False
        self._trouble_opened = False
        self._log_path = None
        self._log_pos = 0
        self._log_lines = 0
        self._net_key = None
        self._net_acts = None
        self._net_chosen = -1
        self._session = None
        self._idle_link = None
        self._switching = False
        self._switch_stop = None
        self._switch_seen = None
        self._sweeping = False
        self._sweep_stop = None
        self._sweep_seen = None
        self._detail_arm = False
        self._zone_photo = None
        self._zone_mtime = None
        self._ui_scale = 1.0
        self._font_base = []
        self._wrap_base = []
        self._scale_job = None
        self._build()
        self._place_on_monitor()
        self.update_idletasks()
        self._remember_metrics()
        self._apply_scale()
        self.bind("<Configure>", self._on_configure)
        self.deiconify()
        self._place_on_monitor()
        self.lift()
        try:
            from btd6ai import savingnote
            savingnote.close_windows()
        except Exception:
            pass
        self._load_saved_explore()
        self._load_saved_hero()
        self.default_box.bind("<<ComboboxSelected>>", lambda _e: self._show_default_meta())
        self._start_web()
        self.after(200, self._tick)
        self.after(300, self._sync_idle_link)

    # ---------------------------------------------------------------- layout
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 6))
        style.map("TNotebook.Tab", background=[("selected", "#2c3548")], foreground=[("selected", TEXT)])
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=TEXT,
                        arrowcolor=TEXT, insertcolor=TEXT)
        style.map("TCombobox",
                  fieldbackground=[("readonly", PANEL), ("disabled", PANEL)],
                  foreground=[("readonly", TEXT), ("disabled", MUTED)],
                  selectbackground=[("readonly", PANEL)],
                  selectforeground=[("readonly", TEXT)],
                  background=[("readonly", PANEL)],
                  arrowcolor=[("readonly", TEXT), ("disabled", MUTED)])
        # The open list is a separate Tk listbox. These options are what paint it dark.
        self.option_add("*TCombobox*Listbox.background", PANEL)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", "#3d4a63")
        self.option_add("*TCombobox*Listbox.selectForeground", TEXT)
        self.option_add("*TCombobox*Listbox.font", "{Segoe UI} 10")
        self.option_add("*TCombobox*Listbox.relief", "flat")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.main = tk.Frame(self.nb, bg=BG)
        self.maptab = tk.Frame(self.nb, bg=BG)
        self.algo = tk.Frame(self.nb, bg=BG)
        self.modtab = tk.Frame(self.nb, bg=BG)
        self.server = tk.Frame(self.nb, bg=BG)
        self.trouble = tk.Frame(self.nb, bg=BG)
        self.term = tk.Frame(self.nb, bg=BG)
        self.discord = tk.Frame(self.nb, bg=BG)
        self.nb.add(self.main, text="  Main  ")
        self.nb.add(self.maptab, text="  Map  ")
        self.nb.add(self.algo, text="  Algorithm  ")
        self.nb.add(self.modtab, text="  Mod  ")
        self.nb.add(self.server, text="  Server  ")
        self.nb.add(self.trouble, text="  Troubleshooting  ")
        self.nb.add(self.term, text="  Terminal  ")
        self.nb.add(self.discord, text="  Discord bot  ")
        self._build_main()
        self._build_map()
        self._build_algo()
        self._build_mod()
        self._build_server()
        self._build_trouble()
        self._build_term()
        self._build_discord()
        self._bind_dark_dropdowns()
        self._sync_map_mode()

    def _build_main(self):
        head = tk.Frame(self.main, bg=BG)
        head.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(head, text="BTD6 trainer", bg=BG, fg=TEXT, font=("Segoe UI", 16, "bold")).pack(side="left")
        self.conn = tk.Label(head, text="waiting for the trainer", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.conn.pack(side="right")

        self.map_label = tk.Label(self.main, text="No map is running.", bg=BG, fg=ACCENT,
                                  font=("Segoe UI", 11), anchor="w")
        self.map_label.pack(fill="x", padx=14)
        self.phone = tk.Label(self.main, text="Phone page starting…", bg=BG, fg=MUTED,
                              font=("Segoe UI", 9), anchor="w", justify="left", wraplength=980)
        self.phone.pack(fill="x", padx=14)
        self._map_controls(self.main)

        stats = tk.Frame(self.main, bg=BG)
        stats.pack(fill="x", padx=10, pady=8)
        self.stat = {}
        for key, title in (("episode", "Episode"), ("explore", "Exploration"), ("round", "Round"),
                           ("lives", "Lives"), ("money", "Money"), ("best", "Best round"),
                           ("avg", "Avg last 10"), ("wins", "Wins"), ("loss", "Loss"),
                           ("replay", "Replay"), ("tried", "Actions tried")):
            box = tk.Frame(stats, bg=PANEL, padx=8, pady=4)
            box.pack(side="left", padx=3, pady=2)
            tk.Label(box, text=title, bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
            lab = tk.Label(box, text="—", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold"))
            lab.pack(anchor="w")
            self.stat[key] = lab

        body = tk.Frame(self.main, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=4)
        menu = tk.Frame(body, bg=BG)
        menu.pack(side="left", fill="y", padx=(0, 16))
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        self._note_path = os.path.join(ROOT, "saving_for.txt")
        self._note_seen = None
        note = tk.Frame(left, bg=PANEL, padx=10, pady=8)
        note.pack(fill="x", pady=(6, 0))
        tk.Label(note, text="Saving up for", bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        self.note_head = tk.Label(note, text="(waiting for the bot)", bg=PANEL, fg=ACCENT, anchor="w",
                                  justify="left", font=("Consolas", 14, "bold"))
        self.note_head.pack(fill="x", pady=(2, 0))
        self.note_body = tk.Label(note, text="", bg=PANEL, fg=TEXT, anchor="w", justify="left",
                                  font=("Consolas", 12), wraplength=820)
        self.note_body.pack(fill="x")

        self.did = self._block(left, "What it just did", height=5, expand=True)
        self.want = self._block(left, "What the network wants", height=8)
        self.score_box = self._block(left, "Last game score", height=6)
        self.recent = self._block(left, "Recent rounds (oldest to newest)", height=3)
        self.board = self._block(left, "Towers on the board", height=4)
        self.actions_box = self._block(left, "Actions", height=8, expand=True)

        self._controls(menu)
        note = ("Each map keeps its own network. The default algorithm is another map's network, copied once "
                "as a starting point. A round survived is +1, or +1.1 when no lives were lost that round. "
                "Winning is +50. Losing is -20. Each life lost is -0.1 and each life gained is +0.1. "
                "Tower pops, money spent, and rounds owned are shown as facts. They are not a grade.")
        tk.Label(self.main, text=note, bg=BG, fg=MUTED, font=("Segoe UI", 9), wraplength=1220,
                 justify="left").pack(fill="x", padx=14, pady=(0, 8))

    def _block(self, parent, title, height=3, expand=False):
        tk.Label(parent, text=title, bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(8, 0))
        box = tk.Text(parent, height=height, bg=PANEL, fg=TEXT, font=("Consolas", 12),
                      relief="flat", wrap="word", padx=10, pady=8, highlightthickness=0)
        box.pack(fill="both" if expand else "x", expand=expand)
        box.configure(state="disabled")
        return box

    def _set_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _bind_dark_dropdowns(self):
        def walk(widget):
            for child in widget.winfo_children():
                if child.winfo_class() == "TCombobox":
                    child.bind("<ButtonPress-1>", self._arm_dropdown, add="+")
                walk(child)
        walk(self)

    def _arm_dropdown(self, event):
        self.after(10, lambda widget=event.widget: self._paint_dropdown(widget))

    def _paint_dropdown(self, widget):
        """The list is created the first time a box opens, so color it then as well as through the options."""
        try:
            pop = widget.tk.eval("ttk::combobox::PopdownWindow %s" % widget)
            widget.tk.eval(
                "%s.f.l configure -background %s -foreground %s -selectbackground %s -selectforeground %s"
                % (pop, PANEL, TEXT, "#3d4a63", TEXT))
        except tk.TclError:
            return

    def _show_actions(self):
        from btd6ai import actions
        lines = actions.recent(20)
        text = "\n".join(lines) if lines else "—"
        if text == getattr(self, "_actions_shown", None):
            return
        self._actions_shown = text
        self._set_text(self.actions_box, text)
        self.actions_box.configure(state="normal")
        self.actions_box.see("end")
        self.actions_box.configure(state="disabled")

    def _controls(self, parent):
        card = tk.Frame(parent, bg=PANEL, padx=16, pady=14)
        card.pack(fill="y")
        tk.Label(card, text="Default algorithm", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(card, text="Foundation for a map that does not have its own brain yet.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=420, justify="left").pack(anchor="w")
        self.default_box = ttk.Combobox(card, state="readonly", width=42)
        self.default_box.pack(anchor="w", pady=(4, 2))
        self.default_meta = tk.Label(card, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 10))
        self.default_meta.pack(anchor="w")
        self._button(card, "Set as default", self._set_default).pack(anchor="w", pady=(4, 8))

        tk.Label(card, text="This map", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.map_box = ttk.Combobox(card, state="readonly", width=42)
        self.map_box.pack(anchor="w", pady=(4, 2))
        self._button(card, "Replace this map with the default", self._reseed).pack(anchor="w", pady=(2, 10))

        tk.Label(card, text="Exploration", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        row = tk.Frame(card, bg=PANEL)
        row.pack(anchor="w", pady=2)
        self.hold = self._spin(row, "Hold", 0, 5000, 120)
        self.decay = self._spin(row, "Ease over", 1, 20000, 800)
        row2 = tk.Frame(card, bg=PANEL)
        row2.pack(anchor="w", pady=2)
        self.start = self._spin(row2, "Start %", 1, 100, 90)
        self.floor = self._spin(row2, "Floor %", 1, 90, 22)
        tk.Label(card, text="Hold that many games at the start rate, then ease down to the floor.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=420, justify="left").pack(anchor="w")
        self._button(card, "Apply exploration", self._apply_explore).pack(anchor="w", pady=(4, 2))
        self._button(card, "Restart exploration on this map", self._restart_explore).pack(anchor="w", pady=(0, 10))

        tk.Label(card, text="Hero", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        from btd6ai.heroes import HEROES
        self.hero_box = ttk.Combobox(card, state="readonly", width=42, values=[h["label"] for h in HEROES])
        self.hero_box.set("Silas")
        self.hero_box.pack(anchor="w", pady=(4, 2))
        self.hero_on = tk.BooleanVar(value=True)
        tk.Checkbutton(card, text="Hero plays", variable=self.hero_on, bg=PANEL, fg=TEXT,
                       selectcolor="#2c3548", activebackground=PANEL, activeforeground=TEXT,
                       font=("Segoe UI", 9)).pack(anchor="w")
        tk.Label(card, text="One buy, like any other tower. The bot learns that hero's pops and can place only one. Equip the same hero in the game. Applies the next time training starts.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=420, justify="left").pack(anchor="w")
        self._button(card, "Apply hero", self._apply_hero).pack(anchor="w", pady=(4, 2))
        self.hero_note = tk.Label(card, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=420, justify="left")
        self.hero_note.pack(anchor="w", pady=(0, 10))

        buttons = tk.Frame(card, bg=PANEL)
        buttons.pack(anchor="w")
        self.start_btn = self._button(buttons, "Start training", self._start)
        self.start_btn.pack(side="left", padx=(0, 6))
        self.stop_btn = self._button(buttons, "Stop", self._stop)
        self.stop_btn.pack(side="left", padx=(0, 6))
        self.pause_btn = self._button(buttons, "Pause", self._toggle_pause)
        self.pause_btn.pack(side="left")
        tk.Label(card, text="Start runs the trainer in this window. Stop saves the brain after the current action. Mods are on the Mod tab. The server link is on the Server tab.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=420, justify="left").pack(anchor="w", pady=(8, 0))

    def _mod_check(self, parent, title, mod_name, description, variable):
        card = tk.Frame(parent, bg=PANEL, padx=16, pady=14)
        card.pack(fill="x", pady=(0, 12))
        tk.Label(card, text=title, bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Checkbutton(card, text=title, variable=variable, command=self._save_launch_mode,
                       bg=PANEL, fg=TEXT, selectcolor="#2c3548", activebackground=PANEL, activeforeground=TEXT,
                       font=("Segoe UI", 10)).pack(anchor="w", pady=(4, 2))
        tk.Label(card, text="Mod name: %s" % mod_name, bg=PANEL, fg=ACCENT, font=("Segoe UI", 10)).pack(anchor="w")
        tk.Label(card, text=description, bg=PANEL, fg=MUTED, font=("Segoe UI", 10),
                 wraplength=820, justify="left").pack(anchor="w", pady=(4, 0))

    def _build_mod(self):
        head = tk.Frame(self.modtab, bg=BG)
        head.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(head, text="Mod", bg=BG, fg=TEXT, font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(self.modtab, text="Turn a box on when that BTD6 mod is installed. Each setting applies the next time training starts.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10), wraplength=980, justify="left").pack(anchor="w", padx=14, pady=(0, 10))
        body = tk.Frame(self.modtab, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=4)
        self.ff_mod_on = tk.BooleanVar(value=self._launch_ff_mod())
        self.auto_ability_on = tk.BooleanVar(value=self._launch_auto_ability())
        self._mod_check(
            body, "Fast Forward", "Faster Forward",
            "Presses F1 whenever a new game is made, excluding restarts. F1 is a toggle, so it is sent when the trainer starts, after a map switch, and after a win.",
            self.ff_mod_on)
        self._mod_check(
            body, "Auto Ability", "AutoAbilityMod",
            "The bot stops pressing ability number keys. AutoAbilityMod clicks ready abilities. Enable the towers and heroes you want in that mod's settings. If an ability asks for a tower, the bot still clicks one.",
            self.auto_ability_on)

    def _build_server(self):
        """Connection details and the five remote controls. The trainer token is never shown."""
        head = tk.Frame(self.server, bg=BG)
        head.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(head, text="Server", bg=BG, fg=TEXT, font=("Segoe UI", 16, "bold")).pack(side="left")
        self._button(head, "Check link", self._check_server).pack(side="right")
        self.server_check = tk.Label(self.server, text="", bg=BG, fg=MUTED, font=("Segoe UI", 10),
                                      anchor="w", justify="left", wraplength=1200)
        self.server_check.pack(fill="x", padx=14)
        body = tk.Frame(self.server, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=8)
        self.server_box = tk.Text(body, bg=PANEL, fg=TEXT, font=("Consolas", 12),
                                  relief="flat", wrap="word", padx=12, pady=10, highlightthickness=0)
        self.server_box.pack(side="left", fill="both", expand=True)
        self.server_box.insert("1.0", self._server_preface({}))
        self.server_box.configure(state="disabled")
        card = tk.Frame(body, bg=PANEL, padx=16, pady=14)
        card.pack(side="right", fill="y", padx=(16, 0))
        self.dist_on = tk.BooleanVar(value=self._launch_distributed())
        tk.Checkbutton(card, text="Distributed — server owns the brain", variable=self.dist_on,
                       command=self._save_launch_mode, bg=PANEL, fg=TEXT, selectcolor="#2c3548",
                       activebackground=PANEL, activeforeground=TEXT, font=("Segoe UI", 11)).pack(anchor="w")
        tk.Label(card, text="Applies the next time Start is pressed on Main. Standalone keeps training on this PC.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=360, justify="left").pack(anchor="w", pady=(2, 8))
        tk.Label(card, text="Join the server", bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(card, text="This PC needs Tailscale, the server address, and its own device id and key. "
                 "The host approves a new device. Do not copy another PC's identity.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9), wraplength=360, justify="left").pack(anchor="w", pady=(2, 6))
        self.join_url = self._join_field(card, "Server address")
        self.join_name = self._join_field(card, "Trainer name")
        self.join_device = self._join_field(card, "Device id")
        self.join_key = self._join_field(card, "Trainer key", secret=True)
        self.join_map = self._join_field(card, "Map id")
        self.join_mode = self._join_field(card, "Mode")
        self.join_hero = self._join_field(card, "Hero")
        self.join_offline = tk.BooleanVar(value=True)
        tk.Checkbutton(card, text="Keep playing from the last verified cache if the link drops",
                       variable=self.join_offline, bg=PANEL, fg=TEXT, selectcolor="#2c3548",
                       activebackground=PANEL, activeforeground=TEXT, font=("Segoe UI", 9),
                       wraplength=340, justify="left").pack(anchor="w", pady=(4, 4))
        self._button(card, "Save connection", self._save_join).pack(anchor="w", pady=(2, 8))
        self.join_note = tk.Label(card, text="The saved key stays hidden. Leave the key box empty to keep it.",
                                  bg=PANEL, fg=MUTED, font=("Segoe UI", 9), wraplength=360, justify="left")
        self.join_note.pack(anchor="w", pady=(0, 8))
        self._load_join_fields()
        row = tk.Frame(card, bg=PANEL)
        row.pack(anchor="w", pady=4)
        self.remote_run = self._button(row, "Stop", self._dist_stop_resume)
        self.remote_run.pack(side="left", padx=(0, 6))
        skip_btn = self._button(row, "Skip round", lambda: self._dist_cmd("skip_round"))
        skip_btn.pack(side="left", padx=(0, 6))
        kill_btn = self._button(row, "Kill", lambda: self._dist_cmd("kill"))
        kill_btn.pack(side="left")
        row2 = tk.Frame(card, bg=PANEL)
        row2.pack(anchor="w", pady=4)
        self._button(row2, "Sync", lambda: self._dist_cmd("sync")).pack(side="left", padx=(0, 6))
        self._button(row2, "Clear kill (this PC)", self._dist_clear_kill).pack(side="left")
        exp = tk.Frame(card, bg=PANEL)
        exp.pack(anchor="w", pady=(12, 0))
        tk.Label(exp, text="Explore %", bg=PANEL, fg=MUTED, font=("Segoe UI", 11)).pack(side="left")
        self.explore_pct = tk.Entry(exp, width=6, bg=BG, fg=TEXT, insertbackground=TEXT, relief="flat",
                                    font=("Segoe UI", 12))
        self.explore_pct.pack(side="left", padx=6)
        explore_btn = self._button(exp, "Set", self._dist_explore)
        explore_btn.pack(side="left")
        self._feed_buttons = [self.remote_run, skip_btn, kill_btn, explore_btn]
        for btn in self._feed_buttons:
            btn.configure(state="disabled")
        self.server_limit = tk.Label(
            card, text="A remote kill cannot reach this PC while it is offline.",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 10), wraplength=360, justify="left")
        self.server_limit.pack(anchor="w", pady=(16, 0))

    def _join_field(self, parent, label, secret=False):
        tk.Label(parent, text=label, bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        box = tk.Entry(parent, bg=BG, fg=TEXT, insertbackground=TEXT, relief="flat",
                       font=("Segoe UI", 11), show="*" if secret else "")
        box.pack(fill="x", pady=(0, 4))
        return box

    def _distributed_cfg(self):
        try:
            with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            cfg = {}
        dist = cfg.get("distributed") if isinstance(cfg, dict) else {}
        return dist if isinstance(dist, dict) else {}

    def _load_join_fields(self):
        dist = self._distributed_cfg()
        who = self._server_identity()
        values = {
            self.join_url: self._server_url(),
            self.join_name: "" if who["display_name"] == "—" else who["display_name"],
            self.join_device: "" if who["device_id"] == "—" else who["device_id"],
            self.join_map: str(dist.get("map_id") or "skull_tweak"),
            self.join_mode: str(dist.get("mode") or "test"),
            self.join_hero: str(dist.get("hero") or ""),
        }
        if not values[self.join_name]:
            values[self.join_name] = str(dist.get("display_name") or "")
        for box, text in values.items():
            box.delete(0, "end")
            box.insert(0, text)
        self.join_key.delete(0, "end")
        self.join_offline.set(bool(dist.get("allow_offline_cache", True)))

    def _write_json(self, path, data):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)

    def _save_join(self):
        """Write the join fields into config.json and identity.json. The key is never shown."""
        if self.running():
            self.join_note.configure(text="Stop training before changing the server connection.", fg=WARN)
            return
        url = self.join_url.get().strip().rstrip("/")
        if url.endswith("/api/v1"):
            url = url[:-len("/api/v1")].rstrip("/")
        if not (url.startswith("http://") or url.startswith("https://")):
            self.join_note.configure(text="Server address must start with http:// or https://.", fg=WARN)
            return
        name = self.join_name.get().strip()
        device = self.join_device.get().strip()
        key = self.join_key.get().strip()
        map_id = self.join_map.get().strip() or "skull_tweak"
        mode = self.join_mode.get().strip() or "test"
        hero = self.join_hero.get().strip()
        if not name:
            self.join_note.configure(text="Trainer name is required.", fg=WARN)
            return
        if device and any(ch in device for ch in "\\/ "):
            self.join_note.configure(text="Device id cannot contain spaces or slashes.", fg=WARN)
            return
        cfg_path = os.path.join(ROOT, "config.json")
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}
        dist = cfg.get("distributed") if isinstance(cfg.get("distributed"), dict) else {}
        dist.update({
            "base_url": url,
            "map_id": map_id,
            "mode": mode,
            "hero": hero,
            "display_name": name,
            "allow_offline_cache": bool(self.join_offline.get()),
        })
        cfg["distributed"] = dist
        ident_path = os.path.join(self.runs, "_distributed", "identity.json")
        try:
            with open(ident_path, encoding="utf-8") as fh:
                ident = json.load(fh)
        except (OSError, ValueError):
            ident = {}
        if not isinstance(ident, dict):
            ident = {}
        old_device = str(ident.get("device_id") or "")
        if device and old_device and device != old_device:
            if not messagebox.askyesno(
                    "Device id",
                    "This PC already has a device id. Changing it makes the server treat this as a new trainer.\n\nSave the new device id?"):
                return
        if not device:
            device = old_device
        if not device:
            import uuid
            device = str(uuid.uuid4())
        if key:
            ident["trainer_token"] = key
        elif not ident.get("trainer_token"):
            import uuid
            ident["trainer_token"] = uuid.uuid4().hex + uuid.uuid4().hex
        ident["device_id"] = device
        ident["display_name"] = name
        try:
            self._write_json(cfg_path, cfg)
            self._write_json(ident_path, ident)
        except OSError as exc:
            self.join_note.configure(text="Could not save the connection (%s)." % exc, fg=BAD)
            return
        self.join_key.delete(0, "end")
        self._load_join_fields()
        self._stop_idle_link()
        self._sync_idle_link()
        self.join_note.configure(text="Saved. The panel will use this address and identity.", fg=GOOD)
        self.server_check.configure(text="Connection settings saved.", fg=GOOD)

    def _server_url(self):
        try:
            with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            url = str((cfg.get("distributed") or {}).get("base_url") or "").strip()
        except (OSError, ValueError):
            url = ""
        return url or "http://127.0.0.1:8765"

    def _server_identity(self):
        path = os.path.join(self.runs, "_distributed", "identity.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {"device_id": "—", "display_name": "—"}
        if not isinstance(data, dict):
            return {"device_id": "—", "display_name": "—"}
        return {
            "device_id": str(data.get("device_id") or "—"),
            "display_name": str(data.get("display_name") or "—"),
        }

    def _server_preface(self, data):
        who = self._server_identity()
        lines = [
            "Address   %s" % self._server_url(),
            "Name      %s" % (data.get("trainer_name") or who["display_name"]),
            "Device    %s" % (data.get("device_id") or who["device_id"]),
            "The trainer key stays in runs/_distributed/identity.json and is not shown here.",
            "",
        ]
        return "\n".join(lines)

    def _check_server(self):
        """Ask the server health route. No token is sent."""
        url = self._server_url().rstrip("/") + "/api/v1/health"
        self.server_check.configure(text="Checking %s …" % url, fg=MUTED)

        def work():
            import urllib.error
            import urllib.request
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = resp.read(300).decode("utf-8", "replace").strip()
                    text = "Health replied HTTP %s. %s" % (resp.status, body)
                    color = GOOD
            except Exception as exc:
                text = "No reply from %s (%s)." % (url, exc)
                color = BAD
            self.after(0, lambda: self.server_check.configure(text=text, fg=color))

        threading.Thread(target=work, daemon=True).start()

    def _launch_mode(self):
        path = os.path.join(self.runs, "_ui", "launch_mode.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _launch_distributed(self):
        return bool(self._launch_mode().get("distributed"))

    def _launch_ff_mod(self):
        return bool(self._launch_mode().get("fast_forward_mod"))

    def _launch_auto_ability(self):
        return bool(self._launch_mode().get("auto_ability_mod"))

    def _save_launch_mode(self):
        folder = os.path.join(self.runs, "_ui")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "launch_mode.json")
        data = self._launch_mode()
        data["distributed"] = bool(self.dist_on.get()) if hasattr(self, "dist_on") else bool(data.get("distributed"))
        data["fast_forward_mod"] = bool(self.ff_mod_on.get()) if hasattr(self, "ff_mod_on") else bool(data.get("fast_forward_mod"))
        data["auto_ability_mod"] = bool(self.auto_ability_on.get()) if hasattr(self, "auto_ability_on") else bool(data.get("auto_ability_mod"))
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
        self._sync_map_mode()
        self._sync_idle_link()

    def _dist_queue(self, payload):
        folder = os.path.join(self.runs, "_ui", "dist_inbox")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "%d.json" % time.time_ns())
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)

    def _dist_cmd(self, action, params=None):
        import uuid
        self._dist_queue({
            "source": "local",
            "command": {"id": uuid.uuid4().hex, "action": action, "params": params or {}},
        })

    def _dist_stop_resume(self):
        action = "resume" if self.remote_run.cget("text") == "Resume" else "stop"
        self._dist_cmd(action)

    def _dist_clear_kill(self):
        import uuid
        self._dist_queue({"op": "clear_kill", "source": "local", "id": uuid.uuid4().hex})

    def _dist_explore(self):
        text = self.explore_pct.get().strip()
        try:
            value = float(text)
        except ValueError:
            self.server_limit.configure(text="Exploration must be a number from 0 to 100.", fg=WARN)
            return
        if value < 0 or value > 100:
            self.server_limit.configure(text="Exploration must be from 0 to 100.", fg=WARN)
            return
        self._dist_cmd("exploration", {"percent": value})

    def _read_dist(self):
        path = os.path.join(self.runs, "_ui", "dist_status.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or not hasattr(self, "server_box"):
            return
        paused = bool(data.get("paused") or data.get("kill_latched"))
        self.remote_run.configure(text="Resume" if paused else "Stop")
        connected = bool(data.get("controls_enabled"))
        for btn in getattr(self, "_feed_buttons", []):
            btn.configure(state="normal" if connected else "disabled")
        lines = [
            self._server_preface(data).rstrip("\n"),
            "link %s" % (data.get("connection_label") or data.get("connection") or "down"),
            "%s  %s  hero %s" % (data.get("map_id") or "—", data.get("mode") or "—", data.get("hero") or "—"),
            "round %s   lives %s   $%s" % (data.get("round"), data.get("lives"), data.get("money")),
            "task %s" % (data.get("task") or "—"),
            "game time %ss" % (data.get("game_time_s") or 0),
            "explore %s%%" % ("—" if data.get("exploration_percent") is None else data.get("exploration_percent")),
            "model %s v%s" % (data.get("active_model_id") or "—", data.get("active_model_version") if data.get("active_model_version") is not None else "—"),
            "pending %s v%s" % (data.get("pending_model_id") or "—", data.get("pending_model_version") if data.get("pending_model_version") is not None else "—"),
            "last sync %s" % (data.get("last_sync") or "never"),
            "last heartbeat %s" % (data.get("last_heartbeat") or "none"),
            "uploads waiting %s" % (data.get("outstanding_uploads") or 0),
            "games stored %s" % (data.get("stored_games") or 0),
            "held historical imports %s" % (data.get("held_imports") or 0),
        ]
        if data.get("archive_note"):
            lines.append(str(data["archive_note"]))
        review = data.get("review") or {}
        if review:
            lines.append("review %s  training %s" % (
                review.get("review_state") or review.get("result") or "",
                review.get("training") or ""))
        last = data.get("last_command") or {}
        if last:
            lines.append("%s %s — %s" % (last.get("action") or "", last.get("result") or "", last.get("reason") or ""))
        if data.get("last_error"):
            lines.append(str(data["last_error"]))
        for problem in data.get("legacy_problems") or []:
            lines.append(str(problem))
        if data.get("block_reason"):
            lines.append(str(data["block_reason"]))
        lines.append(data.get("limitation") or "")
        if not connected:
            lines.append("Remote controls wait for a current heartbeat.")
        text = "\n".join(lines)
        if text == getattr(self, "_dist_shown", None):
            return
        self._dist_shown = text
        self._set_text(self.server_box, text)
        self.server_limit.configure(text=data.get("limitation") or "", fg=MUTED if connected else WARN)

    def _map_controls(self, parent):
        from btd6ai import mapswitch
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x", padx=14, pady=(6, 0))
        tk.Label(bar, text="Map", bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="left")
        maps, modes = mapswitch.catalog()
        self._slug_by_label = {m["name"]: m["slug"] for m in maps}
        self._mode_by_label = {m["name"]: m["id"] for m in modes}
        self._label_by_slug = {m["slug"]: m["name"] for m in maps}
        self._label_by_mode = {m["id"]: m["name"] for m in modes}
        self.play_map = ttk.Combobox(bar, state="readonly", width=24, values=[m["name"] for m in maps])
        self.play_map.pack(side="left", padx=(6, 12))
        tk.Label(bar, text="Mode", bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="left")
        self.play_mode = ttk.Combobox(bar, state="readonly", width=28, values=[m["name"] for m in modes])
        self.play_mode.pack(side="left", padx=(6, 12))
        slug, mode_id = None, None
        try:
            slug, mode_id = mapswitch.current(mapswitch.load_config(os.path.join(ROOT, "config.json")))
        except (OSError, ValueError):
            pass
        if slug in self._label_by_slug:
            self.play_map.set(self._label_by_slug[slug])
        if mode_id in self._label_by_mode:
            self.play_mode.set(self._label_by_mode[mode_id])
        self._button(bar, "Switch map", self._switch_map).pack(side="left")
        self.switch_note = tk.Label(parent, text="Switching stops training. A different map is swept for tower spots.",
                                    bg=BG, fg=MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=980)
        self.switch_note.pack(fill="x", padx=14, pady=(2, 0))

    def _spin(self, parent, label, lo, hi, value):
        tk.Label(parent, text=label, bg=PANEL, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=(0, 2))
        box = tk.Spinbox(parent, from_=lo, to=hi, width=7, bg=BG, fg=TEXT, buttonbackground=PANEL,
                         relief="flat", justify="right", font=("Segoe UI", 11))
        box.delete(0, "end")
        box.insert(0, str(value))
        box.pack(side="left", padx=(0, 8))
        return box

    def _button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, bg="#2a3344", fg=TEXT,
                         activebackground="#3a465c", activeforeground=TEXT, relief="flat",
                         font=("Segoe UI", 11), padx=12, pady=6, cursor="hand2")

    def _build_map(self):
        from btd6ai.slotscan import default_spacing
        self.standalone_map = tk.Frame(self.maptab, bg=BG)
        self.server_map = tk.Frame(self.maptab, bg=BG)
        self._build_server_map()
        card = tk.Frame(self.standalone_map, bg=PANEL)
        card.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(card, text="Sweep the map", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(
            anchor="w", padx=10, pady=(8, 2))
        tk.Label(card, text="Sweeps the map that is on screen and saves a new still. The map should be empty, "
                 "with no towers down.\n"
                 "Step X is how far the cursor moves sideways between checks. Step Y is how far it moves down "
                 "when it finishes a row. Raise either one and the cursor jumps farther in that direction: "
                 "the sweep is faster and can miss a narrow patch. Lower either one and the cursor checks more "
                 "tightly in that direction: the sweep takes longer and finds smaller pockets.\n"
                 "Spot gap is the distance kept between the tower spots that are saved. "
                 "Raise it and the spots sit farther apart, so fewer places are kept. "
                 "Lower it and the spots sit closer together, so more places are kept.\n"
                 "Detailed sweep checks a circle. Set the circle radius (pixels of the full map, "
                 "not of this shrunk picture) and Detail step, press Detailed sweep, then click the picture "
                 "where the circle should be centered. Detail step is how many pixels the cursor jumps. "
                 "1 checks every pixel. Raise it and the cursor skips ahead: the circle finishes sooner and "
                 "can miss a pocket narrower than that jump. A wider circle covers more of the map and takes "
                 "longer, because each point is checked twice (land, then water).",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=960, justify="left").pack(
            anchor="w", padx=10)
        row = tk.Frame(card, bg=PANEL)
        row.pack(anchor="w", padx=10, pady=6)
        width, height = 1920, 1080
        try:
            cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
            screen = cfg.get("screen") or {}
            width = int(screen.get("w") or width)
            height = int(screen.get("h") or height)
        except (OSError, ValueError, TypeError):
            pass
        step_x, step_y, gap = default_spacing(width, height)
        self.sweep_step_x = self._spin(row, "Step X", 5, 160, step_x)
        self.sweep_step_y = self._spin(row, "Step Y", 5, 160, step_y)
        self.sweep_gap = self._spin(row, "Spot gap", 40, 400, gap)
        row2 = tk.Frame(card, bg=PANEL)
        row2.pack(anchor="w", padx=10, pady=(0, 4))
        self.sweep_radius = self._spin(row2, "Circle radius", 8, 120, 40)
        self.sweep_detail_step = self._spin(row2, "Detail step", 1, 20, 1)
        self.sweep_btn = self._button(row2, "Sweep the map", self._sweep_map)
        self.sweep_btn.pack(side="left", padx=(0, 8))
        self.detail_btn = self._button(row2, "Detailed sweep", self._arm_detail)
        self.detail_btn.pack(side="left")
        self.sweep_note = tk.Label(card, text="Green is land, blue is water, red is an obstacle. "
                                    "The same still is shown on the phone. It does not refresh until the next sweep.",
                                    bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=960, justify="left")
        self.sweep_note.pack(anchor="w", padx=10, pady=(0, 8))
        self.zone_pic = tk.Label(self.maptab, bg=BG)
        self.zone_pic.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        self.zone_pic.bind("<Button-1>", self._on_zone_click)
        self._sync_map_mode()

    def _build_server_map(self):
        card = tk.Frame(self.server_map, bg=PANEL)
        card.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(card, text="Server map", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(
            anchor="w", padx=10, pady=(8, 2))
        tk.Label(card, text="The server owns the slot layout and the published terrain. "
                 "Prepare the empty one-round challenge, then press Scan prepared challenge. "
                 "That one scan aligns this screen, measures the map, and waits for the host to publish it.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=960, justify="left").pack(
            anchor="w", padx=10)
        self.server_map_status = tk.Label(card, text="Waiting for the server map.", bg=PANEL, fg=TEXT,
                                          font=("Segoe UI", 10), wraplength=960, justify="left", anchor="w")
        self.server_map_status.pack(anchor="w", padx=10, pady=(8, 4))
        row = tk.Frame(card, bg=PANEL)
        row.pack(anchor="w", padx=10, pady=(0, 8))
        self.challenge_btn = self._button(row, "Scan prepared challenge", self._scan_challenge)
        self.challenge_btn.pack(side="left", padx=(0, 8))
        self.cancel_scan_btn = self._button(row, "Cancel scan", self._cancel_scan)
        self.cancel_scan_btn.pack(side="left")
        self.server_map_note = tk.Label(card, text="Open the prepared empty challenge, then scan. "
                                        "The scan aligns this screen before it claims the job.",
                                        bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=960, justify="left")
        self.server_map_note.pack(anchor="w", padx=10, pady=(0, 8))

    def _sync_map_mode(self):
        if not hasattr(self, "standalone_map"):
            return
        distributed = bool(self.dist_on.get()) if hasattr(self, "dist_on") else self._launch_distributed()
        self.standalone_map.pack_forget()
        self.server_map.pack_forget()
        if distributed:
            self.server_map.pack(fill="x", before=self.zone_pic)
        else:
            self.standalone_map.pack(fill="x", before=self.zone_pic)
        self._zone_mtime = None

    def _scan_challenge(self):
        if not self._scan_allowed():
            self.server_map_note.configure(text="Scan is available only while this PC is idle and a calibration is assigned.", fg=WARN)
            return
        if not messagebox.askyesno(
                "Prepared challenge",
                "Prepare the correct empty one-round challenge first: the assigned map, high cash and lives, "
                "slow speed, and a dense Purple or Blue wave. This PC will not create or change that challenge. "
                "Start the scan only if that challenge is already open and this PC is idle."):
            return
        self._dist_queue({"op": "calibration_scan", "source": "local"})
        self.server_map_note.configure(
            text="Calibration requested. Leave the prepared empty challenge on screen.", fg=ACCENT)

    def _cancel_scan(self):
        self._dist_queue({"op": "calibration_cancel", "source": "local"})
        self.server_map_note.configure(text="Cancel requested. The scan stops without changing the published map.", fg=WARN)

    def _dist_status(self):
        path = os.path.join(self.runs, "_ui", "dist_status.json")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = {}
        return data if isinstance(data, dict) else {}

    def _scan_busy(self, data=None):
        data = self._dist_status() if data is None else data
        cal = data.get("calibration_job") if isinstance(data.get("calibration_job"), dict) else {}
        phase = str(data.get("calibration_phase") or "")
        return (str(cal.get("status") or "") in ("scanning", "submitting", "submitted")
                or phase in ("Aligning", "Terrain land", "Terrain water", "Large clearance",
                             "Track filling", "Track capture", "Validating", "Uploading",
                             "Awaiting approval"))

    def _scan_allowed(self, data=None):
        data = self._dist_status() if data is None else data
        cal = data.get("calibration_job") if isinstance(data.get("calibration_job"), dict) else {}
        if self.running() or self._scan_busy(data):
            return False
        if data.get("kill_latched") or data.get("paused"):
            return False
        if not data.get("connected"):
            return False
        return str(cal.get("status") or "") in ("assigned", "scanning") and bool(cal.get("id"))

    def _read_server_map(self):
        data = self._dist_status()
        cal = data.get("calibration_job") if isinstance(data.get("calibration_job"), dict) else {}
        rms = data.get("alignment_rms")
        lines = [
            "link %s    map %s    slots %s" % (
                data.get("connection_label") or data.get("connection") or "down",
                data.get("map_id") or "—", data.get("slot_count") or "—"),
            "layout revision %s    terrain revision %s" % (
                data.get("map_revision") if data.get("map_revision") is not None else "—",
                data.get("sweep_revision") if data.get("sweep_revision") is not None else "—"),
            "alignment %s    RMS %s    disabled slots %s" % (
                data.get("alignment_status") or "waiting",
                "—" if rms is None else rms,
                data.get("disabled_slots") if data.get("disabled_slots") is not None else "—"),
            "last geometry sync %s" % (data.get("last_sync") or "never"),
            "observation %s    schema %s" % (
                data.get("obs_dim") or "—", data.get("obs_schema") or "—"),
            "model %s    sync %s" % (
                data.get("active_model_id") or "—", data.get("connection_label") or data.get("connection") or "—"),
        ]
        if cal:
            lines.append("calibration %s" % (cal.get("status") or "assigned"))
            phase = data.get("calibration_phase") or ""
            detail = data.get("calibration_detail") or cal.get("message") or cal.get("reason") or cal.get("decision") or ""
            if phase:
                lines.append("phase %s" % phase)
            if detail:
                lines.append(str(detail))
            if cal.get("map_id"):
                lines.append("assigned calibration map %s" % cal.get("map_id"))
            if str(cal.get("status") or "") == "submitted":
                lines.append("The server is reviewing this proposal.")
            elif str(cal.get("status") or "") in ("assigned", "scanning"):
                lines.append("Prepare the empty challenge, then press Scan prepared challenge.")
        else:
            lines.append("no full calibration assigned")
        if data.get("last_error"):
            lines.append(str(data.get("last_error")))
        if data.get("block_reason"):
            lines.append(str(data.get("block_reason")))
        text = "\n".join(lines)
        if text != getattr(self, "_server_map_shown", None):
            self._server_map_shown = text
            self.server_map_status.configure(text=text)
        allowed = self._scan_allowed(data)
        busy = self._scan_busy(data)
        if hasattr(self, "challenge_btn"):
            self.challenge_btn.configure(state="normal" if allowed else "disabled")
        if hasattr(self, "cancel_scan_btn"):
            self.cancel_scan_btn.configure(state="normal" if busy or allowed else "disabled")
        self._show_server_reference(data.get("map_id") or "")

    def _show_server_reference(self, map_id):
        if not map_id:
            return
        path = os.path.join(self.runs, "_distributed", "maps", str(map_id), "geometry", "reference.jpg")
        if not os.path.isfile(path):
            if self._zone_photo is None:
                self.zone_pic.configure(image="", text="No server reference yet. Connect, then calibrate on the empty map.")
            return
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return
        avail_w = self.maptab.winfo_width() - 28
        avail_h = self.maptab.winfo_height() - self.zone_pic.winfo_y() - 16
        if avail_w < 120 or avail_h < 120:
            return
        fit = (avail_w, avail_h)
        if stamp == self._zone_mtime and fit == getattr(self, "_zone_fit", None) and self._zone_photo is not None:
            return
        try:
            from PIL import Image, ImageTk
            image = Image.open(path)
            image.thumbnail((avail_w, avail_h))
            photo = ImageTk.PhotoImage(image)
        except Exception:
            try:
                photo = tk.PhotoImage(file=path)
                factor = max(1, (photo.width() + avail_w - 1) // avail_w, (photo.height() + avail_h - 1) // avail_h)
                if factor > 1:
                    photo = photo.subsample(factor, factor)
            except tk.TclError as exc:
                self.zone_pic.configure(image="", text="Could not show the server reference (%s)." % exc)
                return
        self._zone_photo = photo
        self._zone_mtime = stamp
        self._zone_fit = fit
        self.zone_pic.configure(image=self._zone_photo, text="")

    def _build_algo(self):
        bar = tk.Frame(self.algo, bg=BG)
        bar.pack(fill="x", padx=12, pady=(8, 0))
        self.algo_title = tk.Label(bar, text="Waiting for a decision.", bg=BG, fg=TEXT, font=("Segoe UI", 11))
        self.algo_title.pack(anchor="w")
        tk.Label(self.algo, text="A web of the network. Each circle is a slice of that layer: darker means those "
                 "nodes are firing. A darker wire means both ends are active, so the picture shifts as the "
                 "network learns. Gold is the action that was taken. The text under the web is the record the "
                 "network has kept. It is a neural net, so that record is not an equation.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8), wraplength=980, justify="left").pack(anchor="w", padx=12)
        self.canvas = tk.Canvas(self.algo, bg="#f7f5f0", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.learned = self._block(self.algo, "What it has learned", height=8)

    def _build_trouble(self):
        self._trouble_photo = None
        self._trouble_stamp = None
        self._trouble_opened = False
        head = tk.Frame(self.trouble, bg=BG)
        head.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(head, text="Troubleshooting", bg=BG, fg=TEXT, font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(head, text="Where the trainer is reading, the towers from the last game, and that game's warnings.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(12, 0))
        body = tk.Frame(self.trouble, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        self.trouble_pic = tk.Label(left, bg="#10131a", fg=MUTED, text="Waiting for a screenshot of the game field.")
        self.trouble_pic.pack(fill="both", expand=True, padx=(4, 8), pady=4)
        right = tk.Frame(body, bg=BG)
        right.pack(side="right", fill="both", expand=True)
        tk.Label(right, text="Read regions", bg=BG, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.trouble_legend = tk.Text(right, bg="#10131a", fg=TEXT, font=("Consolas", 9),
                                      relief="flat", wrap="word", height=12, highlightthickness=0)
        self.trouble_legend.pack(fill="both", expand=True, pady=(2, 8))
        self.trouble_legend.configure(state="disabled")
        tk.Label(right, text="Last finished game", bg=BG, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.trouble_towers = tk.Text(right, bg="#10131a", fg=TEXT, font=("Consolas", 9),
                                      relief="flat", wrap="word", height=10, highlightthickness=0)
        self.trouble_towers.pack(fill="both", expand=True, pady=(2, 8))
        self.trouble_towers.configure(state="disabled")
        tk.Label(self.trouble, text="Last game warnings", bg=BG, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=12)
        self.trouble_warn = tk.Text(self.trouble, bg="#10131a", fg=WARN, font=("Consolas", 9),
                                    relief="flat", wrap="word", height=12, highlightthickness=0)
        self.trouble_warn.pack(fill="x", padx=12, pady=(2, 10))
        self.trouble_warn.configure(state="disabled")
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")

    def _on_tab_changed(self, _event=None):
        if self.nb.select() == str(self.trouble):
            self._trouble_opened = True
            self._refresh_trouble(force_picture=True)

    def _set_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _refresh_trouble(self, force_picture=False):
        from btd6ai.troubleshoot import collect, read_snapshot
        if not self.running():
            try:
                from btd6ai.config import load_config
                cfg = load_config(os.path.join(ROOT, "config.json"))
                collect(self.runs, extra={"cfg": cfg})
            except Exception:
                pass
        data = read_snapshot(self.runs)
        legend_lines = []
        for row in data.get("legend") or []:
            rect = row.get("rect") or []
            value = row.get("value")
            if value in (None, ""):
                value = "unreadable" if row.get("color") == "red" else "—"
            legend_lines.append("%s  %s  %s  %s" % (
                row.get("color") or "", row.get("name") or "region", rect, value))
        if not legend_lines:
            legend_lines = ["No live read regions have been published yet."]
        self._set_text(self.trouble_legend, "\n".join(legend_lines))
        towers = data.get("tower_lines") or ["No game has finished since the panel started."]
        self._set_text(self.trouble_towers, "\n".join(towers))
        warnings = data.get("warning_lines") or data.get("warnings") or []
        self._set_text(self.trouble_warn, "\n".join(warnings) if warnings else "No warnings from the last game.")
        if self.nb.select() != str(self.trouble) and not force_picture:
            return
        path = data.get("screenshot") or os.path.join(self.runs, "_ui", "troubleshoot.png")
        stamp = None
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            stamp = None
        key = (stamp, self.trouble_pic.winfo_width(), self.trouble_pic.winfo_height(),
               json.dumps(data.get("regions") or [], sort_keys=True),
               json.dumps(data.get("values") or {}, sort_keys=True),
               json.dumps(data.get("legend") or [], sort_keys=True))
        if not force_picture and key == self._trouble_stamp and self._trouble_photo is not None:
            return
        self._paint_trouble_picture(path, data.get("regions") or [])
        self._trouble_stamp = key

    def _paint_trouble_picture(self, path, regions):
        if not path or not os.path.isfile(path):
            self.trouble_pic.configure(image="", text="Waiting for a screenshot of the game field.")
            return
        try:
            from PIL import Image, ImageDraw, ImageTk
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            colors = {
                "cash": (240, 220, 70),
                "lives": (70, 220, 230),
                "round": (240, 240, 240),
                "pops": (240, 150, 50),
                "panel": (220, 70, 200),
                "review": (120, 220, 70),
            }
            for row in regions:
                rect = row.get("rect") or []
                if len(rect) != 4:
                    continue
                x, y, w, h = [int(v) for v in rect]
                color = (220, 70, 70) if row.get("failed") else colors.get(row.get("kind"), (240, 240, 240))
                draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
            avail_w = max(160, self.trouble_pic.winfo_width() - 8)
            avail_h = max(120, self.trouble_pic.winfo_height() - 8)
            image.thumbnail((avail_w, avail_h))
            photo = ImageTk.PhotoImage(image)
        except Exception as exc:
            self.trouble_pic.configure(image="", text="Could not show the field (%s)." % exc)
            return
        self._trouble_photo = photo
        self.trouble_pic.configure(image=photo, text="")

    def _build_term(self):
        bar = tk.Frame(self.term, bg=BG)
        bar.pack(fill="x", padx=8, pady=(6, 0))
        self.term_path = tk.Label(bar, text="", bg=BG, fg=MUTED, font=("Segoe UI", 8))
        self.term_path.pack(side="left")
        self._button(bar, "Clear view", self._clear_term).pack(side="right")
        self.log = tk.Text(self.term, bg="#10131a", fg=TEXT, font=("Consolas", 9),
                           relief="flat", wrap="word", padx=8, pady=6, highlightthickness=0)
        self.log.pack(fill="both", expand=True, padx=8, pady=8)
        self.log.tag_configure("err", foreground=BAD)
        self.log.tag_configure("warn", foreground=WARN)
        self.log.tag_configure("muted", foreground=MUTED)
        self.log.configure(state="disabled")
        self._append_log("Press Start training when Bloons is open. Stop saves the brain after the current action.\n",
                         "muted")

    def _build_discord(self):
        bar = tk.Frame(self.discord, bg=BG)
        bar.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(bar, text="Discord bot", bg=BG, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(side="left")
        self.discord_state = tk.Label(bar, text="off", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.discord_state.pack(side="left", padx=(10, 0))
        self._button(bar, "Clear view", self._clear_discord).pack(side="right")
        row = tk.Frame(self.discord, bg=BG)
        row.pack(fill="x", padx=8, pady=(6, 0))
        self.discord_on_btn = self._button(row, "Turn on", self._discord_on)
        self.discord_on_btn.pack(side="left", padx=(0, 6))
        self.discord_off_btn = self._button(row, "Turn off", self._discord_off)
        self.discord_off_btn.pack(side="left")
        self.discord_off_btn.configure(state="disabled")
        tk.Label(self.discord, text="Starts discord_bot.py in this window. Its prints show below. "
                 "Fill in discord_bot.json before turning it on. builds_channel_id is the score and summary channel. "
                 "Closing this window, or stopping it with Ctrl+C, turns the bot off.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8), wraplength=980, justify="left").pack(
            anchor="w", padx=12, pady=(4, 0))
        self.discord_log = tk.Text(self.discord, bg="#10131a", fg=TEXT, font=("Consolas", 9),
                                   relief="flat", wrap="word", padx=8, pady=6, highlightthickness=0)
        self.discord_log.pack(fill="both", expand=True, padx=8, pady=8)
        self.discord_log.tag_configure("err", foreground=BAD)
        self.discord_log.tag_configure("warn", foreground=WARN)
        self.discord_log.tag_configure("muted", foreground=MUTED)
        self.discord_log.configure(state="disabled")
        self._append_discord("Turn on to start the Discord bot.\n", "muted")

    # ---------------------------------------------------------------- window size
    def _place_on_monitor(self):
        """Open on a secondary monitor, as large as that screen allows without stretching the layout.

        The only monitor is used when there is no second one. Dragging the window later rescales the contents."""
        from btd6ai import winutil
        area = winutil.panel_area()
        if not area:
            self.minsize(1100, 760)
            self.geometry("%dx%d" % (DESIGN_W, DESIGN_H))
            return
        left, top = area["left"], area["top"]
        avail_w = max(640, area["right"] - left - 16)
        avail_h = max(480, area["bottom"] - top - 16)
        aspect = DESIGN_W / float(DESIGN_H)
        if avail_w / float(avail_h) > aspect:
            height = avail_h
            width = int(round(height * aspect))
        else:
            width = avail_w
            height = int(round(width / aspect))
        width = max(640, min(width, avail_w))
        height = max(480, min(height, avail_h))
        self.update_idletasks()
        # The Actions list sits under the board. Grow down so that list is on screen,
        # still inside this monitor, without widening past the design shape.
        need = self.winfo_reqheight()
        if need > height:
            height = min(need, avail_h)
        x = left + max(0, (area["right"] - left - width) // 2)
        y = top + max(0, (area["bottom"] - top - height) // 2)
        self.minsize(min(720, avail_w), min(480, avail_h))
        winutil.place_window(self, x, y, width, height)

    def _remember_metrics(self):
        """The font sizes and wrap widths the widgets were built with, before any scaling."""
        self._font_base = []
        self._wrap_base = []

        def walk(widget):
            for child in widget.winfo_children():
                walk(child)
            parsed = None
            try:
                parsed = _parse_font(widget.cget("font"))
            except tk.TclError:
                parsed = None
            if parsed:
                self._font_base.append((widget, parsed))
            try:
                # Tk hands this back as its own object, which int() will not accept.
                raw = widget.cget("wraplength")
                wrap = int(float(str(raw))) if str(raw).strip() else 0
            except (tk.TclError, ValueError, TypeError):
                wrap = 0
            if wrap > 0:
                self._wrap_base.append((widget, wrap))

        walk(self)

    def _on_configure(self, event):
        if event.widget is not self:
            return
        if self._scale_job is not None:
            self.after_cancel(self._scale_job)
        self._scale_job = self.after(60, self._apply_scale)

    def _apply_scale(self):
        """Size fonts and wrapping from how big this window is compared with the layout it was designed for."""
        self._scale_job = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 200 or height < 200:
            return
        scale = min(width / float(DESIGN_W), height / float(DESIGN_H))
        scale = max(0.72, min(scale, 1.8))
        if abs(scale - self._ui_scale) < 0.03:
            return
        self._ui_scale = scale
        for widget, (family, size, weight) in self._font_base:
            try:
                px = max(7, int(round(size * scale)))
                widget.configure(font=(family, px, weight) if weight else (family, px))
            except tk.TclError:
                pass
        for widget, wrap in self._wrap_base:
            try:
                widget.configure(wraplength=max(80, int(round(wrap * scale))))
            except tk.TclError:
                pass
        try:
            pad_y = max(4, int(round(6 * scale)))
            pad_x = max(8, int(round(14 * scale)))
            tab = max(8, int(round(9 * scale)))
            box = max(8, int(round(10 * scale)))
            style = ttk.Style(self)
            style.configure("TNotebook.Tab", padding=(pad_x, pad_y), font=("Segoe UI", tab))
            style.configure("TCombobox", font=("Segoe UI", box))
        except tk.TclError:
            pass
        if self._net_acts:
            self._draw_web()

    def _on_canvas(self, event):
        if event.widget is not self.canvas or not self._net_key:
            return
        if abs(event.width - getattr(self, "_net_w", 0)) + abs(event.height - getattr(self, "_net_h", 0)) < 16:
            return
        self._net_w, self._net_h = event.width, event.height
        self._draw_web()

    # ---------------------------------------------------------------- ticking
    def _tick(self):
        try:
            livefeed.touch_heartbeat(self.runs)
            self._drain_web_queue()
            self._drain_log_queue()
            self._refresh_brains()
            self._read_switch()
            self._read_remote()
            self._read_live()
            self._read_dist()
            self._sync_idle_link()
            self._show_activity()
            self._read_note()
            self._show_actions()
            self._read_log()
            self._drain_discord()
            if self.nb.select() == str(self.algo):
                self._paint_net()
            if self.nb.select() == str(self.trouble):
                self._refresh_trouble()
            elif self._trouble_opened:
                self._refresh_trouble(force_picture=False)
            if self.nb.select() == str(self.maptab):
                self._sync_map_mode()
                if hasattr(self, "dist_on") and self.dist_on.get():
                    self._read_server_map()
                else:
                    self._show_zone_still()
                    self._read_sweep()
        except Exception as exc:
            self.conn.configure(text="panel error: %s" % exc, fg=BAD)
        self.after(500, self._tick)

    def _trainer_age(self):
        ts = self.live.get("ts")
        if not ts:
            return None
        return max(0.0, time.time() - float(ts))

    def _worker_alive(self):
        return self._worker is not None and self._worker.is_alive()

    def _trainer_fresh(self):
        if self._worker_alive():
            return True
        age = livefeed.presence_age(self.runs)
        if age is not None and age < 3:
            return True
        age = self._trainer_age()
        return age is not None and age < 20

    def _refresh_brains(self):
        now = time.time()
        if now - self._brains_at < 8 and self._brains:
            return
        self._brains_at = now
        self._brains = brains.list_brains(self.runs)
        names = [b["run"] for b in self._brains]
        current_default = self.default_box.get()
        current_map = self.map_box.get()
        self.default_box["values"] = names
        self.map_box["values"] = names
        if current_default in names:
            self.default_box.set(current_default)
        elif not current_default:
            saved = brains.get_default(self.runs)
            if saved in names:
                self.default_box.set(saved)
        if current_map in names:
            self.map_box.set(current_map)
        self._show_default_meta()

    def _show_default_meta(self):
        name = self.default_box.get()
        found = next((b for b in self._brains if b["run"] == name), None)
        saved = brains.get_default(self.runs)
        if not name:
            text = "No default set." if not saved else "Saved default: %s" % saved
        elif found and found["episodes"] is not None:
            text = "%s games in this brain%s" % (found["episodes"], "" if saved == name else "  (not the saved default yet)")
        else:
            text = ""
        self.default_meta.configure(text=text)

    def _read_live(self):
        path = os.path.join(self.runs, "_ui", "live.json")
        if not os.path.isfile(path):
            self._connection()
            return
        try:
            import json
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        if not livefeed.live_is_current(data, livefeed.status_floor(self.runs)):
            self._connection()
            return
        self.live = data
        self._connection()
        if data.get("ts") == self._seen_ts:
            return
        self._seen_ts = data.get("ts")
        self._fill_main(data)
        if not self._explore_seeded:
            self._seed_explore(data)
        run = data.get("run")
        if run and run in self.map_box["values"] and not self.map_box.get():
            self.map_box.set(run)

    def _connection(self):
        age = self._trainer_age()
        paused = os.path.isfile(livefeed.pause_path(self.runs))
        state = connection_state(self._worker_alive(), livefeed.presence_age(self.runs), age, paused)
        self.pause_btn.configure(text="Resume" if paused else "Pause")
        owned = self._worker_alive()
        external = (not owned) and state in ("running", "live", "paused")
        scanning = False
        if hasattr(self, "dist_on") and self.dist_on.get():
            scanning = self._scan_busy()
        if owned or external or scanning:
            self.start_btn.configure(state="disabled")
        else:
            self.start_btn.configure(state="normal")
        if self._train_error and not owned:
            self.conn.configure(text="stopped: %s" % self._train_error, fg=BAD)
            return
        if state == "paused":
            self.conn.configure(text="paused", fg=WARN)
        elif state == "live":
            self.conn.configure(text="live", fg=GOOD)
        elif state == "running":
            self.conn.configure(text="running", fg=GOOD)
        elif state == "stale":
            self.conn.configure(text="last update %ds ago" % int(age), fg=MUTED)
        else:
            self.conn.configure(text="not running", fg=MUTED)

    def _fill_main(self, data):
        label = data.get("label") or data.get("run") or "No map is running."
        phase = data.get("phase") or ""
        self.map_label.configure(text="%s    %s" % (label, phase))
        eps = data.get("epsilon")
        explore = "—" if eps is None else "%.0f%%" % (100 * float(eps))
        money = data.get("money")
        rounds = data.get("round")
        cap = data.get("max_round")
        values = {
            "episode": data.get("episode", "—"),
            "explore": explore,
            "round": "—" if rounds is None else ("%s/%s" % (rounds, cap) if cap else rounds),
            "lives": data.get("lives", "—"),
            "money": "—" if money is None else "$%s" % format(int(money), ","),
            "best": data.get("best", "—"),
            "avg": data.get("avg10", "—"),
            "wins": data.get("wins", "—"),
            "loss": data.get("loss") if data.get("loss") != "" else "—",
            "replay": data.get("replay", "—"),
            "tried": "—" if not data.get("n_actions") else "%s/%s" % (data.get("tried", 0), data.get("n_actions")),
        }
        for key, text in values.items():
            self.stat[key].configure(text=str(text))
        reason = data.get("reason") or ""
        did = data.get("detail") or data.get("did") or "—"
        reward = data.get("step_reward")
        extra = ""
        if reward not in (None, 0, 0.0):
            extra = "\nround score %+.2f" % float(reward)
        disabled = data.get("disabled") or []
        if disabled:
            extra += "\ndisabled: " + ", ".join(str(x) for x in disabled)
        self._set_text(self.did, ("%s\n%s" % (reason, did)).strip() + extra)
        lines = []
        for i, item in enumerate(data.get("want") or [], 1):
            lines.append("%d.  %-44s  %6s" % (i, item.get("desc", ""), item.get("q", "")))
        self._set_text(self.want, "\n".join(lines) or "—")
        recent = data.get("recent") or []
        self._set_text(self.score_box, data.get("last_score") or "—")
        self._set_text(self.learned, data.get("learned") or "—")
        self._set_text(self.recent, "  ".join(str(x) for x in recent) or "—")
        self._set_text(self.board, data.get("towers") or "—")
        title = data.get("did") or "Waiting for a decision."
        if reason:
            title = "%s  ·  %s" % (reason, title)
        self.algo_title.configure(text=title)

    def _read_note(self):
        """The saving-up note that used to open in its own window."""
        try:
            with open(self._note_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            text = ""
        if text == self._note_seen:
            return
        self._note_seen = text
        from btd6ai.notewindow import split_note
        head, body, colour = split_note(text)
        self.note_head.configure(text=head, fg=colour)
        self.note_body.configure(text=body)

    def _load_saved_hero(self):
        from btd6ai.heroes import hero_by_id
        saved = brains.read_settings(self.runs)
        hero = hero_by_id(saved.get("hero_name")) or hero_by_id("silas")
        self.hero_box.set(hero["label"])
        on = saved.get("hero_enabled", True)
        if isinstance(on, str):
            on = on.strip().lower() not in ("0", "false", "no", "off")
        self.hero_on.set(bool(on))

    def _apply_hero(self):
        from btd6ai.heroes import hero_by_label
        hero = hero_by_label(self.hero_box.get())
        if hero is None:
            messagebox.showerror("Hero", "Pick a hero from the list.")
            return
        on = bool(self.hero_on.get())
        brains.write_settings(self.runs, {"hero_name": hero["id"], "hero_enabled": on})
        state = "on" if on else "off"
        self.hero_note.configure(text="%s is %s. Applies the next time training starts." % (hero["label"], state))

    def _load_saved_explore(self):
        saved = brains.read_settings(self.runs)
        if not saved:
            return
        self._seed_explore({"eps_hold": saved.get("eps_hold_episodes"), "eps_decay": saved.get("eps_decay_episodes"),
                            "eps_start": saved.get("eps_start"), "eps_end": saved.get("eps_end")})

    def _seed_explore(self, data):
        saved = brains.read_settings(self.runs)
        def put(box, key, fallback):
            box.delete(0, "end")
            box.insert(0, str(saved.get(key, data.get(fallback, ""))))
        if saved.get("eps_hold_episodes") is None and data.get("eps_hold") is None:
            return
        put(self.hold, "eps_hold_episodes", "eps_hold")
        put(self.decay, "eps_decay_episodes", "eps_decay")
        start = saved.get("eps_start", data.get("eps_start"))
        floor = saved.get("eps_end", data.get("eps_end"))
        if start is not None:
            self.start.delete(0, "end")
            self.start.insert(0, str(int(round(100 * float(start)))))
        if floor is not None:
            self.floor.delete(0, "end")
            self.floor.insert(0, str(int(round(100 * float(floor)))))
        self._explore_seeded = True

    # ---------------------------------------------------------------- algorithm picture
    def _paint_net(self):
        if not livefeed.live_is_current(self.live, livefeed.status_floor(self.runs)):
            return
        path = os.path.join(self.runs, "_ui", "act.npz")
        layers = self.live.get("layers") or []
        if not layers or not os.path.isfile(path):
            return
        try:
            with np.load(path) as z:
                acts = [np.array(z["a%d" % i]) for i in range(len(layers)) if "a%d" % i in z.files]
                chosen = int(z["chosen"]) if "chosen" in z.files else -1
        except Exception:
            return
        if [int(a.shape[0]) for a in acts] != [int(n) for n in layers]:
            return
        self._net_key = tuple(int(n) for n in layers)
        self._net_acts = acts
        self._net_chosen = chosen
        self._draw_web()

    def _draw_web(self):
        from btd6ai.netdraw import scene
        acts = self._net_acts
        if not acts:
            return
        width = max(self.canvas.winfo_width(), 400)
        height = max(self.canvas.winfo_height(), 240)
        drawn = scene(acts, self._net_chosen, width, height)
        label = max(8, int(round(9 * self._ui_scale)))
        small = max(7, int(round(8 * self._ui_scale)))
        self.canvas.delete("all")
        self.canvas.configure(bg=drawn["bg"])
        for edge in drawn["edges"]:
            g = int(edge["gray"])
            color = "#%02x%02x%02x" % (g, g, g)
            self.canvas.create_line(edge["x1"], edge["y1"], edge["x2"], edge["y2"],
                                    fill=color, width=int(edge["width"]))
        for node in drawn["nodes"]:
            r = node["r"]
            self.canvas.create_oval(node["x"] - r, node["y"] - r, node["x"] + r, node["y"] + r,
                                    fill=node["fill"], outline=node["outline"], width=node["width"])
        for arrow in drawn["arrows"]:
            self.canvas.create_polygon(*[v for pt in arrow["pts"] for v in pt],
                                      fill=arrow["fill"], outline=arrow["fill"])
        for item in drawn["labels"]:
            self.canvas.create_text(item["x"], item["y"], text=item["text"], fill="#333333",
                                    font=("Segoe UI", label if item["size"] >= 14 else small))

    # ---------------------------------------------------------------- terminal
    def _clear_term(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._log_lines = 0

    def _append_log(self, text, tag=None):
        if not text:
            return
        self.log.configure(state="normal")
        for line in text.splitlines(True):
            use = tag
            low = line.lower()
            if tag is None:
                if "error" in low or "traceback" in low or "exception" in low:
                    use = "err"
                elif "warning" in low:
                    use = "warn"
            self.log.insert("end", line, use or ())
            self._log_lines += 1
        if self._log_lines > 2000:
            self.log.delete("1.0", "400.0")
            self._log_lines -= 400
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_discord(self):
        self.discord_log.configure(state="normal")
        self.discord_log.delete("1.0", "end")
        self.discord_log.configure(state="disabled")
        self._discord_lines = 0

    def _append_discord(self, text, tag=None):
        if not text:
            return
        try:
            self.discord_log.configure(state="normal")
        except tk.TclError:
            return
        for line in text.splitlines(True):
            use = tag
            low = line.lower()
            if tag is None:
                if "error" in low or "traceback" in low or "exception" in low or "refused" in low:
                    use = "err"
                elif "warning" in low:
                    use = "warn"
            self.discord_log.insert("end", line, use or ())
            self._discord_lines += 1
        if self._discord_lines > 2000:
            self.discord_log.delete("1.0", "400.0")
            self._discord_lines -= 400
        self.discord_log.see("end")
        self.discord_log.configure(state="disabled")

    def _discord_alive(self):
        proc = self._discord_proc
        return proc is not None and proc.poll() is None

    def _discord_on(self):
        if self._discord_alive():
            return
        script = os.path.join(ROOT, "discord_bot.py")
        if not os.path.isfile(script):
            self._append_discord("discord_bot.py is not in this folder.\n", "err")
            return
        self._append_discord("— starting discord_bot.py —\n", "muted")
        flags = {}
        if os.name == "nt":
            flags["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            env = os.environ.copy()
            env["BTD6_FROM_UI"] = "1"
            env["BTD6_UI_PID"] = str(os.getpid())
            proc = subprocess.Popen(
                [sys.executable, "-u", script],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                **flags,
            )
        except OSError as exc:
            self._append_discord("Could not start the bot: %s\n" % exc, "err")
            return
        self._discord_proc = proc
        _arm_bot_shutdown()
        _remember_bot(proc)
        threading.Thread(target=self._discord_read, args=(proc,), name="btd6-discord", daemon=True).start()
        self.discord_on_btn.configure(state="disabled")
        self.discord_off_btn.configure(state="normal")
        self.discord_state.configure(text="on", fg=GOOD)

    def _discord_read(self, proc):
        try:
            for line in proc.stdout:
                self._discord_queue.put(line)
        except Exception as exc:
            self._discord_queue.put("reader stopped: %s\n" % exc)
        code = proc.poll()
        if code is None:
            try:
                code = proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = proc.poll()
        self._discord_queue.put(("exit", code))

    def _discord_off(self):
        proc = self._discord_proc
        if proc is None or proc.poll() is not None:
            return
        _kill_discord(proc)
        self._discord_proc = None
        try:
            self._append_discord("— turning the bot off —\n", "muted")
        except tk.TclError:
            pass

    def _drain_discord(self):
        while True:
            try:
                item = self._discord_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple) and item and item[0] == "exit":
                code = item[1]
                self._append_discord("— bot stopped (%s) —\n" % code, "muted")
                if self._discord_proc is not None and self._discord_proc.poll() is not None:
                    self._discord_proc = None
                self.discord_on_btn.configure(state="normal")
                self.discord_off_btn.configure(state="disabled")
                self.discord_state.configure(text="off", fg=MUTED)
                continue
            self._append_discord(item)
        alive = self._discord_alive()
        if alive:
            self.discord_on_btn.configure(state="disabled")
            self.discord_off_btn.configure(state="normal")
            self.discord_state.configure(text="on", fg=GOOD)

    def _read_log(self):
        path = self.live.get("log") or self._newest_log()
        if not path:
            return
        if path != self._log_path:
            self._log_path = path
            cuts = (self._session or {}).get("logs") or {}
            try:
                self._log_pos = int(cuts.get(path, 0))
            except (TypeError, ValueError):
                self._log_pos = 0
            self.term_path.configure(text=path)
            if self._log_pos:
                self._append_log("\n— new session —\n", "muted")
            else:
                self._append_log("\n— %s —\n" % path, "muted")
        try:
            size = os.path.getsize(path)
        except OSError:
            return
        if size < self._log_pos:
            self._log_pos = 0
        if size == self._log_pos:
            return
        if size - self._log_pos > 80000:
            self._log_pos = size - 80000
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self._log_pos)
                chunk = f.read()
                self._log_pos = f.tell()
        except OSError:
            return
        self._append_log(chunk)

    def _newest_log(self):
        best, stamp = None, -1
        root = self.runs
        if not os.path.isdir(root):
            return None
        for name in os.listdir(root):
            path = os.path.join(root, name, "train.log")
            if not os.path.isfile(path):
                continue
            try:
                mt = os.path.getmtime(path)
            except OSError:
                continue
            if mt > stamp:
                best, stamp = path, mt
        return best

    # ---------------------------------------------------------------- buttons
    def _selected(self, box):
        name = (box.get() or "").strip()
        return name or None

    def _set_default(self):
        name = self._selected(self.default_box)
        if not name:
            messagebox.showinfo("Default algorithm", "Pick a saved brain first.")
            return
        brains.set_default(self.runs, name)
        livefeed.send_command(self.runs, {"op": "set_default", "run": name})
        self._show_default_meta()
        self.conn.configure(text="default set to %s" % name, fg=GOOD)

    def _reseed(self):
        src = brains.get_default(self.runs) or self._selected(self.default_box)
        dst = self._selected(self.map_box) or self.live.get("run")
        if not src or not dst:
            messagebox.showinfo("Foundation", "Set a default algorithm, and pick the map that should receive it.")
            return
        if src == dst:
            messagebox.showinfo("Foundation", "Pick a different brain as the default. A map cannot be founded on itself.")
            return
        if not messagebox.askyesno(
                "Replace this map's brain",
                "Copy %s into %s?\n\nThis map's prices and spot notes stay. Its replay memory is cleared and "
                "it will explore again. The old network is kept as model.npz.before_reseed." % (src, dst)):
            return
        if self._trainer_fresh() and dst == self.live.get("run"):
            livefeed.send_command(self.runs, {"op": "reseed", "run": src})
            self.conn.configure(text="foundation loads after this game", fg=ACCENT)
            return
        flag = os.path.join(self.runs, dst, "reseed.flag")
        try:
            with open(flag, "w", encoding="utf-8") as f:
                f.write(src)
        except OSError as exc:
            messagebox.showerror("Foundation", "Could not write the request: %s" % exc)
            return
        messagebox.showinfo("Foundation", "Saved. The next time that map's trainer starts, it will copy %s." % src)

    def _apply_explore(self):
        try:
            hold = int(float(self.hold.get()))
            decay = int(float(self.decay.get()))
            start = float(self.start.get()) / 100.0
            floor = float(self.floor.get()) / 100.0
        except ValueError:
            messagebox.showerror("Exploration", "Hold, ease, start and floor need to be numbers.")
            return
        if not (0 <= floor <= start <= 1) or decay < 1 or hold < 0:
            messagebox.showerror("Exploration", "Start % should be at least the floor, and the ease needs at least 1 game.")
            return
        cmd = {"op": "explore", "eps_hold_episodes": hold, "eps_decay_episodes": decay,
               "eps_start": round(start, 4), "eps_end": round(floor, 4)}
        brains.write_settings(self.runs, cmd)
        livefeed.send_command(self.runs, cmd)
        self.conn.configure(text="exploration updated", fg=GOOD)

    def _restart_explore(self):
        if not self._trainer_fresh():
            messagebox.showinfo("Exploration", "The trainer is not running, so there is no schedule to restart.")
            return
        livefeed.send_command(self.runs, {"op": "restart_explore"})
        self.conn.configure(text="exploration restarts after this game", fg=ACCENT)

    def _toggle_pause(self):
        path = livefeed.pause_path(self.runs)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                return
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write("1")
        self._connection()

    def _drop_queued_stops(self):
        inbox = os.path.join(self.runs, "_ui", "inbox")
        if not os.path.isdir(inbox):
            return
        for name in os.listdir(inbox):
            path = os.path.join(inbox, name)
            try:
                with open(path, encoding="utf-8") as f:
                    item = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(item, dict) and item.get("op") == "stop":
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _clear_boards(self):
        for lab in self.stat.values():
            lab.configure(text="—")
        self._set_text(self.did, "—")
        self._set_text(self.want, "—")
        self._set_text(self.score_box, "—")
        self._set_text(self.learned, "—")
        self._set_text(self.recent, "—")
        self._set_text(self.board, "—")
        self._set_text(self.actions_box, "—")
        self.algo_title.configure(text="Waiting for a decision.")
        self.canvas.delete("all")
        self._net_key = None
        self._net_acts = None
        self._net_chosen = -1
        self._seen_ts = None
        self.live = {}

    def _reset_view(self):
        """Drop the previous session's numbers, decisions and log lines."""
        self._clear_boards()
        from btd6ai import actions
        actions.clear()
        self._actions_shown = None
        self.map_label.configure(text="Starting a new session.")
        self._clear_term()
        self._log_path = None
        self._log_pos = 0
        self._append_log("— training started —\n", "muted")

    def _sync_idle_link(self):
        """Hold the server session while the panel is open and training is not running."""
        want = bool(getattr(self, "dist_on", None) and self.dist_on.get()) and not self.running()
        link = getattr(self, "_idle_link", None)
        alive = link is not None and link.thread is not None and link.thread.is_alive()
        if want and not alive:
            from btd6ai.dist.link import IdleLink
            self._idle_link = IdleLink(self.runs, os.path.join(ROOT, "config.json"))
            self._idle_link.start()
        elif not want and link is not None:
            self._stop_idle_link()

    def _stop_idle_link(self):
        link = getattr(self, "_idle_link", None)
        self._idle_link = None
        if link is not None:
            link.stop_link()

    def _kill_latched(self):
        path = os.path.join(self.runs, "_distributed", "kill.latch")
        return os.path.isfile(path)

    def _idle_map_note(self):
        data = livefeed._read_json(livefeed.switch_path(self.runs))
        if isinstance(data, dict) and data.get("message"):
            return str(data.get("message"))
        return "Switching stops training. A different map is swept for tower spots."

    def _show_activity(self):
        """Keep the map line under the selectors showing what the trainer is doing."""
        if not hasattr(self, "switch_note"):
            return
        text = ""
        color = ACCENT
        if self._kill_latched():
            text = ("Kill switch is latched. Clear it from the server or this PC, then press Resume. "
                    "No tower will be placed until then.")
            color = BAD
        elif hasattr(self, "dist_on") and self.dist_on.get():
            path = os.path.join(self.runs, "_ui", "dist_status.json")
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = {}
            if isinstance(data, dict) and data.get("activity") and (self.running() or data.get("connected") or data.get("connection") not in (None, "", "stopped")):
                text = str(data.get("activity"))
                if data.get("kill_latched") or data.get("paused") or not data.get("connected"):
                    color = WARN
                else:
                    color = GOOD
            elif self.live.get("phase"):
                text = str(self.live.get("label") or "") + "  " + str(self.live.get("phase"))
        elif self.running() and self.live.get("phase"):
            text = "%s  %s" % (self.live.get("label") or self.live.get("run") or "Training", self.live.get("phase"))
            color = GOOD
        if not text:
            if getattr(self, "_activity_shown", False):
                self.switch_note.configure(text=self._idle_map_note(), fg=ACCENT)
                self._activity_shown = False
            return
        if text == getattr(self, "_activity_text", None) and color == getattr(self, "_activity_color", None):
            return
        self._activity_text = text
        self._activity_color = color
        self._activity_shown = True
        self.switch_note.configure(text=text, fg=color)

    def _start(self):
        if self._switching:
            self.conn.configure(text="still switching maps", fg=WARN)
            return
        if hasattr(self, "dist_on") and self.dist_on.get() and self._scan_busy():
            self.conn.configure(text="finish or cancel the calibration before starting a game", fg=WARN)
            return
        self._stop_idle_link()
        if hasattr(self, "dist_on") and self.dist_on.get() and self._kill_latched():
            self._sync_idle_link()
            text = ("Kill switch is latched. Clear it from the server or this PC, then press Resume. "
                    "No tower will be placed until then.")
            self.switch_note.configure(text=text, fg=BAD)
            self.conn.configure(text="kill latched", fg=BAD)
            return
        if self._worker_alive():
            return
        if livefeed.presence_age(self.runs) is not None and livefeed.presence_age(self.runs) < 3:
            self.conn.configure(text="a trainer is already running", fg=WARN)
            return
        self._train_error = None
        self._drop_queued_stops()
        pause = livefeed.pause_path(self.runs)
        if os.path.isfile(pause):
            try:
                os.remove(pause)
            except OSError:
                pass
        self._session = livefeed.begin_session(self.runs)
        self._reset_view()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._train_thread, name="btd6-train")
        self._worker.start()
        self.start_btn.configure(state="disabled")
        self.conn.configure(text="running", fg=GOOD)

    def _train_thread(self):
        try:
            import train
            train.run_training(self._stop_event, runs=self.runs, config=os.path.join(ROOT, "config.json"))
        except Exception as exc:
            self._train_error = exc
            self._append_from_thread(traceback.format_exc())

    def _append_from_thread(self, text):
        """The training thread must not touch the text widget. The tick drains this queue."""
        with self._log_lock:
            self._log_queue.append(text)

    def running(self):
        age = livefeed.presence_age(self.runs)
        return self._worker_alive() or (age is not None and age < 3)

    def _read_remote(self):
        """Start, stop, and shutdown from the Discord bot. Runs on the window thread."""
        for cmd in livefeed.take_remote(self.runs):
            op = str(cmd.get("op") or "")
            if op == "start":
                self._start()
            elif op == "stop":
                self._stop()
            elif op == "kill":
                self._kill_from_remote()
                return

    def _kill_from_remote(self):
        """Stop the mouse, close this window, then end the process."""
        self._append_log("Discord emergency stop. Closing the trainer.\n", "err")
        self.conn.configure(text="shutting down", fg=BAD)
        if self._stop_event is not None:
            self._stop_event.set()
        try:
            livefeed.send_command(self.runs, {"op": "stop"})
        except OSError:
            pass
        threading.Thread(target=self._hard_exit, name="btd6-kill", daemon=True).start()
        try:
            self.destroy()
        except tk.TclError:
            os._exit(0)

    def _hard_exit(self):
        time.sleep(2.5)
        os._exit(0)

    def request_start(self):
        self.web_submit(self._start)

    def request_stop(self):
        self.web_submit(self._stop)

    def request_switch(self, slug, mode_id):
        self.web_submit(lambda: self._begin_switch(slug, mode_id, confirm=False))

    def web_submit(self, fn):
        """The phone page calls this off the Tk thread. The tick runs it on the window thread."""
        with self._log_lock:
            self._web_queue.append(fn)

    def _drain_web_queue(self):
        with self._log_lock:
            jobs = self._web_queue[:]
            self._web_queue.clear()
        for fn in jobs:
            try:
                fn()
            except Exception as exc:
                self._append_log("phone: %s\n" % exc, "err")

    def _start_web(self):
        try:
            from btd6ai import webpanel
            info = webpanel.serve(self.runs, self)
        except ImportError:                       # this PC does not use the phone page: webpanel.py is not installed
            self.phone.configure(text="Phone page: not installed on this PC.", fg=MUTED)
            return
        except OSError as exc:
            self.phone.configure(text="Phone page did not start: %s" % exc, fg=BAD)
            self._append_log("Phone page did not start: %s\n" % exc, "err")
            return
        self.phone.configure(
            text="Phone, same Wi-Fi. Type http:// exactly (not https):\n%s\nPassword: %s"
                 % (info["url"], info["password"]))
        self._append_log("Phone page %s\nPassword %s\nType http:// on the phone, not https. "
                         "Leave this window open. The page stops when the window closes.\n"
                         % (info["url"], info["password"]), "muted")

    def _drain_log_queue(self):
        with self._log_lock:
            pending = self._log_queue[:]
            self._log_queue.clear()
        for text in pending:
            self._append_log(text, "err")

    def _selected_play(self):
        slug = self._slug_by_label.get((self.play_map.get() or "").strip())
        mode_id = self._mode_by_label.get((self.play_mode.get() or "").strip())
        return slug, mode_id

    def _switch_map(self):
        slug, mode_id = self._selected_play()
        self._begin_switch(slug, mode_id, confirm=True)

    def _begin_switch(self, slug, mode_id, confirm=True):
        from btd6ai import mapswitch
        if self._switching:
            self.conn.configure(text="already switching maps", fg=WARN)
            return
        if not slug or not mode_id:
            self.conn.configure(text="pick a map and a mode", fg=WARN)
            return
        modes = mapswitch.catalog()[1]
        found = next((item for item in modes if item["id"] == mode_id), None)
        if found and not found["supported"]:
            self.conn.configure(text="%s is not set up to be played by the bot yet" % found["name"], fg=WARN)
            return
        name = self._label_by_slug.get(slug, slug)
        mode_name = self._label_by_mode.get(mode_id, mode_id)
        if confirm and not messagebox.askyesno(
                "Switch map",
                "Stop training and take the mouse to open %s (%s)?\n\n"
                "If this is a different map, the bot sweeps where towers can stand. "
                "A saved brain for that map is used. A new one is created from the default algorithm "
                "the next time you press Start." % (name, mode_name)):
            return
        if self.running():
            self._stop()
        self._switching = True
        self._switch_stop = threading.Event()
        self._clear_boards()
        self.map_label.configure(text="Switching to %s…" % name)
        self.switch_note.configure(text="Stopping the trainer, then opening the map.", fg=ACCENT)
        mapswitch._write_switch(self.runs, phase="working", message="Stopping the trainer, then opening the map.",
                                ok=False, map_name=name, mode_name=mode_name)
        self._switch_seen = None
        threading.Thread(target=self._switch_thread, args=(slug, mode_id), name="btd6-switch",
                         daemon=True).start()

    def _switch_thread(self, slug, mode_id):
        from btd6ai import mapswitch
        from btd6ai.envbase import UserStop
        try:
            deadline = time.time() + 120
            while time.time() < deadline:
                if self._switch_stop is not None and self._switch_stop.is_set():
                    mapswitch._write_switch(self.runs, phase="error", message="Map switch cancelled.", ok=False)
                    return
                age = livefeed.presence_age(self.runs)
                if not self._worker_alive() and (age is None or age >= 3):
                    break
                time.sleep(0.25)
            else:
                mapswitch._write_switch(self.runs, phase="error",
                                       message="The trainer did not stop, so the map was not changed.", ok=False)
                return
            mapswitch.switch(
                os.path.join(ROOT, "config.json"), self.runs, slug, mode_id,
                stop_check=lambda: self._switch_stop is not None and self._switch_stop.is_set(),
                on_status=lambda msg: self._append_from_thread(msg + "\n"))
        except UserStop:
            self._append_from_thread("map switch cancelled\n")
        except Exception as exc:
            self._append_from_thread("map switch: %s\n" % exc)
            try:
                mapswitch._write_switch(self.runs, phase="error", message=str(exc), ok=False)
            except Exception:
                pass
        finally:
            self._switching = False

    def _read_switch(self):
        data = livefeed._read_json(livefeed.switch_path(self.runs))
        if not data or data.get("ts") == self._switch_seen:
            return
        self._switch_seen = data.get("ts")
        phase = data.get("phase") or ""
        color = GOOD if phase == "done" else (BAD if phase == "error" else ACCENT)
        self.switch_note.configure(text=data.get("message") or "", fg=color)
        if data.get("map_name") and data["map_name"] in self._slug_by_label:
            self.play_map.set(data["map_name"])
        if data.get("mode_name") and data["mode_name"] in self._mode_by_label:
            self.play_mode.set(data["mode_name"])
        if phase == "working":
            self.map_label.configure(text=data.get("message") or "Switching map…")
        elif phase == "done" and data.get("label"):
            if not livefeed.live_is_current(self.live, livefeed.status_floor(self.runs)):
                self._clear_boards()
                self.map_label.configure(text=data["label"])
        self._activity_shown = False

    def _spin_int(self, box, lo, hi, fallback):
        try:
            value = int(float(str(box.get()).strip()))
        except (ValueError, tk.TclError):
            return fallback
        return max(lo, min(hi, value))

    def _show_zone_still(self):
        from btd6ai.mapswitch import current, load_config
        from btd6ai.slotscan import ensure_zone_still
        try:
            slug = current(load_config(os.path.join(ROOT, "config.json")))[0]
        except (OSError, ValueError):
            slug = None
        path = ensure_zone_still(slug) if slug else None
        if not path:
            if self._zone_photo is None:
                self.zone_pic.configure(image="", text="No picture yet. Open the map and press Sweep the map.")
            return
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return
        avail_w = self.maptab.winfo_width() - 28
        avail_h = self.maptab.winfo_height() - self.zone_pic.winfo_y() - 16
        if avail_w < 120 or avail_h < 120:
            return
        fit = (avail_w, avail_h)
        if stamp == self._zone_mtime and fit == getattr(self, "_zone_fit", None) and self._zone_photo is not None:
            return
        try:
            photo = tk.PhotoImage(file=path)
            full = (photo.width(), photo.height())
            factor = max(1, (photo.width() + avail_w - 1) // avail_w, (photo.height() + avail_h - 1) // avail_h)
            if factor > 1:
                photo = photo.subsample(factor, factor)
        except tk.TclError as exc:
            self.zone_pic.configure(image="", text="Could not show the map picture (%s)." % exc)
            return
        self._zone_photo = photo
        self._zone_mtime = stamp
        self._zone_fit = fit
        self._zone_factor = factor
        self._zone_full = full
        self._zone_disp = (photo.width(), photo.height())
        self.zone_pic.configure(image=self._zone_photo, text="")

    def _sweep_map(self):
        slug, _mode = self._selected_play()
        if self._switching or self._sweeping:
            self.conn.configure(text="the mouse is already in use", fg=WARN)
            return
        if not slug:
            self.conn.configure(text="pick a map", fg=WARN)
            return
        name = self._label_by_slug.get(slug, slug)
        step_x = self._spin_int(self.sweep_step_x, 5, 160, 44)
        step_y = self._spin_int(self.sweep_step_y, 5, 160, 44)
        gap = self._spin_int(self.sweep_gap, 40, 400, 88)
        if not messagebox.askyesno(
                "Sweep the map",
                "Stop training and sweep %s?\n\n"
                "The map on screen should be empty, with no towers down. "
                "The cursor moves %d px sideways and %d px down to the next row, "
                "and keeps spots %d px apart. "
                "This takes a few minutes and uses the mouse. "
                "The saved brain for this map is set aside, because the spots will be in new places."
                % (name, step_x, step_y, gap)):
            return
        self._disarm_detail()
        if self.running():
            self._stop()
        self._sweeping = True
        self._sweep_stop = threading.Event()
        self.sweep_note.configure(text="Stopping the trainer, then sweeping %s." % name, fg=ACCENT)
        from btd6ai import mapswitch
        mapswitch._write_sweep(self.runs, phase="working", message="Stopping the trainer, then sweeping %s." % name,
                                ok=False, map_name=name)
        self._sweep_seen = None
        threading.Thread(target=self._sweep_thread, args=(slug, step_x, step_y, gap), name="btd6-sweep", daemon=True).start()

    def _disarm_detail(self):
        self._detail_arm = False
        if getattr(self, "detail_btn", None) is not None:
            self.detail_btn.configure(text="Detailed sweep")
        if getattr(self, "zone_pic", None) is not None:
            self.zone_pic.configure(cursor="")

    def _arm_detail(self):
        if self._switching or self._sweeping:
            self.conn.configure(text="the mouse is already in use", fg=WARN)
            return
        if self._detail_arm:
            self._disarm_detail()
            self.sweep_note.configure(text="Detailed sweep cancelled. Click Detailed sweep again to pick a circle.",
                                      fg=MUTED)
            return
        if self._zone_photo is None:
            self.sweep_note.configure(text="Sweep the map first, so there is a picture to click.", fg=WARN)
            return
        radius = self._spin_int(self.sweep_radius, 8, 120, 40)
        detail_step = self._spin_int(self.sweep_detail_step, 1, 20, 1)
        self._detail_arm = True
        self.detail_btn.configure(text="Cancel pick")
        self.zone_pic.configure(cursor="crosshair")
        self.sweep_note.configure(
            text="Click the map picture. Inside a circle of radius %d, the cursor jumps %d pixel(s)."
            % (radius, detail_step),
            fg=ACCENT)

    def _zone_click_point(self, event):
        """Screen pixel under a click on the fitted map picture. None when the click misses the picture."""
        full = getattr(self, "_zone_full", None)
        disp = getattr(self, "_zone_disp", None)
        factor = getattr(self, "_zone_factor", None)
        if not full or not disp or not factor:
            return None
        lw, lh = self.zone_pic.winfo_width(), self.zone_pic.winfo_height()
        ox = max(0, (lw - disp[0]) // 2)
        oy = max(0, (lh - disp[1]) // 2)
        ix, iy = event.x - ox, event.y - oy
        if not (0 <= ix < disp[0] and 0 <= iy < disp[1]):
            return None
        x = min(full[0] - 1, ix * factor + factor // 2)
        y = min(full[1] - 1, iy * factor + factor // 2)
        return int(x), int(y)

    def _on_zone_click(self, event):
        if hasattr(self, "dist_on") and self.dist_on.get():
            return
        if not self._detail_arm:
            return
        point = self._zone_click_point(event)
        if point is None:
            self.sweep_note.configure(text="Click on the map picture itself.", fg=WARN)
            return
        slug, _mode = self._selected_play()
        if not slug:
            self._disarm_detail()
            self.conn.configure(text="pick a map", fg=WARN)
            return
        name = self._label_by_slug.get(slug, slug)
        radius = self._spin_int(self.sweep_radius, 8, 120, 40)
        detail_step = self._spin_int(self.sweep_detail_step, 1, 20, 1)
        from btd6ai.slotscan import SETTLE, circle_point_count
        pixels = circle_point_count(radius, detail_step)
        minutes = max(1, int(round(pixels * 2 * (SETTLE + 0.05) / 60.0)))
        self._disarm_detail()
        if not messagebox.askyesno(
                "Detailed sweep",
                "Stop training and check a circle of radius %d\n"
                "centered at (%d, %d) on %s?\n\n"
                "The cursor jumps %d pixel(s) between checks. "
                "That is about %d places, land and then water, roughly %d minutes. "
                "The map on screen should be empty. The mouse is in use. "
                "The saved brain is set aside if the spots move."
                % (radius, point[0], point[1], name, detail_step, pixels, minutes)):
            self.sweep_note.configure(text="Detailed sweep cancelled.", fg=MUTED)
            return
        if self.running():
            self._stop()
        self._sweeping = True
        self._sweep_stop = threading.Event()
        self.sweep_note.configure(
            text="Stopping the trainer, then checking the circle on %s." % name, fg=ACCENT)
        from btd6ai import mapswitch
        mapswitch._write_sweep(self.runs, phase="working",
                                message="Stopping the trainer, then checking the circle on %s." % name,
                                ok=False, map_name=name)
        self._sweep_seen = None
        threading.Thread(target=self._detail_thread, args=(slug, point[0], point[1], radius, detail_step),
                         name="btd6-detail", daemon=True).start()

    def _detail_thread(self, slug, cx, cy, radius, detail_step=1):
        from btd6ai import livefeed, mapswitch
        from btd6ai.envbase import UserStop
        try:
            deadline = time.time() + 120
            while time.time() < deadline:
                if self._sweep_stop is not None and self._sweep_stop.is_set():
                    mapswitch._write_sweep(self.runs, phase="error", message="Detailed sweep cancelled.", ok=False)
                    return
                age = livefeed.presence_age(self.runs)
                if not self._worker_alive() and (age is None or age >= 3):
                    break
                time.sleep(0.25)
            else:
                mapswitch._write_sweep(self.runs, phase="error",
                                       message="The trainer did not stop, so the circle was not checked.", ok=False)
                return
            mapswitch.rescan_detail(
                os.path.join(ROOT, "config.json"), self.runs, slug, cx, cy, radius,
                stop_check=lambda: self._sweep_stop is not None and self._sweep_stop.is_set(),
                on_status=lambda msg: self._append_from_thread(msg + "\n"),
                step=detail_step)
        except UserStop:
            self._append_from_thread("detailed sweep cancelled\n")
        except Exception as exc:
            self._append_from_thread("detailed sweep: %s\n" % exc)
            try:
                mapswitch._write_sweep(self.runs, phase="error", message=str(exc), ok=False)
            except Exception:
                pass
        finally:
            self._sweeping = False
            self._zone_mtime = None

    def _sweep_thread(self, slug, step_x, step_y, gap):
        from btd6ai import livefeed, mapswitch
        from btd6ai.envbase import UserStop
        try:
            deadline = time.time() + 120
            while time.time() < deadline:
                if self._sweep_stop is not None and self._sweep_stop.is_set():
                    mapswitch._write_sweep(self.runs, phase="error", message="Sweep cancelled.", ok=False)
                    return
                age = livefeed.presence_age(self.runs)
                if not self._worker_alive() and (age is None or age >= 3):
                    break
                time.sleep(0.25)
            else:
                mapswitch._write_sweep(self.runs, phase="error",
                                       message="The trainer did not stop, so the map was not swept.", ok=False)
                return
            mapswitch.rescan(
                os.path.join(ROOT, "config.json"), self.runs, slug, step_x, step_y, gap,
                stop_check=lambda: self._sweep_stop is not None and self._sweep_stop.is_set(),
                on_status=lambda msg: self._append_from_thread(msg + "\n"))
        except UserStop:
            self._append_from_thread("sweep cancelled\n")
        except Exception as exc:
            self._append_from_thread("sweep: %s\n" % exc)
            try:
                mapswitch._write_sweep(self.runs, phase="error", message=str(exc), ok=False)
            except Exception:
                pass
        finally:
            self._sweeping = False
            self._zone_mtime = None

    def _read_sweep(self):
        from btd6ai import livefeed, mapswitch
        data = livefeed._read_json(mapswitch.sweep_path(self.runs))
        if not data or data.get("ts") == self._sweep_seen:
            return
        self._sweep_seen = data.get("ts")
        phase = data.get("phase") or ""
        color = GOOD if phase == "done" else (BAD if phase == "error" else ACCENT)
        self.sweep_note.configure(text=data.get("message") or "", fg=color)
        if phase == "done":
            self._zone_mtime = None

    def _stop(self):
        if self._switch_stop is not None and self._switching:
            self._switch_stop.set()
            self.conn.configure(text="cancelling the map switch", fg=WARN)
        if self._sweep_stop is not None and self._sweeping:
            self._sweep_stop.set()
            self.conn.configure(text="cancelling the sweep", fg=WARN)
        if not self._trainer_fresh():
            if not self._switching:
                self.conn.configure(text="not running", fg=MUTED)
            return
        if self._stop_event is not None:
            self._stop_event.set()
        livefeed.send_command(self.runs, {"op": "stop"})
        self.conn.configure(text="stopping after this action", fg=WARN)

    def _on_close(self):
        if self._switching and self._switch_stop is not None:
            self._switch_stop.set()
        if self._sweeping and self._sweep_stop is not None:
            self._sweep_stop.set()
        self._discord_off()
        self._stop_idle_link()
        if self._worker_alive():
            self._stop()
            self._close_when_stopped(0.0)
            return
        self.destroy()

    def _close_when_stopped(self, waited):
        if not self._worker_alive() or waited >= 8:
            self._discord_off()
            self._stop_idle_link()
            self.destroy()
            return
        self.after(200, lambda: self._close_when_stopped(waited + 0.2))


def open_panel():
    _arm_bot_shutdown()
    os.makedirs(os.path.join(runs_dir(), "_ui"), exist_ok=True)
    Panel().mainloop()


def main():
    _arm_bot_shutdown()
    try:
        open_panel()
    finally:
        _kill_discord()


if __name__ == "__main__":
    main()
