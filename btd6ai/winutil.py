"""Small Windows helpers. Every function is a harmless no-op on other platforms."""
import sys
import threading
import time

IS_WINDOWS = sys.platform.startswith("win")
LAST_WHY = ""     # why the last focus_window() call returned False
GAME_TITLES = ("bloonstd6", "bloons td 6")


def enable_dpi_awareness():
    """Make screen-capture pixels and mouse pixels the same coordinate system (needed on scaled displays).

    Has to run before the first window. Once Tk has opened, Windows refuses the change and a click
    aimed at a button in a screenshot lands short of it."""
    if not IS_WINDOWS:
        return True
    import ctypes
    try:
        # -4 is PER_MONITOR_AWARE_V2. The call returns whether it took effect.
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except Exception:
        pass
    try:
        # 2 is PROCESS_PER_MONITOR_DPI_AWARE. 0 is success; a refusal means a window already exists.
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:
        return False


def keep_awake(on=True):
    """Stop Windows from sleeping / turning the screen off while training runs."""
    if not IS_WINDOWS:
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def cursor_pos():
    """Current mouse position in screen pixels, or None if unavailable."""
    if IS_WINDOWS:
        import ctypes
        from ctypes import wintypes
        pt = wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)
    try:
        import pydirectinput
        p = pydirectinput.position()
        return int(p[0]), int(p[1])
    except Exception:
        return None


def window_role(title, class_name="", exe=""):
    """'game' for the BTD6 play window, 'terminal' for the MelonLoader console, else None.

    Mods add a second window from the same BloonsTD6.exe process. The game is the Unity
    window titled BloonsTD6. The terminal title contains MelonLoader, or it is a console
    window that belongs to the game process. One window means no mods; two means game + terminal.
    """
    t = str(title or "").strip().lower()
    c = str(class_name or "").strip().lower()
    e = str(exe or "").replace("/", "\\").rsplit("\\", 1)[-1].lower()
    if "melonloader" in t:
        return "terminal"
    if t in GAME_TITLES and "console" not in c:
        return "game"
    if c == "consolewindowclass" and ("bloon" in t or e == "bloonstd6.exe"):
        return "terminal"
    if e == "bloonstd6.exe" and c == "unitywndclass":
        return "game"
    return None


def _window_exe(pid):
    if not IS_WINDOWS or not pid:
        return ""
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return ""
        try:
            size = wintypes.DWORD(520)
            pbuf = ctypes.create_unicode_buffer(520)
            if k.QueryFullProcessImageNameW(h, 0, pbuf, ctypes.byref(size)):
                return pbuf.value
        finally:
            k.CloseHandle(h)
    except Exception:
        return ""
    return ""


def btd6_windows():
    """Visible BTD6 windows: {'game': hwnd or None, 'terminal': hwnd or None, 'extra': [titles]}.

    Never raises. Off Windows both handles are None.
    """
    empty = {"game": None, "terminal": None, "extra": []}
    if not IS_WINDOWS:
        return empty
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        found = {"game": [], "terminal": [], "extra": []}
        enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        def cb(hwnd, _lp):
            if not u.IsWindowVisible(hwnd):
                return True
            n = u.GetWindowTextLengthW(hwnd)
            title = ""
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(hwnd, buf, n + 1)
                title = buf.value
            cls = ctypes.create_unicode_buffer(256)
            u.GetClassNameW(hwnd, cls, 256)
            pid = wintypes.DWORD(0)
            u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe = _window_exe(pid.value)
            role = window_role(title, cls.value, exe)
            if role == "game":
                found["game"].append(hwnd)
            elif role == "terminal":
                found["terminal"].append(hwnd)
            elif "bloon" in title.lower() or "melon" in title.lower():
                found["extra"].append(title)
            return True

        proc = enum_proc(cb)
        u.EnumWindows(proc, 0)
        game = found["game"][0] if found["game"] else None
        if len(found["game"]) > 1:
            game = max(found["game"], key=lambda h: _window_area(u, h))
        terminal = found["terminal"][0] if found["terminal"] else None
        extra = list(found["extra"])
        if len(found["game"]) > 1:
            extra.append("%d game windows" % len(found["game"]))
        if len(found["terminal"]) > 1:
            extra.append("%d mod terminals" % len(found["terminal"]))
        return {"game": game, "terminal": terminal, "extra": extra}
    except Exception:
        return empty


def _window_area(u, hwnd):
    try:
        from ctypes import wintypes
        rc = wintypes.RECT()
        u.GetWindowRect(hwnd, rc)
        return max(0, int(rc.right - rc.left)) * max(0, int(rc.bottom - rc.top))
    except Exception:
        return 0


def focus_window(titles=("bloonstd6", "bloons td 6")):
    """Bring the BTD6 game window to the front (and un-minimize it). Returns True when it is now the foreground window,
    False when it could not be found / raised, None off Windows. Never raises.

    The MelonLoader terminal is ignored: keys and clicks must go to the Unity game window.
    """
    global LAST_WHY
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        u = ctypes.windll.user32
        windows = btd6_windows()
        hwnd = windows.get("game")
        if not hwnd and titles:
            # Fallback for a custom title list used by older callers / tests.
            found = find_windows(lambda t: t.strip() in tuple(x.lower() for x in titles) and "melonloader" not in t)
            hwnd = found[0] if found else None
        if not hwnd:
            LAST_WHY = "no BTD6 game window; mod terminal %s; other bloon windows: %s" % (
                "found" if windows.get("terminal") else "not found", windows.get("extra") or [])
            return False
        if u.IsIconic(hwnd):
            u.ShowWindow(hwnd, 9)                           # SW_RESTORE
        if u.GetForegroundWindow() == hwnd:
            return True
        for attempt in range(3):
            _raise_window(u, hwnd, last_resort=(attempt == 2))
            for _ in range(6):                              # Windows takes a moment to hand the foreground over
                if u.GetForegroundWindow() == hwnd:
                    return True
                time.sleep(0.1)
        LAST_WHY = "found the window but Windows would not make it the foreground window"
        return False
    except Exception:
        return False



def _raise_window(u, hwnd, last_resort=False):
    """One attempt at taking the foreground for `hwnd`. Windows refuses SetForegroundWindow from a background process, so
    this borrows the current foreground window's input queue (AttachThreadInput) and taps Alt first; as a last resort it
    flips the window to topmost and back."""
    import ctypes
    cur = ctypes.windll.kernel32.GetCurrentThreadId()
    fg = u.GetForegroundWindow()
    fg_tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(fg_tid and fg_tid != cur and u.AttachThreadInput(cur, fg_tid, True))
    try:
        u.keybd_event(0x12, 0, 0, 0)                        # a tap of Alt lets us take the foreground from the console
        u.keybd_event(0x12, 0, 2, 0)
        u.ShowWindow(hwnd, 5)                               # SW_SHOW
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
        if last_resort:
            u.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0043)    # HWND_TOPMOST, no move/size, show
            u.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0043)    # ... and straight back to a normal window
            u.SwitchToThisWindow(hwnd, True)
    finally:
        if attached:
            u.AttachThreadInput(cur, fg_tid, False)


def foreground_state(titles=("bloonstd6", "bloons td 6")):
    """True when the BTD6 game window is the foreground window, False when something else is, None when it cannot be told (not
    Windows, no BTD6 game window found, any error). The MelonLoader terminal counts as something else. Never raises."""
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        windows = btd6_windows()
        game = windows.get("game")
        if not game:
            found = find_windows(lambda t: t.strip() in titles and "melonloader" not in t)
            if not found:
                return None
            game = found[0]
        return bool(ctypes.windll.user32.GetForegroundWindow() == game)
    except Exception:
        return None


def foreground_name():
    """'<window title> [<program>]' of the foreground window, for the log. Never raises."""
    if not IS_WINDOWS:
        return ""
    try:
        import ctypes
        from ctypes import wintypes
        u, k = ctypes.windll.user32, ctypes.windll.kernel32
        hwnd = u.GetForegroundWindow()
        if not hwnd:
            return "(no window)"
        n = u.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        pid = wintypes.DWORD(0)
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        prog = ""
        h = k.OpenProcess(0x1000, False, pid.value)         # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            size = wintypes.DWORD(520)
            pbuf = ctypes.create_unicode_buffer(520)
            if k.QueryFullProcessImageNameW(h, 0, pbuf, ctypes.byref(size)):
                prog = pbuf.value.rsplit("\\", 1)[-1]
            k.CloseHandle(h)
        return "%s [%s]" % (title or "(untitled)", prog or "?")
    except Exception:
        return ""


class FocusGuard:
    """While the bot runs, put BTD6 back in front whenever another window has held the foreground for `secs` seconds.
    Seen live: a File Explorer / overlay window that ended up in front of the game froze it (the game ignores the bot's clicks
    while it is not the active window), and the bot sat on a defeat screen until somebody clicked the game."""

    def __init__(self, secs=10.0, log=None, poll=1.0, titles=("bloonstd6", "bloons td 6")):
        self.secs, self.log, self.poll, self.titles = float(secs), log, float(poll), titles
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.secs <= 0:
            return self
        self._thread = threading.Thread(target=self._run, name="focus-guard", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _run(self):
        lost_since, who, last_try = None, "", 0.0
        while not self._stop.wait(self.poll):
            try:
                state = foreground_state(self.titles)
                if state is not False:                      # in front (True) or cannot be told (None)
                    lost_since = None
                    continue
                # The control panel is meant to sit in front. Don't yank the game over it.
                if "btd6 trainer" in foreground_name().lower():
                    lost_since = None
                    continue
                now = time.time()
                if lost_since is None:
                    lost_since, who = now, foreground_name()
                    continue
                if now - lost_since >= self.secs and now - last_try >= self.secs:
                    last_try = now
                    ok = focus_window(self.titles)
                    if self.log is not None:
                        self.log.warning("BTD6 had not been in front for %.0f s (in front: %s) - %s", now - lost_since,
                                         who or "?", "brought it back" if ok else "could not bring it back (%s)" % LAST_WHY)
                    if ok:
                        lost_since = None
            except Exception:
                pass                                        # a watchdog must never take the bot down


def find_windows(pred):
    """Handles of the visible top-level windows whose lower-cased title satisfies pred. [] off Windows or on any error."""
    if not IS_WINDOWS:
        return []
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        out = []
        enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        def cb(hwnd, _lp):
            n = u.GetWindowTextLengthW(hwnd)
            if n and u.IsWindowVisible(hwnd):
                buf = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(hwnd, buf, n + 1)
                if pred(buf.value.lower()):
                    out.append(hwnd)
            return True
        proc = enum_proc(cb)                                # keep a reference alive while Windows calls it
        u.EnumWindows(proc, 0)
        return out
    except Exception:
        return []


def monitors(titles=("bloonstd6", "bloons td 6")):
    """Work area of each monitor: left, top, right, bottom, primary, game.

    `game` is the monitor the BTD6 window is on. Coordinates are pixels. [] off Windows or on any error."""
    if not IS_WINDOWS:
        return []
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        windows = btd6_windows()
        game = [windows["game"]] if windows.get("game") else find_windows(lambda t: t.strip() in titles and "melonloader" not in t)
        game_mon = None
        if game:
            u.MonitorFromWindow.restype = ctypes.c_void_p
            u.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
            game_mon = u.MonitorFromWindow(game[0], 2)          # MONITOR_DEFAULTTONEAREST

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]
        found = []
        mon_proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(wintypes.RECT),
                                        wintypes.LPARAM)

        def cb(hmon, _hdc, _rect, _lp):
            mi = MONITORINFO()
            mi.cbSize = ctypes.sizeof(MONITORINFO)
            u.GetMonitorInfoW(ctypes.c_void_p(hmon), ctypes.byref(mi))
            work = mi.rcWork
            try:
                hid = int(hmon)
            except (TypeError, ValueError):
                hid = 0
            gid = int(game_mon or 0)
            found.append({
                "left": int(work.left), "top": int(work.top),
                "right": int(work.right), "bottom": int(work.bottom),
                "primary": bool(mi.dwFlags & 1),
                "game": gid != 0 and hid == gid,
            })
            return 1
        proc = mon_proc_t(cb)
        u.EnumDisplayMonitors(None, None, proc, 0)
        return found
    except Exception:
        return []


def place_window(widget, x, y, w, h):
    """Put a Tk window at an absolute pixel position, including monitors that sit left of or above the primary.

    Tk's geometry string treats a leading minus as 'in from the right or bottom edge', so a coordinate
    like -1080 cannot be passed that way."""
    w, h, x, y = int(w), int(h), int(x), int(y)
    widget.geometry("%dx%d" % (w, h))
    widget.update_idletasks()
    if not IS_WINDOWS:
        widget.geometry("%dx%d+%d+%d" % (w, h, x, y))
        return
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        u.GetAncestor.restype = wintypes.HWND
        u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wintypes.UINT]
        hwnd = u.GetAncestor(wintypes.HWND(int(widget.winfo_id())), 2)  # GA_ROOT, the outer frame
        if not hwnd:
            hwnd = wintypes.HWND(int(widget.winfo_id()))
        u.SetWindowPos(hwnd, None, x, y, w, h, 0x0014)  # NOZORDER | NOACTIVATE
        widget.update_idletasks()
        # SetWindowPos sizes the outer frame. Grow it so the inside of the window is w by h.
        extra_w = w - int(widget.winfo_width())
        extra_h = h - int(widget.winfo_height())
        if extra_w > 0 or extra_h > 0:
            u.SetWindowPos(hwnd, None, x, y, w + max(0, extra_w), h + max(0, extra_h), 0x0014)
    except Exception:
        widget.geometry("%dx%d+%d+%d" % (w, h, max(x, 0), max(y, 0)))


def panel_area():
    """Where the trainer window should open: a secondary monitor, or the only monitor there is.

    A secondary that is not showing the game wins when there is more than one. None off Windows."""
    found = monitors()
    if not found:
        return None
    second = [m for m in found if not m["primary"]]
    pool = second or found
    away = [m for m in pool if not m["game"]]
    return (away or pool)[0]


def other_monitor_area(titles=("bloonstd6", "bloons td 6")):
    """Work area (left, top, right, bottom, in pixels) of a monitor that is NOT showing the BTD6 window, or None when there is
    no such monitor / the game window is not found / this is not Windows. Never raises."""
    found = monitors(titles)
    if not any(m["game"] for m in found):
        return None
    others = [m for m in found if not m["game"]]
    if not others:
        return None
    m = others[0]
    return (m["left"], m["top"], m["right"], m["bottom"])


def game_client_size():
    """Live BTD6 client size in pixels after DPI awareness, or None when the window is missing."""
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        hwnd = (btd6_windows() or {}).get("game")
        if not hwnd:
            return None
        rc = wintypes.RECT()
        if not ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        w = int(rc.right - rc.left)
        h = int(rc.bottom - rc.top)
        if w <= 0 or h <= 0:
            return None
        return w, h
    except Exception:
        return None


def display_dpi(hwnd=None):
    """Windows display scale as an integer. 96 is 100 percent, 144 is 150 percent."""
    if not IS_WINDOWS:
        return 96
    try:
        import ctypes
        user = ctypes.windll.user32
        if hwnd is None:
            hwnd = (btd6_windows() or {}).get("game")
        dpi = 0
        if hwnd:
            try:
                dpi = int(user.GetDpiForWindow(hwnd) or 0)
            except Exception:
                dpi = 0
        if dpi <= 0:
            dpi = int(user.GetDpiForSystem() or 0)
        if dpi <= 0:
            return 96
        return dpi
    except Exception:
        return 96
