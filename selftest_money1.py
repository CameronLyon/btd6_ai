"""A lone '$1' on the money counter is read, and an unreadable counter after a purchase no longer ends the game.
Run: python selftest_money1.py"""
import os, sys, types
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np, cv2
from btd6ai import game_io as G
from btd6ai.game_io import GameStateError
from btd6ai.real_env import RealEnv

PASSED = FAILED = 0


def check(name, ok, extra=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print("  ok    " + name)
    else:
        FAILED += 1
        print("  FAIL  " + name + ("  " + extra if extra else ""))


class Screen:
    def __init__(self, frame): self.frame, self.h, self.w = frame, frame.shape[0], frame.shape[1]
    def grab(self, rect=None):
        if rect is None:
            return self.frame.copy()
        x, y, w, h = [int(v) for v in rect]
        return self.frame[y:y + h, x:x + w].copy()


def real_ocr():
    for backend in ("rapidocr", "tesseract"):
        try:
            return G.OCR({"backend": backend, "threshold": 190, "scale": 3})
        except Exception:
            pass
    return None


def reading_test():
    ocr = real_ocr()
    if ocr is None:
        print("  skip  no OCR backend here")
        return
    crop = cv2.imread(os.path.join(ROOT, "btd6ai", "testdata", "money_lone1.png"))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[0:crop.shape[0], 300:300 + crop.shape[1]] = crop          # the real counter, at its real place
    g = G.Game.__new__(G.Game)
    g.cfg = {"regions": {"money": [366, 22, 99, 40]}, "screen": {"w": 1920, "h": 1080}}
    g.screen = Screen(frame)
    g.screen.w, g.screen.h = 1920, 1080
    g.ocr = ocr
    g.sleep = lambda s: None
    g.MONEY_LEFT_EXT = G.Game.MONEY_LEFT_EXT
    g.last_over = None
    g.last_cash = None
    g._rejected = 99
    g._money_crop_orig = [366, 22, 99, 40]
    g.panel_open = lambda: None
    g.ensure_closed = lambda: None
    try:
        v = G.Game.read_money(g)
    except GameStateError as e:
        v = "error: %s" % e
    check("a lone '$1' (real frame from the failed run) reads as 1 (%s backend)" % ocr.backend, v == 1, str(v))
    check("a lone '$1' still reads as 1 through the fallback crop", v == 1, str(v))


class FakeGame:
    def __init__(self, panel, ghost_after):
        self.panel, self.ghost, self.cancelled, self.cleared = panel, ghost_after, 0, 0
    def key(self, k): pass
    def move(self, x, y): pass
    def click(self, *a): pass
    def sleep(self, s): pass
    def read_money(self, ceiling=None): raise GameStateError("could not read the money counter")
    def dump_money(self, s): pass
    def placing_calibrated(self): return True
    def placing_visible(self, frame=None): return self.ghost
    def wait_panel(self, t=1.0): return self.panel
    def deselect(self): pass
    def cancel_placement(self): self.cancelled += 1


def place(g, before=921, cost=920):
    env = RealEnv.__new__(RealEnv)
    env.game, env.money = g, before
    env.tm = {"after_hotkey": 0, "after_move": 0, "after_click": 0}
    env._save_place_fail = lambda: None
    return env._place_try("m", 100, 100, cost, False)


def placement_tests():
    ok, after, spent = place(FakeGame(panel="right", ghost_after=False))
    check("unreadable counter + panel open + ghost gone: the placement counts, bank estimated", ok and after == 1 and spent == 920, str((ok, after, spent)))
    g = FakeGame(panel="right", ghost_after=True)
    ok, after, spent = place(g)
    check("unreadable counter + ghost still on the cursor: not placed, bank unchanged, ghost cancelled", not ok and after == 921 and spent == 0 and g.cancelled == 1, str((ok, after, spent, g.cancelled)))
    g = FakeGame(panel=None, ghost_after=False)
    ok, after, spent = place(g)
    check("unreadable counter + no tower panel: not placed", not ok and after == 921, str((ok, after, spent)))
    # without an expected price the error still comes up as before
    env = RealEnv.__new__(RealEnv); env.game = FakeGame("right", False); env.money = 500
    try:
        env._money_after(500)
        raised = False
    except GameStateError:
        raised = True
    check("no expected price: the error is still raised", raised)


def main():
    reading_test()
    placement_tests()
    print("\n%d passed, %d failed" % (PASSED, FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
