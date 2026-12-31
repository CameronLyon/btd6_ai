"""The two pictures the Discord bot shows: the game screen and the tinted map still.

The Discord bot captures the game screen and the tinted map still on its own.
"""
import os
import threading
import time

def _note_jpeg(text):
    import cv2
    import numpy as np
    img = np.zeros((200, 720, 3), np.uint8)
    img[:] = (28, 22, 20)
    cv2.putText(img, (text or "Waiting.")[:90], (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (214, 226, 231), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes() if ok else b""


_grab_lock = threading.Lock()
_grabber = {"screen": None, "jpeg": b"", "at": 0.0}


def game_jpeg(max_age=3.0):
    """A JPEG of the primary screen, reused for max_age seconds. The bytes stay in memory.

    A new capture is opened on the thread that asks for it and closed afterwards. Reusing one handle
    across threads is what made BitBlt fail after the first few pictures."""
    now = time.time()
    with _grab_lock:
        if _grabber["jpeg"] and now - _grabber["at"] < max_age:
            return _grabber["jpeg"]
        try:
            import cv2
            from btd6ai.game_io import Screen
            screen = Screen()
            try:
                frame = screen.grab()
            finally:
                screen.close()
            height, width = frame.shape[:2]
            out_w = 960
            out_h = max(1, int(round(out_w * height / float(width))))
            small = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            if not ok:
                raise RuntimeError("could not encode the screen")
            jpeg = buf.tobytes()
        except Exception as exc:
            return _note_jpeg("No picture: %s" % exc)
        _grabber["jpeg"] = jpeg
        _grabber["at"] = now
        return jpeg


_zone_cache = {"jpeg": b"", "stamp": None}


def _zone_stamp(slug):
    from btd6ai.slotscan import zone_stamp
    return zone_stamp(slug)


def zone_jpeg(runs):
    """The tinted map still. The screen is not captured again while this picture is already saved."""
    from btd6ai.mapswitch import ROOT, current, load_config
    from btd6ai.slotscan import ensure_zone_still
    try:
        cfg = load_config(os.path.join(ROOT, "config.json"))
        slug = current(cfg)[0]
    except (OSError, ValueError):
        slug = None
    path = ensure_zone_still(slug) if slug else None
    if not path:
        return _note_jpeg("No map picture yet. Sweep the map from the Map tab.")
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return _note_jpeg("No map picture yet. Sweep the map from the Map tab.")
    if _zone_cache["jpeg"] and _zone_cache["stamp"] == stamp:
        return _zone_cache["jpeg"]
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError("could not read the saved map picture")
        height, width = img.shape[:2]
        out_w = 960
        out_h = max(1, int(round(out_w * height / float(width))))
        small = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            raise RuntimeError("could not encode the map")
        jpeg = buf.tobytes()
    except Exception as exc:
        return _note_jpeg("No map picture: %s" % exc)
    _zone_cache["jpeg"] = jpeg
    _zone_cache["stamp"] = stamp
    return jpeg
