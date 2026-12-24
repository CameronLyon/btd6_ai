"""End-of-game field photo that travels inside the game ZIP as highlight.jpg."""
import os

from btd6ai.dist.paths import root, safe_id

MAX_HIGHLIGHT_BYTES = 8 * 1024 * 1024
MIN_SIDE = 32
MAX_SIDE = 7680


def highlights_dir(runs):
    return os.path.join(root(runs), "highlights")


def highlight_path(runs, game_id):
    return os.path.join(highlights_dir(runs), safe_id(game_id, "game id") + ".jpg")


def jpeg_ok(data):
    if not data or len(data) > MAX_HIGHLIGHT_BYTES or data[:2] != b"\xff\xd8":
        return False
    return True


def encode_jpeg(frame):
    """JPEG bytes of the playing field, or None when the frame cannot be stored."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    import cv2
    h, w = frame.shape[:2]
    if min(h, w) < MIN_SIDE:
        return None
    img = frame
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / float(max(h, w))
        img = cv2.resize(frame, (max(MIN_SIDE, int(round(w * scale))), max(MIN_SIDE, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    for quality in (90, 82, 74, 64):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            continue
        data = buf.tobytes()
        if jpeg_ok(data):
            hh, ww = img.shape[:2]
            if MIN_SIDE <= ww <= MAX_SIDE and MIN_SIDE <= hh <= MAX_SIDE:
                return data
    return None


def save_highlight(runs, game_id, frame):
    """Write the temp JPEG once. An existing file is left alone so a retry resends the same photo."""
    path = highlight_path(runs, game_id)
    if os.path.isfile(path):
        return path
    data = encode_jpeg(frame)
    if not data:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def load_highlight(runs, game_id):
    path = highlight_path(runs, game_id)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    return data if jpeg_ok(data) else None


def drop_highlight(runs, game_id):
    path = highlight_path(runs, game_id)
    try:
        os.remove(path)
    except OSError:
        pass
