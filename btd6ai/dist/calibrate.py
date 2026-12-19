"""Operator-prepared full-map calibration. The server owns the 64-slot layout.

This module captures terrain and a prepared Bloon wave. It does not invent slot
positions, start a normal training game, or write a game journal.
"""
import base64
import json
import os
import time

import numpy as np

from btd6ai.dist.httpapi import ApiError, public_error
from btd6ai.dist.layout import (
    apply_matrix, classify_lattice, field_array, grid_from_classified, lattice, nested, reference_sha)
from btd6ai.dist.paths import safe_id
from btd6ai.dist.protocol import API, sha256_bytes

PHASES = (
    "Awaiting prepared challenge",
    "Aligning",
    "Terrain land",
    "Terrain water",
    "Large clearance",
    "Track filling",
    "Track capture",
    "Validating",
    "Uploading",
    "Awaiting approval",
    "Published",
    "Rejected",
    "Cancelled",
    "Failed",
)
MIN_FRAMES = 10
TRACK_FILL_S = 20.0
TRACK_SHOTS = 10
TRACK_SHOT_GAP_S = 0.35
PROBE_SCALE = 1.5
TRACK_ROI_MAX_W = 960
STATUS_POLL_S = 2.5
TERMINAL = ("published", "rejected", "cancelled", "failed")
ACTIVE = ("assigned", "scanning", "submitting", "submitted")


def job_path(runs, job_id=None):
    if job_id:
        return os.path.join(runs, "_distributed", "calibrations", safe_id(job_id) + ".json")
    return os.path.join(runs, "_distributed", "calibration_job.json")


def load_job(runs, job_id=None):
    paths = []
    if job_id:
        paths.append(job_path(runs, job_id))
    paths.append(job_path(runs))
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and (not job_id or str(data.get("id") or "") == str(job_id)):
            return data
    return {}


def save_job(runs, data):
    payload = dict(data or {})
    paths = [job_path(runs)]
    if payload.get("id"):
        paths.append(job_path(runs, payload.get("id")))
    raw = json.dumps(payload, indent=2) + "\n"
    for path in paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


def logical_payload(body):
    """Idempotency ignores the two transport keys. Everything else must stay identical."""
    return {k: v for k, v in (body or {}).items() if k not in ("device_id", "session_id")}


def payload_digest(body):
    return sha256_bytes(json.dumps(logical_payload(body), sort_keys=True, separators=(",", ":")).encode("utf-8"))


def assignments_from(reply):
    if isinstance(reply, list):
        return [row for row in reply if isinstance(row, dict)]
    if isinstance(reply, dict):
        rows = reply.get("assignments")
        if rows is None:
            rows = reply.get("calibration_assignments")
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
    return []


def lattice_shape(field, step_x, step_y):
    x0, y0, x1, y1 = [int(v) for v in field]
    cols = (x1 - x0) // int(step_x) + 1
    rows = (y1 - y0) // int(step_y) + 1
    return rows, cols


def grid_rows(mask):
    return ["".join("1" if cell else "0" for cell in row) for row in np.asarray(mask, dtype=bool)]


def mask_from_rows(rows):
    return np.array([[ch == "1" for ch in row] for row in rows], dtype=bool)


def choose_steps(field):
    """Keep the published 20 px lattice when it fits. Grow the step if the lattice would be too large."""
    x0, y0, x1, y1 = [int(v) for v in field]
    step = 20
    while step <= 100:
        rows, cols = lattice_shape(field, step, step)
        if rows > 0 and cols > 0 and rows * cols <= 30000:
            return step, step
        step += 4
    raise RuntimeError("the playable field is too large for a calibration lattice")


def new_map_frame(frame):
    """Canonical frame for a map the server has not published yet."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if not (400 <= width <= 5000 and 400 <= height <= 5000):
        raise RuntimeError("the empty screenshot is not a usable canonical frame")
    from btd6ai import slotscan
    slotscan.fit_screen(width, height)
    x0, y0, x1, y1 = [int(v) for v in slotscan.FIELD]
    x0 = max(0, min(x0, width - 201))
    y0 = max(0, min(y0, height - 201))
    x1 = min(width - 1, max(x1, x0 + 200))
    y1 = min(height - 1, max(y1, y0 + 200))
    field = [x0, y0, x1, y1]
    step_x, step_y = choose_steps(field)
    return {"w": width, "h": height}, field, step_x, step_y


def reduced_jpeg(frame):
    """Full-frame JPEG within the server's size and dimension limits. Hash the JPEG bytes."""
    import cv2
    height, width = frame.shape[:2]
    scale = min(1.0, 1920.0 / max(1, width), 1200.0 / max(1, height))
    if width * scale < 100 or height * scale < 100:
        scale = max(100.0 / width, 100.0 / height)
    out_w = max(100, min(1920, int(round(width * scale))))
    out_h = max(100, min(1200, int(round(height * scale))))
    small = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    for quality in (85, 75, 65, 55, 45, 35):
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and 4 <= len(buf) <= 400000:
            return bytes(buf)
    raise RuntimeError("the reference JPEG could not be reduced under 400000 bytes")


def warp_canonical(frame, matrix, width, height):
    """Local screenshot to the published reference frame."""
    import cv2
    if frame is None:
        raise RuntimeError("calibration frame is missing")
    transform = np.asarray(matrix, dtype=float)
    inverse = np.linalg.inv(transform)
    return cv2.warpAffine(frame, inverse[:2].astype(np.float32), (int(width), int(height)))


def _hue_mask(frame, color):
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if color == "blue":
        band = (hue >= 95) & (hue <= 125)
    else:
        band = (hue >= 125) & (hue <= 165)
    return band & (sat >= 70) & (val >= 50)


def detect_color(frames, background):
    """Prefer purple. Fall back to blue only when purple never appears."""
    purple = blue = 0
    for frame in frames:
        if frame is None or background is None or frame.shape != background.shape:
            continue
        changed = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2) >= 18
        if int((_hue_mask(frame, "purple") & changed).sum()) >= 24:
            purple += 1
        if int((_hue_mask(frame, "blue") & changed).sum()) >= 24:
            blue += 1
    if purple >= 3 and purple >= blue:
        return "purple"
    if blue >= 3:
        return "blue"
    return ""


def _mask_playable(mask, field, hud_boxes):
    out = np.zeros(mask.shape, dtype=bool)
    x0, y0, x1, y1 = [int(v) for v in field]
    h, w = mask.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    out[y0:y1 + 1, x0:x1 + 1] = mask[y0:y1 + 1, x0:x1 + 1]
    for box in hud_boxes or []:
        hx0, hy0, hx1, hy1 = [int(v) for v in box]
        out[max(0, hy0):min(h, hy1 + 1), max(0, hx0):min(w, hx1 + 1)] = False
    return out


def skeletonize(mask, stop_check=None):
    """Zhang-Suen thinning. Keeps a connected centerline, including crossings."""
    img = np.asarray(mask, dtype=np.uint8).copy()
    img[img > 0] = 1
    changed = True
    while changed:
        if stop_check and stop_check():
            raise RuntimeError("calibration stopped")
        changed = False
        for step in (0, 1):
            pad = np.pad(img, 1)
            p2 = pad[:-2, 1:-1]
            p3 = pad[:-2, 2:]
            p4 = pad[1:-1, 2:]
            p5 = pad[2:, 2:]
            p6 = pad[2:, 1:-1]
            p7 = pad[2:, :-2]
            p8 = pad[1:-1, :-2]
            p9 = pad[:-2, :-2]
            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = neighbors + (p2,)
            transitions = np.zeros(img.shape, dtype=np.uint8)
            for left, right in zip(seq, seq[1:]):
                transitions += ((left == 0) & (right == 1)).astype(np.uint8)
            remove = (img == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            if step == 0:
                remove &= ~((p2 * p4 * p6 != 0) | (p4 * p6 * p8 != 0))
            else:
                remove &= ~((p2 * p4 * p8 != 0) | (p2 * p6 * p8 != 0))
            if np.any(remove):
                changed = True
                img[remove] = 0
    return img > 0


def accumulate_track(frames, background, color, field, hud_boxes=None, victory=None, stop_check=None):
    """Persistent purple or blue hits, minus the clean background. Victory frames are ignored."""
    import cv2
    if background is None or not frames:
        raise RuntimeError("track capture has no clean background")
    acc = np.zeros(background.shape[:2], np.int32)
    usable = 0
    victory = victory or (lambda _frame: False)
    for frame in frames:
        if stop_check and stop_check():
            raise RuntimeError("calibration stopped")
        if frame is None or frame.shape != background.shape:
            continue
        if victory(frame):
            continue
        changed = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2) >= 18
        hits = _mask_playable(_hue_mask(frame, color) & changed, field, hud_boxes)
        if int(hits.sum()) < 12:
            continue
        acc += hits.astype(np.int32)
        usable += 1
    return _finish_track(acc, usable, field, stop_check)


def _finish_track(acc, usable, field, stop_check=None):
    import cv2
    if usable < MIN_FRAMES:
        raise RuntimeError("fewer than %d usable track frames" % MIN_FRAMES)
    band = acc >= 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    x0, y0, x1, y1 = [int(v) for v in field]
    crop = band[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
    thin = skeletonize(crop, stop_check)
    line = np.zeros(band.shape, dtype=bool)
    line[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = thin
    neigh = cv2.filter2D(line.astype(np.uint8), -1, np.ones((3, 3), np.uint8))
    line = line & (neigh >= 2)
    if int(line.sum()) < 12:
        raise RuntimeError("the captured track is too short")
    return line, usable


def rasterize_track(line, field, step_x, step_y):
    rows, cols = lattice_shape(field, step_x, step_y)
    grid = np.zeros((rows, cols), dtype=bool)
    ys, xs = np.nonzero(line)
    x0, y0 = int(field[0]), int(field[1])
    for x, y in zip(xs, ys):
        col = int(round((int(x) - x0) / float(step_x)))
        row = int(round((int(y) - y0) / float(step_y)))
        if 0 <= row < rows and 0 <= col < cols:
            grid[row, col] = True
    keep = grid.copy()
    for row in range(rows):
        for col in range(cols):
            if not grid[row, col]:
                continue
            touch = False
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = row + dr, col + dc
                    if 0 <= rr < rows and 0 <= cc < cols and grid[rr, cc]:
                        touch = True
            if not touch:
                keep[row, col] = False
    if int(keep.sum()) < 12:
        raise RuntimeError("the track did not cover enough of the lattice")
    return grid_rows(keep)


def track_complete(track_grid):
    mask = mask_from_rows(track_grid)
    points = np.argwhere(mask)
    if len(points) < 12:
        return False
    span = points.max(axis=0) - points.min(axis=0)
    if int(span.max()) < 6:
        return False
    if len(points) > mask.size * 0.45:
        return False
    neigh = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if ox == 0 and oy == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, oy), h + min(0, oy))
            xs = slice(max(0, ox), w + min(0, ox))
            ys2 = slice(max(0, -oy), h - max(0, oy))
            xs2 = slice(max(0, -ox), w - max(0, ox))
            shifted[ys, xs] = mask[ys2, xs2]
            neigh |= shifted
    return int((mask & neigh).sum()) >= len(points) * 0.85


def hits_to_grid(packet, matrix, hits, local_size=None):
    width = height = None
    if local_size and len(local_size) == 2:
        width, height = int(local_size[0]), int(local_size[1])
    classified = classify_lattice(packet, matrix, width, height)
    return grid_from_classified(classified, hits)


def and_grids(left, right):
    if len(left) != len(right):
        raise RuntimeError("probe grids have different shapes")
    out = []
    for a, b in zip(left, right):
        if len(a) != len(b):
            raise RuntimeError("probe grids have different shapes")
        out.append("".join("1" if x == "1" and y == "1" else "0" for x, y in zip(a, b)))
    return out


def subset_of(inner, outer):
    for a, b in zip(inner, outer):
        if any(x == "1" and y != "1" for x, y in zip(a, b)):
            return False
    return True


def disjoint(left, right):
    for a, b in zip(left, right):
        if any(x == "1" and y == "1" for x, y in zip(a, b)):
            return False
    return True


def retained_slots_ok(packet, land_grid, water_grid, large_grid):
    """Existing learned slots must still match the new probes. Coordinates are not moved."""
    from btd6ai.dist.layout import canonical_slots
    slots = canonical_slots(packet)
    if not slots:
        return True, ""
    field = field_array(packet)
    geo = nested(packet)
    scan = geo.get("scan") or {}
    step_x = float(scan.get("step_x") or 0)
    step_y = float(scan.get("step_y") or 0)
    if not field or step_x <= 0 or step_y <= 0:
        return False, "published lattice is missing"
    for slot in slots:
        col = int(round((slot["xy"][0] - field[0]) / step_x))
        row = int(round((slot["xy"][1] - field[1]) / step_y))
        grid = water_grid if slot["kind"] == "water" else land_grid
        if not (0 <= row < len(grid) and 0 <= col < len(grid[0]) and grid[row][col] == "1"):
            return False, "learned slot %d is no longer valid on this map" % slot["i"]
        if slot["large"] and large_grid[row][col] != "1":
            return False, "learned large slot %d failed the large probe" % slot["i"]
    return True, ""


def existing_envelope(packet, job):
    geo = nested(packet)
    scan = geo.get("scan") or {}
    frame = (geo.get("canonical") or {}).get("frame") or packet.get("reference_screen")
    field = field_array(packet)
    return {
        "map_id": str(job.get("map_id") or packet.get("map_id") or ""),
        "base_fingerprint": job.get("base_fingerprint"),
        "base_sweep_revision": int(job.get("base_revision") or 0),
        "reference_screen": {"w": int(frame["w"]), "h": int(frame["h"])},
        "field": [int(v) for v in field],
        "reference_sha256": reference_sha(packet),
        "step_x": int(scan.get("step_x")),
        "step_y": int(scan.get("step_y")),
    }


def new_map_envelope(job, frame, field, step_x, step_y, jpeg):
    return {
        "map_id": str(job.get("map_id") or ""),
        "base_fingerprint": None,
        "base_sweep_revision": 0,
        "reference_screen": {"w": int(frame["w"]), "h": int(frame["h"])},
        "field": [int(v) for v in field],
        "reference_sha256": sha256_bytes(jpeg),
        "reference_jpeg": base64.b64encode(jpeg).decode("ascii"),
        "step_x": int(step_x),
        "step_y": int(step_y),
    }


def finish_payload(base, land_grid, water_grid, large_grid, track_grid, frames, color, round_end):
    body = dict(base)
    body.update({
        "land_grid": land_grid,
        "water_grid": water_grid,
        "large_grid": large_grid,
        "track_grid": track_grid,
        "prepared": True,
        "land_scanned": True,
        "water_scanned": True,
        "large_scanned": True,
        "track_complete": True,
        "alignment_verified": True,
        "frames": int(frames),
        "bloon_color": color,
        "round_end": round_end,
    })
    if "slots" in body or "canonical_slots" in body:
        raise RuntimeError("calibration must not submit locally generated slots")
    return body


def calibration_probe_keys():
    """Prepared-challenge probes. Mortar is land-only and Buccaneer is water-only."""
    from btd6ai.campaign import TOWER_BY_NAME
    mortar = TOWER_BY_NAME.get("mortar") or {}
    boat = TOWER_BY_NAME.get("monkey_buccaneer") or {}
    if not mortar.get("hotkey") or mortar.get("water") or mortar.get("amphibious"):
        raise RuntimeError("the prepared challenge needs a land-only Mortar probe")
    if not boat.get("hotkey") or not boat.get("water") or boat.get("amphibious"):
        raise RuntimeError("the prepared challenge needs a water-only Buccaneer probe")
    return mortar["hotkey"], boat["hotkey"]


def _probe_rows(points):
    """Snake across lattice rows: left to right, then right to left."""
    grouped = {}
    for x, y in points:
        grouped.setdefault(int(y), []).append(int(x))
    rows = []
    for index, y in enumerate(sorted(grouped)):
        xs = sorted(grouped[y])
        if index % 2:
            xs = list(reversed(xs))
        for x in xs:
            rows.append((y, x, x))
    return rows


def _coarse_indices(count, scale=PROBE_SCALE):
    chosen = []
    step = 0
    while True:
        index = int(step * float(scale) + 0.5)
        if index >= count:
            break
        if not chosen or chosen[-1] != index:
            chosen.append(index)
        step += 1
    if count and (not chosen or chosen[-1] != count - 1):
        chosen.append(count - 1)
    return set(chosen)


def slot_keep_points(packet, classified):
    """Learned slots stay on the exact published cell, even when the sweep is coarser."""
    from btd6ai.dist.layout import canonical_slots
    field = field_array(packet)
    grid = lattice(packet)
    if not field or grid is None:
        return []
    wanted = set()
    for slot in canonical_slots(packet):
        col = int(round((slot["xy"][0] - field[0]) / float(grid["step_x"])))
        row = int(round((slot["xy"][1] - field[1]) / float(grid["step_y"])))
        wanted.add((row, col))
    keep = []
    for cell in classified.get("cells") or []:
        if cell.get("excluded") or cell.get("local") is None:
            continue
        if (int(cell["row"]), int(cell["col"])) in wanted:
            keep.append(cell["local"])
    return keep


def select_probe_points(classified, keep_points=None):
    """Keep every 1.5th lattice row and column, plus any required slot cells."""
    rows = _coarse_indices(int(classified["rows"]))
    cols = _coarse_indices(int(classified["cols"]))
    keep = set(keep_points or [])
    selected = []
    for cell in classified.get("cells") or []:
        if cell.get("excluded") or cell.get("local") is None:
            continue
        if int(cell["row"]) in rows and int(cell["col"]) in cols:
            selected.append(cell["local"])
        elif cell["local"] in keep:
            selected.append(cell["local"])
    # Preserve order and drop duplicates from slot cells that already sit on the coarse grid.
    seen = set()
    ordered = []
    for point in selected:
        if point in seen:
            continue
        seen.add(point)
        ordered.append(point)
    return ordered


def expand_hits(classified, hits):
    """Copy each coarse probe onto the published lattice. Unprobed cells take the nearest sample."""
    probed = []
    for cell in classified.get("cells") or []:
        if cell.get("excluded") or cell.get("local") is None:
            continue
        if cell["local"] in hits:
            probed.append(cell)
    if not probed:
        raise RuntimeError("the coarse lattice probe returned no cells")
    full = {}
    for cell in classified.get("cells") or []:
        if cell.get("excluded") or cell.get("local") is None:
            continue
        point = cell["local"]
        if point in hits:
            full[point] = bool(hits[point])
            continue
        nearest = min(
            probed,
            key=lambda other: (int(other["row"]) - int(cell["row"])) ** 2
            + (int(other["col"]) - int(cell["col"])) ** 2)
        full[point] = bool(hits[nearest["local"]])
    return full


def probe_classified(game, classified, hotkey, stop_check=None, label="", on_progress=None, keep_points=None):
    """Probe a 1.5x lattice, then expand those samples onto every playable published cell."""
    from btd6ai import slotscan
    frame = game.frame()
    slotscan.fit_screen(frame.shape[1], frame.shape[0])
    points = select_probe_points(classified, keep_points)
    if not points:
        raise RuntimeError("no playable lattice cells remain after HUD exclusion")
    if stop_check and stop_check():
        raise RuntimeError("calibration stopped")
    found, ok = slotscan.sweep_rows(
        game, hotkey, game.frame(), _probe_rows(points), label=label, step=1,
        stop_check=stop_check, on_progress=on_progress)
    if not ok:
        raise RuntimeError("the %s probe did not finish" % (label or "tower"))
    missing = [point for point in points if point not in found]
    if missing:
        raise RuntimeError("%d playable lattice cells were not probed" % len(missing))
    return expand_hits(classified, {point: bool(found.get(point)) for point in points})


def probe_key_hits(game, packet, matrix, hotkey, stop_check=None, label="", on_progress=None):
    frame = game.frame()
    classified = classify_lattice(packet, matrix, frame.shape[1], frame.shape[0])
    return probe_classified(
        game, classified, hotkey, stop_check, label, on_progress=on_progress,
        keep_points=slot_keep_points(packet, classified))


def packet_for_new_map(map_id, frame, field, step_x, step_y, land_grid, water_grid):
    rows, cols = lattice_shape(field, step_x, step_y)
    if len(land_grid) != rows or len(land_grid[0]) != cols:
        raise RuntimeError("new-map lattice does not match the captured field")
    return {
        "map_id": map_id,
        "reference_screen": frame,
        "geometry": {
            "field": field,
            "canonical": {"frame": frame},
            "scan": {
                "land_grid": land_grid,
                "water_grid": water_grid,
                "step_x": step_x,
                "step_y": step_y,
            },
        },
    }


def claim(session, job):
    _status, reply, _hdr = session.http.call(
        "POST", API + "/calibrations/" + str(job["id"]) + "/claim",
        body={"prepared": True, "device_id": session.identity["device_id"], "session_id": session.session_id})
    if not isinstance(reply, dict) or str(reply.get("id") or "") != str(job.get("id")):
        raise ApiError(0, {"error": "calibration claim did not return this job"}, False)
    return reply


def fail_job(session, job, reason):
    text = str(reason or "calibration failed")
    if len(text) < 2:
        text = "calibration failed"
    try:
        session.http.call(
            "POST", API + "/calibrations/" + str(job["id"]) + "/fail",
            body={"reason": text[:500], "device_id": session.identity["device_id"], "session_id": session.session_id})
    except ApiError:
        pass


def job_status(session, job_id):
    try:
        _status, reply, _hdr = session.http.call("GET", API + "/calibrations/" + str(job_id), timeout=8.0)
    except ApiError:
        return {}
    return reply if isinstance(reply, dict) else {}


def submit_payload(session, job, body):
    """Persist the exact logical payload, then POST it unchanged until the server records it."""
    saved = load_job(session.runs, job.get("id"))
    if saved.get("id") == job.get("id") and saved.get("payload") and logical_payload(saved.get("payload")) != logical_payload(body):
        raise RuntimeError("this calibration already has a different saved payload")
    saved.update({"id": job.get("id"), "payload": logical_payload(body), "status": "submitting"})
    save_job(session.runs, saved)
    send = dict(logical_payload(body))
    send["device_id"] = session.identity["device_id"]
    send["session_id"] = session.session_id
    try:
        _status, reply, _hdr = session.http.call(
            "POST", API + "/calibrations/" + str(job["id"]) + "/submit", body=send, timeout=60.0)
    except ApiError as exc:
        status = job_status(session, job.get("id"))
        if str(status.get("status") or "") in ("submitted",) + TERMINAL:
            saved["status"] = str(status.get("status"))
            save_job(session.runs, saved)
            return status
        if exc.status in (409, 422):
            detail = public_error(exc.body, session.identity.get("trainer_token") or "")
            raise ApiError(exc.status, {"error": detail or "calibration submit was rejected"}, False) from exc
        raise
    if not isinstance(reply, dict) or str(reply.get("id") or "") != str(job.get("id")):
        raise ApiError(0, {"error": "calibration submit did not return this job"}, False)
    saved["status"] = str(reply.get("status") or "submitted")
    save_job(session.runs, saved)
    return reply


def _occupied(frame, background, color, field=None, hud_boxes=None):
    if frame is None or background is None or frame.shape != background.shape or not color:
        return False
    changed = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2) >= 18
    hits = _hue_mask(frame, color) & changed
    if field is not None:
        hits = _mask_playable(hits, field, hud_boxes)
    return int(hits.sum()) >= 12


def _track_roi(frame, field, hud_boxes):
    """Crop to the playfield and shrink for bounded track accumulation."""
    import cv2
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in field]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width - 1, x1), min(height - 1, y1)
    crop = frame[y0:y1 + 1, x0:x1 + 1]
    scale = min(1.0, float(TRACK_ROI_MAX_W) / max(1, crop.shape[1]))
    if scale < 0.999:
        crop = cv2.resize(crop, (max(1, int(round(crop.shape[1] * scale))),
                                 max(1, int(round(crop.shape[0] * scale)))),
                          interpolation=cv2.INTER_AREA)
    local_field = [0, 0, crop.shape[1] - 1, crop.shape[0] - 1]
    local_hud = []
    for box in hud_boxes or []:
        hx0, hy0, hx1, hy1 = [int(v) for v in box]
        local_hud.append((
            int(round((hx0 - x0) * scale)), int(round((hy0 - y0) * scale)),
            int(round((hx1 - x0) * scale)), int(round((hy1 - y0) * scale)),
        ))
    return crop, local_field, local_hud, scale, (x0, y0)


def _sleep(game, seconds, stop_check):
    from btd6ai.envbase import AutomationHeld, UserStop
    try:
        if hasattr(game, "sleep"):
            game.sleep(seconds)
        else:
            time.sleep(seconds)
    except (UserStop, AutomationHeld):
        raise RuntimeError("calibration stopped")
    if stop_check and stop_check():
        raise RuntimeError("calibration stopped")


def _game_state(game, frame):
    try:
        return str(game.state(frame) or "")
    except Exception:
        return ""


def capture_wave(game, background, stop_check, on_progress=None, timeout_s=None,
                 matrix=None, canon_size=None, field=None, hud_boxes=None):
    """Start the round, wait for the track to fill, take 10 screenshots, then analyze.

    Capture stops after those screenshots. Victory and defeat screens are never used
    as track frames.
    """
    del timeout_s
    game.clear_placement()
    game.press_start()
    started = time.time()
    while time.time() - started < TRACK_FILL_S:
        if stop_check and stop_check():
            raise RuntimeError("calibration stopped")
        left = max(0, int(round(TRACK_FILL_S - (time.time() - started))))
        if on_progress:
            on_progress("waiting %ds for the track to fill" % left)
        frame = game.frame()
        state = _game_state(game, frame)
        if state == "defeat":
            raise RuntimeError("the calibration challenge was defeated")
        if state == "victory":
            raise RuntimeError("the calibration wave ended before the track screenshots")
        _sleep(game, 0.5, stop_check)
    shots = []
    for index in range(TRACK_SHOTS):
        if stop_check and stop_check():
            raise RuntimeError("calibration stopped")
        frame = game.frame()
        state = _game_state(game, frame)
        if state == "defeat":
            raise RuntimeError("the calibration challenge was defeated")
        if state == "victory":
            raise RuntimeError("the calibration wave ended before the track screenshots")
        placing = False
        try:
            placing = game.placing_visible(frame) is True
        except Exception:
            placing = False
        if placing:
            raise RuntimeError("a tower preview was still open during the track screenshots")
        shots.append(frame)
        if on_progress:
            on_progress("capturing screenshot %d of %d" % (index + 1, TRACK_SHOTS))
        if index + 1 < TRACK_SHOTS:
            _sleep(game, TRACK_SHOT_GAP_S, stop_check)
    if on_progress:
        on_progress("analyzing %d track screenshots" % len(shots))
    canon_w = int((canon_size or (0, 0))[0] or 0)
    canon_h = int((canon_size or (0, 0))[1] or 0)
    stream = matrix is not None and canon_w > 0 and canon_h > 0 and field is not None
    if stream:
        empty_c = warp_canonical(background, matrix, canon_w, canon_h)
        frames_c = [warp_canonical(frame, matrix, canon_w, canon_h) for frame in shots]
        color = detect_color(frames_c, empty_c)
        if color not in ("purple", "blue"):
            raise RuntimeError("the prepared wave was not purple or blue")
        line, usable = accumulate_track(
            frames_c, empty_c, color, field, hud_boxes, stop_check=stop_check)
        return {"line": line, "usable": usable, "color": color, "round_end": "wave_empty", "frames": []}
    color = detect_color(shots, background)
    if color not in ("purple", "blue"):
        raise RuntimeError("the prepared wave was not purple or blue")
    line, usable = accumulate_track(shots, background, color, field or [0, 0, shots[0].shape[1] - 1, shots[0].shape[0] - 1],
                                    hud_boxes, stop_check=stop_check)
    return {"line": line, "usable": usable, "color": color, "round_end": "wave_empty", "frames": []}


def note_occupancy(frames, background, color):
    """Mark when bloons were present so a drain can be distinguished from the spawn delay."""
    occupied = []
    for frame in frames:
        if frame is None or background is None or frame.shape != background.shape:
            occupied.append(False)
            continue
        changed = np.max(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2) >= 18
        occupied.append(int((_hue_mask(frame, color) & changed).sum()) >= 12)
    return occupied
