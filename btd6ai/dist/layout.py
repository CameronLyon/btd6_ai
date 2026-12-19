"""Canonical map layout. Slot ids stay fixed. Local pixels come from the registration transform."""
import json

import numpy as np


def nested(packet):
    """The server's nested geometry, or the packet itself when an older reply has no wrapper."""
    if not isinstance(packet, dict):
        return {}
    inner = packet.get("geometry")
    return inner if isinstance(inner, dict) else packet


def sweep_revision(packet):
    if not isinstance(packet, dict):
        return 0
    try:
        return int(packet.get("sweep_revision") or nested(packet).get("sweep_revision") or 0)
    except (TypeError, ValueError):
        return 0


def reference_sha(packet):
    geo = nested(packet)
    return str(geo.get("reference_sha256") or (packet or {}).get("reference_sha256") or "")


def reference_scale(packet, image_width=0):
    """Picture pixels per canonical screen pixel. The published JPEG is often a thumbnail."""
    geo = nested(packet)
    canon = geo.get("canonical") if isinstance(geo.get("canonical"), dict) else {}
    ref = canon.get("ref") if isinstance(canon.get("ref"), dict) else {}
    try:
        scale = float(ref.get("scale") or 0)
    except (TypeError, ValueError):
        scale = 0.0
    if scale > 0:
        return scale
    frame = canon.get("frame") if isinstance(canon.get("frame"), dict) else {}
    if not frame:
        frame = geo.get("reference_screen") if isinstance(geo.get("reference_screen"), dict) else {}
    if not frame and isinstance(packet, dict):
        frame = packet.get("reference_screen") if isinstance(packet.get("reference_screen"), dict) else {}
    try:
        width = float(frame.get("w") or 0)
        picture = float(image_width or ref.get("w") or 0)
    except (TypeError, ValueError):
        return 1.0
    if width > 0 and picture > 0:
        return picture / width
    return 1.0


def canonical_slots(packet):
    """Slots in action-id order. Each item has i, xy, kind, large. Missing xy means this packet is not canonical."""
    if not isinstance(packet, dict):
        return []
    spec = packet.get("spec") if isinstance(packet.get("spec"), dict) else {}
    rows = spec.get("slots") or packet.get("slots") or []
    found = []
    for row in rows:
        if not isinstance(row, dict) or row.get("xy") is None:
            return []
        try:
            index = int(row.get("id") if row.get("id") is not None else row.get("i"))
            x, y = row["xy"]
        except (TypeError, ValueError, KeyError):
            return []
        room = row.get("room")
        try:
            room = int(room) if room is not None else (8 if row.get("large") or row.get("big") else 5)
        except (TypeError, ValueError):
            room = 5
        found.append({
            "i": index,
            "xy": (float(x), float(y)),
            "kind": "water" if str(row.get("kind") or "") == "water" else "land",
            "large": bool(row.get("large") or row.get("big")),
            "room": room,
            "u": row.get("u"),
            "v": row.get("v"),
        })
    found.sort(key=lambda item: item["i"])
    if [item["i"] for item in found] != list(range(len(found))):
        return []
    return found


def has_canonical(packet):
    slots = canonical_slots(packet)
    geo = nested(packet)
    frame = (geo.get("canonical") or {}).get("frame") if isinstance(geo.get("canonical"), dict) else None
    scan = geo.get("scan") if isinstance(geo.get("scan"), dict) else {}
    return bool(slots and isinstance(frame, dict) and scan.get("land_grid") and scan.get("water_grid"))


def field_array(packet):
    """Reference field as [left, top, right, bottom]."""
    geo = nested(packet)
    field = geo.get("field")
    if isinstance(field, (list, tuple)) and len(field) == 4:
        return [float(v) for v in field]
    top = (packet or {}).get("field") if isinstance(packet, dict) else None
    if isinstance(top, dict):
        left = float(top.get("left") or 0)
        upper = float(top.get("top") or 0)
        return [left, upper, left + float(top.get("width") or 0), upper + float(top.get("height") or 0)]
    return None


def apply_matrix(matrix, points):
    """Reference pixels to local pixels. Order is unchanged."""
    transform = np.asarray(matrix, dtype=float)
    out = []
    for x, y in points:
        mapped = transform @ np.array([float(x), float(y), 1.0])
        out.append((int(round(mapped[0])), int(round(mapped[1]))))
    return out


def slots_match(actual, expected, tolerance=2):
    """True when every runtime slot is the transformed canonical slot, in the same order."""
    if not actual or not expected or len(actual) != len(expected):
        return False
    for got, want in zip(actual, expected):
        if abs(int(got[0]) - int(want[0])) > tolerance or abs(int(got[1]) - int(want[1])) > tolerance:
            return False
    return True


def canonical_frame(packet):
    """Published reference size. Lattice HUD checks use this frame, not the local desktop."""
    geo = nested(packet)
    frame = None
    if isinstance(geo.get("canonical"), dict):
        frame = geo.get("canonical").get("frame")
    if not isinstance(frame, dict):
        frame = (packet or {}).get("reference_screen") if isinstance(packet, dict) else None
    if not isinstance(frame, dict):
        return 0, 0
    try:
        return int(frame.get("w") or 0), int(frame.get("h") or 0)
    except (TypeError, ValueError):
        return 0, 0


def _scanner_mask(width, height):
    from btd6ai import slotscan
    slotscan.fit_screen(int(width), int(height))
    return tuple(slotscan.FIELD), [tuple(box) for box in slotscan.HUD_BOXES]


def _outside_play(x, y, field, hud, width, height):
    if width and height and not (0 <= int(x) < int(width) and 0 <= int(y) < int(height)):
        return True
    if any(a <= x <= c and b <= y <= d for a, b, c, d in hud):
        return True
    return not (field[0] <= x <= field[2] and field[1] <= y <= field[3])


def classify_lattice(packet, matrix, local_w=None, local_h=None):
    """Split the published lattice into canonical exclusions and local probe points.

    Canonical HUD and out-of-field cells are explicit zeros. A remaining cell that
    lands in the local HUD or outside the local viewport is an error, not terrain.
    """
    grid = lattice(packet)
    if grid is None or matrix is None:
        raise RuntimeError("the calibration lattice is missing")
    canon_w, canon_h = canonical_frame(packet)
    if canon_w < 1 or canon_h < 1:
        raise RuntimeError("the published reference frame is missing")
    land_grid = grid.get("land_grid") or []
    water_grid = grid.get("water_grid") or []
    canon_field, canon_hud = _scanner_mask(canon_w, canon_h)
    local_field = local_hud = None
    if local_w and local_h:
        local_field, local_hud = _scanner_mask(int(local_w), int(local_h))
    cells = []
    seen = {}
    excluded = 0
    expected = 0
    for row in range(grid["rows"]):
        land_row = land_grid[row] if row < len(land_grid) else ""
        water_row = water_grid[row] if row < len(water_grid) else ""
        local_row = apply_matrix(matrix, grid["points"][row])
        for col, canon in enumerate(grid["points"][row]):
            published = ((col < len(land_row) and land_row[col] == "1")
                         or (col < len(water_row) and water_row[col] == "1"))
            hidden = _outside_play(canon[0], canon[1], canon_field, canon_hud, canon_w, canon_h)
            cell = {
                "row": row,
                "col": col,
                "canon": (int(round(canon[0])), int(round(canon[1]))),
                "excluded": bool(hidden and not published),
                "local": None,
            }
            if cell["excluded"]:
                excluded += 1
                cells.append(cell)
                continue
            local = local_row[col]
            cell["local"] = local
            if local_field is not None:
                if _outside_play(local[0], local[1], local_field, local_hud, local_w, local_h):
                    raise RuntimeError(
                        "a playable lattice point is hidden by the local HUD or viewport; correct the display")
            if local in seen:
                raise RuntimeError("two lattice points mapped to the same screen pixel")
            seen[local] = (row, col)
            expected += 1
            cells.append(cell)
    return {
        "rows": grid["rows"],
        "cols": grid["cols"],
        "cells": cells,
        "excluded": excluded,
        "expected": expected,
        "probe_points": [cell["local"] for cell in cells if not cell["excluded"]],
    }


def grid_from_classified(classified, hits):
    """Write one probe onto the canonical lattice. Missing playable cells are not guessed."""
    rows = []
    cols = int(classified["cols"])
    cells = classified["cells"]
    for row in range(int(classified["rows"])):
        line = []
        for col in range(cols):
            cell = cells[row * cols + col]
            if cell["excluded"]:
                line.append("0")
                continue
            point = cell["local"]
            if point not in hits:
                raise RuntimeError("a playable lattice cell was not probed")
            line.append("1" if hits[point] else "0")
        rows.append("".join(line))
    return rows


def lattice(packet):
    """Reference-pixel lattice. Cell (row, col) is field origin plus the published step."""
    geo = nested(packet)
    scan = geo.get("scan") or {}
    field = field_array(packet)
    land = scan.get("land_grid") or []
    if not field or not land:
        return None
    rows = len(land)
    cols = len(land[0])
    step_x = float(scan.get("step_x") or 0)
    step_y = float(scan.get("step_y") or 0)
    if step_x <= 0 or step_y <= 0 or rows < 1 or cols < 1:
        return None
    points = []
    for row in range(rows):
        line = []
        for col in range(cols):
            line.append((field[0] + col * step_x, field[1] + row * step_y))
        points.append(line)
    return {
        "rows": rows,
        "cols": cols,
        "step_x": step_x,
        "step_y": step_y,
        "points": points,
        "land_grid": list(land),
        "water_grid": list(scan.get("water_grid") or []),
    }


def terrain_cells(packet, matrix):
    """Local pixel cells from the published grids. The local maps/*.json file is not read."""
    grid = lattice(packet)
    if grid is None or matrix is None:
        return [], [], 0
    land, water = [], []
    for row in range(grid["rows"]):
        local = apply_matrix(matrix, grid["points"][row])
        land_row = grid["land_grid"][row]
        water_row = grid["water_grid"][row] if row < len(grid["water_grid"]) else ""
        for col, (x, y) in enumerate(local):
            if col < len(land_row) and land_row[col] == "1":
                land.append((x, y))
            if col < len(water_row) and water_row[col] == "1":
                water.append((x, y))
    step = int(round(min(grid["step_x"], grid["step_y"])))
    return land, water, max(1, step)


def grids_from_hits(packet, matrix, land_hits, water_hits, local_size=None):
    """Write probe results back onto the published lattice. A missing hit is not guessed."""
    width = height = None
    if local_size and len(local_size) == 2:
        width, height = int(local_size[0]), int(local_size[1])
    classified = classify_lattice(packet, matrix, width, height)
    try:
        land_rows = grid_from_classified(classified, land_hits)
        water_rows = grid_from_classified(classified, water_hits)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    for land_line, water_line in zip(land_rows, water_rows):
        if any(a == "1" and b == "1" for a, b in zip(land_line, water_line)):
            raise ValueError("land and water overlap")
    return land_rows, water_rows


def candidate_envelope(packet, job, land_grid, water_grid, source):
    """The submit body, using the published reference frame rather than this screen's pixels."""
    geo = nested(packet)
    scan = geo.get("scan") or {}
    frame = (geo.get("canonical") or {}).get("frame") or packet.get("reference_screen")
    return {
        "map_id": str(packet.get("map_id") or (packet.get("spec") or {}).get("map_id") or ""),
        "map_revision": int(packet.get("revision") or packet.get("map_revision") or 0),
        "base_sweep_revision": int(job.get("base_revision") or 0),
        "fingerprint": str(packet.get("fingerprint") or ""),
        "reference_sha256": reference_sha(packet),
        "reference_screen": {"w": int(frame["w"]), "h": int(frame["h"])},
        "field": field_array(packet),
        "step_x": scan.get("step_x"),
        "step_y": scan.get("step_y"),
        "water_scanned": True,
        "land_grid": land_grid,
        "water_grid": water_grid,
        "source": str(source)[:300],
    }


def dartling_spot(packet):
    """Authoritative Dartling lock point in canonical pixels, or None."""
    geo = nested(packet)
    scan = geo.get("scan") if isinstance(geo.get("scan"), dict) else {}
    spot = scan.get("dartling_spot")
    if not (isinstance(spot, (list, tuple)) and len(spot) == 2):
        return None
    try:
        return (float(spot[0]), float(spot[1]))
    except (TypeError, ValueError):
        return None


def slot_aims(packet):
    """Optional per-slot aim points in canonical pixels, indexed by slot id."""
    geo = nested(packet)
    scan = geo.get("scan") if isinstance(geo.get("scan"), dict) else {}
    rows = scan.get("slot_aim")
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if isinstance(row, (list, tuple)) and len(row) == 2:
            try:
                out.append((float(row[0]), float(row[1])))
                continue
            except (TypeError, ValueError):
                pass
        out.append(None)
    return out


def load_packet(raw):
    data = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
    return data if isinstance(data, dict) else {}
