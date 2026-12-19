"""Assigned map sweeps. The candidate stays local until the server records a decision.

A scan never writes the published cache and never writes the standalone maps file.
"""
import json
import os

from btd6ai.dist.httpapi import ApiError
from btd6ai.dist.layout import candidate_envelope, lattice
from btd6ai.dist.protocol import API


def job_path(runs):
    return os.path.join(runs, "_distributed", "sweep_job.json")


def load_job(runs):
    try:
        with open(job_path(runs), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_job(runs, data):
    path = job_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def probe_lattice(game, packet, matrix, land_key, water_key, stop_check=None, on_progress=None):
    """Probe the published lattice on this screen. Returns land and water hit maps."""
    from btd6ai.dist.calibrate import probe_classified, slot_keep_points
    from btd6ai.dist.layout import classify_lattice
    if lattice(packet) is None:
        raise RuntimeError("the published lattice is missing")
    frame = game.frame()
    classified = classify_lattice(packet, matrix, frame.shape[1], frame.shape[0])
    keep = slot_keep_points(packet, classified)
    hits = {}
    for key, label in ((land_key, "Land"), (water_key, "Water")):
        if not key:
            raise RuntimeError("this mode has no %s probe" % label.lower())
        if stop_check and stop_check():
            raise RuntimeError("sweep stopped")
        hits[label] = probe_classified(
            game, classified, key, stop_check, label=label, on_progress=on_progress, keep_points=keep)
    return hits["Land"], hits["Water"]


def submit_candidate(session, job, land_grid, water_grid, source):
    """POST the same candidate until the server returns the job. A lost reply is retried as-is."""
    packet = session.cache.read_geometry() or {}
    body = candidate_envelope(packet, job, land_grid, water_grid, source)
    body["device_id"] = session.identity["device_id"]
    body["session_id"] = session.session_id
    saved = load_job(session.runs)
    saved.update({"id": job.get("id"), "candidate": body, "status": "submitting"})
    save_job(session.runs, saved)
    _status, reply, _hdr = session.http.call(
        "POST", API + "/sweeps/" + str(job["id"]) + "/submit", body=body, timeout=60.0)
    if not isinstance(reply, dict) or str(reply.get("id") or "") != str(job.get("id")):
        raise ApiError(0, {"error": "sweep submit did not return this job"}, False)
    saved["status"] = str(reply.get("status") or "submitted")
    saved["decision"] = reply.get("decision")
    save_job(session.runs, saved)
    return reply
