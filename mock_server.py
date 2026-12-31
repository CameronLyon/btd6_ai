"""Mock server for the distributed trainer.

This is not the real server. It speaks the draft protocol on /api/v1 so the client can be
built and tested before the server exists. Run: python mock_server.py --port 8765

POST /api/v1/admin/publish is mock-only. The real server publishes models its own way.
"""
import argparse
import base64
import json
import os
import socket
import threading
import uuid
from datetime import datetime, timezone

from btd6ai.dist.protocol import API, PROTOCOL_VERSION, sha256_bytes, utc_now
from btd6ai.dist.ws import SocketWS, accept_value


def _now():
    return datetime.now(timezone.utc)


def _sweep_problem(body, row):
    """Reject a candidate that does not match the published lattice. The mock does not publish it."""
    if row is None:
        return 404, "no map"
    try:
        geo = json.loads(row["geometry"].decode("utf-8"))
    except (ValueError, UnicodeError, AttributeError):
        return 422, "published geometry is unreadable"
    nested = geo.get("geometry") if isinstance(geo.get("geometry"), dict) else geo
    scan = nested.get("scan") or {}
    land = scan.get("land_grid") or []
    if body.get("reference_sha256") != nested.get("reference_sha256"):
        return 409, "wrong reference hash"
    if body.get("field") != nested.get("field"):
        return 409, "field is not the published reference field"
    if body.get("step_x") != scan.get("step_x") or body.get("step_y") != scan.get("step_y"):
        return 409, "lattice step changed"
    if body.get("water_scanned") is not True:
        return 422, "water was not scanned"
    got_land, got_water = body.get("land_grid"), body.get("water_grid")
    if not land or not isinstance(got_land, list) or not isinstance(got_water, list):
        return 422, "grid missing"
    if len(got_land) != len(land) or len(got_water) != len(land) or any(len(row) != len(land[0]) for row in got_land + got_water):
        return 422, "wrong shape"
    if any(set(row) - set("01") for row in got_land + got_water):
        return 422, "grid is not binary"
    if any(a == b == "1" for ar, br in zip(got_land, got_water) for a, b in zip(ar, br)):
        return 422, "land and water overlap"
    slots = geo.get("slots") or []
    field = nested.get("field") or [0, 0, 0, 0]
    for slot in slots:
        if not isinstance(slot, dict) or slot.get("xy") is None:
            continue
        col = int(round((float(slot["xy"][0]) - float(field[0])) / float(scan.get("step_x") or 1)))
        row_i = int(round((float(slot["xy"][1]) - float(field[1])) / float(scan.get("step_y") or 1)))
        mask = got_water if slot.get("kind") == "water" else got_land
        if not (0 <= row_i < len(mask) and 0 <= col < len(mask[0]) and mask[row_i][col] == "1"):
            return 409, "slot kind changed"
    return None


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.trainers = {}
        self.games = {}
        self.published = {}
        self.legacy = []
        self.commands = {}
        self.acks = []
        self.training = []
        self.held = []
        self.heartbeats = {}
        self.fail_next = None
        self.lie_sha = False
        self.lie_receipt = False
        self.geometry_as_json = False
        self.last_upload_headers = {}
        self.seen_names = []
        self.calls = []
        self.require_approval = False
        self.approved = set()
        self.revoked = set()
        self.stale_once = False
        self.register_error = None
        self.connect_error = None
        self.omit_session = False
        self.sweeps = {}
        self.references = {}
        self.sweep_payloads = {}
        self.calibrations = {}
        self.calibration_payloads = {}
        self.force_review = None
        self.review_towers = []
        self.rereads = {}
        self.screenshots = {}

    def publish(self, body, model_bytes):
        key = (body["map_id"], body["fingerprint"])
        current = self.published.get(key)
        version = int(body.get("version") or ((current["version"] + 1) if current else 1))
        record = {
            "map_id": body["map_id"],
            "fingerprint": body["fingerprint"],
            "hero": body.get("hero") or "silas",
            "mode": body.get("mode") or "test",
            "revision": int(body.get("revision") or 1),
            "model_id": body.get("model_id") or str(uuid.uuid4()),
            "version": version,
            "model": model_bytes,
            "model_sha256": sha256_bytes(model_bytes),
            "knowledge": json.dumps(body.get("knowledge") or {}, sort_keys=True).encode("utf-8"),
            "geometry": json.dumps(body.get("geometry") or {}, sort_keys=True).encode("utf-8"),
        }
        record["knowledge_sha256"] = sha256_bytes(record["knowledge"])
        record["geometry_sha256"] = sha256_bytes(record["geometry"])
        geo = body.get("geometry") or {}
        record["sweep_revision"] = int(body.get("sweep_revision") or geo.get("sweep_revision") or 0)
        if body.get("reference_b64"):
            self.references[body["map_id"]] = base64.b64decode(body["reference_b64"])
        self.published[key] = record
        return record


def _status_line(code):
    text = {200: "OK", 201: "Created", 400: "Bad Request", 401: "Unauthorized",
            403: "Forbidden", 404: "Not Found", 409: "Conflict", 422: "Unprocessable Entity",
            429: "Too Many Requests", 500: "Server Error"}.get(code, "OK")
    return "HTTP/1.1 %d %s" % (code, text)


def _send(conn, code, body, content_type="application/json; charset=utf-8", extra=None):
    if isinstance(body, (dict, list)):
        raw = json.dumps(body).encode("utf-8")
    elif isinstance(body, str):
        raw = body.encode("utf-8")
    else:
        raw = body or b""
    headers = [_status_line(code), "Content-Type: " + content_type, "Content-Length: %d" % len(raw), "Connection: close"]
    for key, value in (extra or {}).items():
        headers.append("%s: %s" % (key, value))
    conn.sendall(("\r\n".join(headers) + "\r\n\r\n").encode("iso-8859-1") + raw)


def _read_http(conn):
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return None
        data += chunk
        if len(data) > 64 * 1024 * 1024:
            return None
    head, rest = data.split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1", "replace").split("\r\n")
    method, target, _proto = lines[0].split(" ", 2)
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length") or 0)
    while len(rest) < length:
        chunk = conn.recv(min(1024 * 1024, length - len(rest)))
        if not chunk:
            break
        rest += chunk
    path, _, query = target.partition("?")
    qs = {}
    if query:
        for part in query.split("&"):
            if not part:
                continue
            k, _, v = part.partition("=")
            qs[k] = v
    body = rest[:length]
    return {"method": method, "path": path, "query": qs, "headers": headers, "body": body, "rest": rest[length:]}


def _json_body(req):
    if not req["body"]:
        return {}
    try:
        data = json.loads(req["body"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _auth_device(store, req):
    """Bearer token identifies the device. The token itself is never written to a log."""
    header = req["headers"].get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not token:
        return None
    body = {}
    if req["body"][:1] == b"{":
        try:
            body = json.loads(req["body"].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            body = {}
    device = str((body or {}).get("device_id") or req["headers"].get("x-device-id") or "")
    with store.lock:
        if device:
            trainer = store.trainers.get(device)
            if trainer is None or trainer["token"] != token:
                return None
            return trainer
        for trainer in store.trainers.values():
            if trainer["token"] == token:
                return trainer
    return None


class MockServer:
    def __init__(self, host="127.0.0.1", port=8765):
        self.host = host
        self.store = Store()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._sock.listen(32)
        self._thread = threading.Thread(target=self._accept, name="btd6-mock", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass

    def url(self):
        return "http://%s:%d" % (self.host if self.host != "0.0.0.0" else "127.0.0.1", self.port)

    def _accept(self):
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            req = _read_http(conn)
            if req is None:
                return
            upgrade = req["headers"].get("upgrade", "").lower()
            if upgrade == "websocket" and req["path"] == API + "/live":
                self._websocket(conn, req)
                return
            self._route(conn, req)
        except Exception:
            try:
                _send(conn, 500, {"error": "mock failure"})
            except OSError:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _maybe_fail(self, conn):
        with self.store.lock:
            spec = self.store.fail_next
            self.store.fail_next = None
        if not spec:
            return False
        extra = {}
        if spec.get("retry_after") is not None:
            extra["Retry-After"] = str(spec["retry_after"])
        _send(conn, int(spec.get("status") or 500), {"error": spec.get("error") or "forced"}, extra=extra)
        return True

    def _route(self, conn, req):
        path = req["path"]
        method = req["method"]
        with self.store.lock:
            self.store.calls.append((method, path))
        if self._maybe_fail(conn):
            return
        if method == "GET" and path == API + "/health":
            _send(conn, 200, {"ok": True, "protocol_version": PROTOCOL_VERSION, "time": utc_now()})
            return
        if method == "POST" and path == API + "/trainers/register":
            self._register(conn, req)
            return
        if method == "POST" and path == API + "/admin/publish":
            self._admin_publish(conn, req)
            return
        if method == "POST" and path == API + "/admin/sweep":
            self._admin_sweep(conn, req)
            return
        if method == "POST" and path == API + "/admin/calibration":
            self._admin_calibration(conn, req)
            return
        if method == "POST" and path == API + "/admin/command":
            self._admin_command(conn, req)
            return
        trainer = None
        if path != API + "/health":
            header = req["headers"].get("authorization", "")
            token = header[7:].strip() if header.lower().startswith("bearer ") else ""
            with self.store.lock:
                revoked = bool(token) and token in self.store.revoked
            if revoked:
                _send(conn, 401, {"error": "token revoked"})
                return
            trainer = _auth_device(self.store, req)
            if path.startswith(API + "/trainers/register"):
                trainer = trainer
            if trainer is None and path != API + "/trainers/register":
                _send(conn, 401, {"error": "bad credentials"})
                return
            with self.store.lock:
                waiting = bool(trainer) and self.store.require_approval and trainer["device_id"] not in self.store.approved
            if waiting:
                _send(conn, 403, {"error": "awaiting approval"})
                return
        if method == "POST" and path == API + "/trainers/connect":
            self._connect(conn, req, trainer)
            return
        if method == "POST" and path == API + "/trainers/heartbeat":
            self._heartbeat(conn, req, trainer)
            return
        if method == "POST" and path == API + "/trainers/disconnect":
            _send(conn, 200, {"ok": True})
            return
        if method == "POST" and path == API + "/sync/inventory":
            self._inventory(conn, req, trainer)
            return
        if method == "POST" and path == API + "/sync/import":
            self._import(conn, req, trainer)
            return
        if method == "GET" and path.startswith(API + "/models/") and path.endswith("/knowledge"):
            model_id = path[len(API + "/models/"):-len("/knowledge")]
            self._model_knowledge(conn, req, model_id)
            return
        if method == "GET" and path.startswith(API + "/models/"):
            self._model(conn, req, path[len(API + "/models/"):])
            return
        if method == "GET" and path == API + "/knowledge/latest":
            self._artifact(conn, req, "knowledge")
            return
        if method == "GET" and path.startswith(API + "/maps/") and path.endswith("/reference"):
            self._reference(conn, req, path[len(API + "/maps/"):-len("/reference")])
            return
        if method == "GET" and path.startswith(API + "/maps/"):
            self._artifact(conn, req, "geometry", path[len(API + "/maps/"):])
            return
        if method == "GET" and path == API + "/sweeps/assignments":
            self._sweep_assignments(conn, trainer)
            return
        if method == "GET" and path.startswith(API + "/sweeps/"):
            self._sweep_status(conn, trainer, path[len(API + "/sweeps/"):])
            return
        if method == "POST" and path.startswith(API + "/sweeps/"):
            self._sweep_action(conn, req, trainer, path)
            return
        if method == "GET" and path == API + "/calibrations/assignments":
            self._calibration_assignments(conn, trainer)
            return
        if method == "GET" and path.startswith(API + "/calibrations/"):
            self._calibration_status(conn, trainer, path[len(API + "/calibrations/"):])
            return
        if method == "POST" and path.startswith(API + "/calibrations/"):
            self._calibration_action(conn, req, trainer, path)
            return
        if method == "POST" and path == API + "/games/start":
            _send(conn, 200, {"ok": True, "accepted": True, "game_id": (_json_body(req) or {}).get("game_id")})
            return
        if method == "POST" and path == API + "/games/upload":
            self._upload(conn, req, trainer)
            return
        if method == "GET" and path.startswith(API + "/games/") and path.endswith("/status"):
            game_id = path[len(API + "/games/"):-len("/status")]
            self._game_status(conn, req, game_id)
            return
        if method == "POST" and path.startswith(API + "/games/") and path.endswith("/reread"):
            game_id = path[len(API + "/games/"):-len("/reread")]
            self._game_reread(conn, req, trainer, game_id)
            return
        if method == "POST" and path == API + "/trainers/screenshot":
            self._screenshot(conn, req, trainer)
            return
        if method == "POST" and path.startswith(API + "/commands/") and path.endswith("/ack"):
            action_id = path[len(API + "/commands/"):-len("/ack")]
            body = _json_body(req) or {}
            with self.store.lock:
                self.store.acks.append({"id": action_id, **body})
                queued = self.store.commands.get(trainer["device_id"], [])
                self.store.commands[trainer["device_id"]] = [c for c in queued if str(c.get("id")) != action_id]
            _send(conn, 200, {"ok": True, "id": action_id, "result": body.get("result")})
            return
        _send(conn, 404, {"error": "not found", "path": path})

    def _register(self, conn, req):
        body = _json_body(req)
        if not body or not body.get("device_id") or not body.get("trainer_token"):
            _send(conn, 400, {"error": "device_id and trainer_token are required"})
            return
        device = str(body["device_id"])
        token = str(body["trainer_token"])
        name = str(body.get("display_name") or "")
        with self.store.lock:
            spec = dict(self.store.register_error) if self.store.register_error else None
            revoked = token in self.store.revoked
        if revoked:
            _send(conn, 401, {"error": "token revoked"})
            return
        if spec:
            _send(conn, int(spec.get("status") or 400), {"error": spec.get("error") or "rejected"})
            return
        with self.store.lock:
            self.store.seen_names.append(name)
            current = self.store.trainers.get(device)
            if current is None:
                current = {"device_id": device, "token": token, "display_name": name,
                           "trainer_id": str(uuid.uuid4()), "session_id": ""}
                self.store.trainers[device] = current
            elif current["token"] != token:
                _send(conn, 409, {"error": "device already registered with a different token"})
                return
            else:
                current["display_name"] = name or current["display_name"]
            public = {"device_id": device, "trainer_id": current["trainer_id"], "display_name": current["display_name"]}
            waiting = self.store.require_approval and device not in self.store.approved
        # The token is not echoed. Approval keeps this same device id and token.
        if waiting:
            _send(conn, 403, {"error": "awaiting approval"})
            return
        _send(conn, 200, public)

    def _connect(self, conn, req, trainer):
        body = _json_body(req) or {}
        with self.store.lock:
            spec = dict(self.store.connect_error) if self.store.connect_error else None
        if spec:
            _send(conn, int(spec.get("status") or 409), {"error": spec.get("error") or "rejected"})
            return
        if self.store.omit_session:
            _send(conn, 200, {"hero": body.get("hero") or "", "map_revision": 1})
            return
        map_id = body.get("map_id")
        if map_id not in (None, "") and self._match(map_id, "") is None and str(map_id) != "skull_tweak":
            _send(conn, 409, {"error": "Map not provisioned"})
            return
        published = self._match(map_id, "")
        session_id = str(uuid.uuid4())
        with self.store.lock:
            trainer["session_id"] = session_id
        hero = (published or {}).get("hero") or body.get("hero") or ""
        _send(conn, 200, {
            "session_id": session_id,
            "server_time": utc_now(),
            "map_id": body.get("map_id"),
            "mode": (published or {}).get("mode") or body.get("mode") or "test",
            "hero": hero,
            "hero_locked": bool(hero),
            "map_revision": (published or {}).get("revision") or 0,
            "sweep_revision": (published or {}).get("sweep_revision") or 0,
            "kill_latched": False,
            "fingerprint": body.get("fingerprint"),
        })

    def _match(self, map_id, fingerprint):
        """An exact fingerprint selects one brain. An empty fingerprint means the latest publish for the map."""
        with self.store.lock:
            if fingerprint:
                return self.store.published.get((map_id, fingerprint))
            rows = [row for (mid, _fp), row in self.store.published.items() if mid == map_id]
        if not rows:
            return None
        return sorted(rows, key=lambda row: int(row["version"]))[-1]

    def _heartbeat(self, conn, req, trainer):
        body = _json_body(req) or {}
        with self.store.lock:
            stale = bool(self.store.stale_once)
            if stale:
                self.store.stale_once = False
        if stale:
            _send(conn, 401, {"error": "stale session"})
            return
        with self.store.lock:
            self.store.heartbeats[trainer["device_id"]] = {"at": utc_now(), "body": {k: v for k, v in body.items() if k != "trainer_token"}}
            pending = list(self.store.commands.get(trainer["device_id"]) or [])
            published = self._match(body.get("map_id"), "")
            sweep_rev = (published or {}).get("sweep_revision") or None
            assignments = [dict(job) for job in self.store.sweeps.values()
                           if job.get("device_id") == trainer["device_id"] and job.get("status") in ("assigned", "scanning")]
            calibrations = [dict(job) for job in self.store.calibrations.values()
                            if job.get("device_id") == trainer["device_id"] and job.get("status") in ("assigned", "scanning")]
            status = None
            job_id = str(body.get("calibration_job_id") or "")
            if job_id:
                row = self.store.calibrations.get(job_id)
                if row and row.get("device_id") == trainer["device_id"]:
                    status = dict(row)
            elif calibrations:
                status = dict(calibrations[0])
        _send(conn, 200, {"ok": True, "server_time": utc_now(), "kill": False, "pending_commands": pending,
                          "current_sweep_revision": sweep_rev, "sweep_assignments": assignments,
                          "calibration_assignments": calibrations, "calibration_status": status})

    def _inventory(self, conn, req, trainer):
        body = _json_body(req) or {}
        upload = []
        models = []
        knowledge = []
        geometry = []
        with self.store.lock:
            known = {}
            for (map_id, gid), row in self.store.games.items():
                known.setdefault(map_id, {})[gid] = row
            published = list(self.store.published.values())
            have_legacy = {(row.get("map_id"), row.get("kind"), row.get("sha256")) for row in self.store.legacy}
        already = []
        for item in body.get("maps") or []:
            map_id = item.get("map_id")
            for game in item.get("games") or []:
                gid = game.get("game_id")
                digest = game.get("sha256")
                have = known.get(map_id, {}).get(gid)
                if have is not None:
                    already.append({
                        "map_id": map_id, "game_id": gid, "sha256": have["sha256"],
                        "review_state": have["review_state"], "stored": True, "durable": True,
                        "duplicate": True, "training": "not_promised",
                    })
                elif not game.get("uploaded"):
                    upload.append({"map_id": map_id, "game_id": gid, "kind": "game"})
            for label, kind in (("replay", "legacy_replay"), ("knowledge", "legacy_knowledge")):
                legacy = (item.get("legacy") or {}).get(label) or {}
                if not legacy.get("present"):
                    continue
                mark = (map_id, kind, legacy.get("sha256"))
                if mark in have_legacy:
                    continue
                run = ""
                label_path = legacy.get("path_label") or ""
                parts = label_path.split("/")
                if len(parts) >= 2:
                    run = parts[1]
                upload.append({"map_id": map_id, "kind": kind, "sha256": legacy.get("sha256"),
                               "run": run,
                               "unknown_ancestry": bool((item.get("legacy") or {}).get("unknown_ancestry"))})
        for row in published:
            models.append({"map_id": row["map_id"], "model_id": row["model_id"], "version": row["version"],
                           "sha256": row["model_sha256"], "fingerprint": row["fingerprint"], "schema": "btd6ai-npz-1"})
            knowledge.append({"map_id": row["map_id"], "sha256": row["knowledge_sha256"], "fingerprint": row["fingerprint"]})
            geometry.append({"map_id": row["map_id"], "revision": row["revision"], "sha256": row["geometry_sha256"],
                             "fingerprint": row["fingerprint"], "sweep_revision": row.get("sweep_revision") or 0})
        _send(conn, 200, {"upload": upload, "models": models, "knowledge": knowledge, "geometry": geometry,
                          "already_stored": already, "conflicts": []})

    def _import(self, conn, req, trainer):
        digest = req["headers"].get("x-sha256", "")
        got = sha256_bytes(req["body"])
        if digest and got != digest:
            _send(conn, 422, {"error": "hash mismatch"})
            return
        with self.store.lock:
            self.store.legacy.append({
                "kind": req["headers"].get("x-kind"),
                "map_id": req["headers"].get("x-map-id"),
                "sha256": got,
                "bytes": len(req["body"]),
                "unknown_ancestry": req["headers"].get("x-unknown-ancestry") == "1",
            })
        _send(conn, 200, {
            "stored": True, "durable": True, "duplicate": False, "sha256": got,
            "review_state": "held", "training": "not_promised",
        })

    def _published_for(self, req, map_hint=""):
        fingerprint = req["query"].get("fingerprint", "")
        map_id = req["query"].get("map_id", "") or map_hint
        row = self._match(map_id, fingerprint)
        if row is None:
            return None
        if fingerprint and row["fingerprint"] != fingerprint:
            return None
        return row

    def _model_knowledge(self, conn, req, model_id):
        row = self._published_for(req)
        if row is None or (model_id and model_id not in ("latest", "") and model_id != row["model_id"]):
            _send(conn, 404, {"error": "no knowledge"})
            return
        self._artifact(conn, req, "knowledge")

    def _model(self, conn, req, model_id):
        row = self._published_for(req)
        if row is None or (model_id not in ("latest", "") and model_id != row["model_id"]):
            _send(conn, 404, {"error": "no compatible model"})
            return
        digest = row["model_sha256"]
        with self.store.lock:
            if self.store.lie_sha:
                digest = "0" * 64
                self.store.lie_sha = False
        _send(conn, 200, row["model"], content_type="application/octet-stream", extra={
            "X-Sha256": digest,
            "X-Model-Id": row["model_id"],
            "X-Version": str(row["version"]),
        })

    def _artifact(self, conn, req, kind, map_hint=""):
        if kind == "geometry":
            # Slot order is an input to the fingerprint, so this file is served before the fingerprint matches.
            row = self._match(map_hint or req["query"].get("map_id", ""), "")
        else:
            row = self._published_for(req, map_hint)
        if row is None:
            _send(conn, 404, {"error": "no %s" % kind})
            return
        blob = row["knowledge"] if kind == "knowledge" else row["geometry"]
        digest = row["knowledge_sha256"] if kind == "knowledge" else row["geometry_sha256"]
        ctype = "application/octet-stream"
        if kind == "geometry" and self.store.geometry_as_json:
            ctype = "application/json"
        extra = {"X-Sha256": digest, "X-Revision": str(row["revision"]), "X-Model-ID": row["model_id"]}
        if kind == "geometry" and row.get("sweep_revision"):
            extra["X-Sweep-Revision"] = str(row["sweep_revision"])
        _send(conn, 200, blob, content_type=ctype, extra=extra)

    def _upload(self, conn, req, trainer):
        game_id = req["headers"].get("x-game-id", "")
        map_id = req["headers"].get("x-map-id", "")
        digest = req["headers"].get("x-sha256", "")
        got = sha256_bytes(req["body"])
        with self.store.lock:
            self.store.last_upload_headers = dict(req["headers"])
        if not game_id or not map_id:
            _send(conn, 400, {"error": "game id and map id are required"})
            return
        if digest and got != digest:
            _send(conn, 422, {"error": "hash mismatch", "game_id": game_id})
            return
        review, training = self._review(req["body"])
        if self.store.force_review:
            review = str(self.store.force_review)
            training = "queued" if review == "accepted" else "not_promised"
        with self.store.lock:
            key = (map_id, game_id)
            existing = self.store.games.get(key)
            if existing is not None and existing["sha256"] != got:
                _send(conn, 409, {"error": "conflict", "game_id": game_id,
                                  "existing_sha256": existing["sha256"], "got_sha256": got})
                return
            duplicate = existing is not None
            if not duplicate:
                self.store.games[key] = {"game_id": game_id, "map_id": map_id, "sha256": got,
                                         "review_state": review, "blob": req["body"], "trainer": trainer["device_id"],
                                         "review_towers": list(self.store.review_towers or []),
                                         "additional_review_remaining": 1 if review == "additional_review" else 0}
                if review == "accepted":
                    self.store.training.append(game_id)
                else:
                    self.store.held.append(game_id)
            else:
                review = existing["review_state"]
            lie = self.store.lie_receipt
            self.store.lie_receipt = False
        _send(conn, 200 if duplicate else 201, {
            "game_id": game_id,
            "map_id": map_id,
            "sha256": ("0" * 64) if lie else got,
            "stored": True,
            "durable": True,
            "duplicate": duplicate,
            "review_state": review,
            "training": "queued" if review == "accepted" and not duplicate and not lie else "not_promised",
            "reason": "" if review == "accepted" else "held for review",
            "state": "review" if review == "additional_review" else ("queued" if review == "accepted" and not duplicate else review),
            "published": None,
            "review_towers": list(self.store.review_towers or []) if review == "additional_review" else [],
            "additional_review_remaining": 1 if review == "additional_review" else 0,
        })

    def _review(self, blob):
        flags = []
        try:
            import io
            import zipfile
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                diag = json.loads(zf.read("diagnostics.json").decode("utf-8"))
                flags = list(diag.get("flags") or [])
        except Exception:
            flags = ["unreadable"]
        if "low_ocr_confidence" in flags or "repeated_observation_hash" in flags or "unreadable" in flags:
            return "held", "blocked"
        return "accepted", "queued"

    def _game_status(self, conn, req, game_id):
        with self.store.lock:
            rows = [row for (_m, gid), row in self.store.games.items() if gid == game_id]
        if not rows:
            _send(conn, 404, {"error": "unknown game"})
            return
        row = rows[0]
        _send(conn, 200, {
            "game_id": game_id, "map_id": row["map_id"], "sha256": row["sha256"],
            "review_state": row["review_state"], "stored": True, "durable": True, "duplicate": True,
            "training": "queued" if row["review_state"] == "accepted" else "not_promised",
            "state": "review" if row["review_state"] == "additional_review" else (
                "queued" if row["review_state"] == "accepted" else row["review_state"]),
            "review_towers": list(row.get("review_towers") or []),
            "additional_review_remaining": int(row.get("additional_review_remaining") or 0),
        })

    def _game_reread(self, conn, req, trainer, game_id):
        body = _json_body(req) or {}
        towers = body.get("towers")
        if not isinstance(towers, list):
            _send(conn, 422, {"error": "towers is required"})
            return
        for item in towers:
            if not isinstance(item, dict) or not isinstance(item.get("slot"), int):
                _send(conn, 422, {"error": "slot must be an integer"})
                return
            pops = item.get("pops")
            if pops is not None and (not isinstance(pops, (int, float)) or pops < 0):
                _send(conn, 422, {"error": "pops is negative or not a number"})
                return
        with self.store.lock:
            rows = [(key, row) for key, row in self.store.games.items() if key[1] == game_id]
            if not rows:
                _send(conn, 404, {"error": "unknown game"})
                return
            key, row = rows[0]
            if row.get("review_state") != "additional_review" or int(row.get("additional_review_remaining") or 0) <= 0:
                _send(conn, 409, {"error": "reread already used"})
                return
            self.store.rereads[game_id] = towers
            bad = False
            seen = {}
            for item in towers:
                pops = item.get("pops")
                known = item.get("pops_known")
                if pops is None or known is False:
                    bad = True
                    continue
                if int(pops) > 2000000:
                    bad = True
                if int(pops) >= 100 and int(pops) in seen:
                    bad = True
                seen[int(pops)] = item.get("slot")
            review = "rejected" if bad else "accepted"
            row["review_state"] = review
            row["additional_review_remaining"] = 0
            if review == "accepted":
                self.store.training.append(game_id)
            digest = row["sha256"]
            map_id = row["map_id"]
        _send(conn, 200, {
            "game_id": game_id, "map_id": map_id, "sha256": digest,
            "stored": True, "durable": True, "duplicate": True,
            "review_state": review,
            "training": "queued" if review == "accepted" else "not_promised",
            "reason": "" if review == "accepted" else "reread still irregular",
            "state": "queued" if review == "accepted" else "rejected",
            "additional_review_remaining": 0,
            "review_towers": [],
        })

    def _screenshot(self, conn, req, trainer):
        raw = req.get("body") or b""
        ctype = (req.get("headers") or {}).get("content-type", "")
        if "jpeg" not in ctype and "jpg" not in ctype and "png" not in ctype:
            _send(conn, 422, {"error": "jpeg or png required"})
            return
        if len(raw) > 8 * 1024 * 1024 or len(raw) < 32:
            _send(conn, 422, {"error": "screenshot size"})
            return
        command_id = (req.get("headers") or {}).get("x-command-id", "")
        with self.store.lock:
            self.store.screenshots[trainer["device_id"]] = {
                "bytes": raw, "content_type": ctype, "command_id": command_id,
            }
        _send(conn, 200, {"ok": True, "stored": True})

    def _reference(self, conn, req, map_id):
        with self.store.lock:
            raw = self.store.references.get(map_id)
        if not raw:
            _send(conn, 404, {"error": "no reference"})
            return
        _send(conn, 200, raw, content_type="image/jpeg", extra={"X-Sha256": sha256_bytes(raw)})

    def _sweep_assignments(self, conn, trainer):
        with self.store.lock:
            rows = [dict(job) for job in self.store.sweeps.values()
                    if job.get("device_id") == trainer["device_id"] and job.get("status") in ("assigned", "scanning")]
        _send(conn, 200, {"assignments": rows})

    def _sweep_status(self, conn, trainer, job_id):
        with self.store.lock:
            job = self.store.sweeps.get(job_id)
        if not job or job.get("device_id") != trainer["device_id"]:
            _send(conn, 404, {"error": "unknown sweep"})
            return
        _send(conn, 200, dict(job))

    def _sweep_action(self, conn, req, trainer, path):
        parts = path[len(API + "/sweeps/"):].split("/")
        if len(parts) != 2 or parts[1] not in ("claim", "submit", "fail"):
            _send(conn, 404, {"error": "not found"})
            return
        job_id, action = parts
        body = _json_body(req) or {}
        with self.store.lock:
            job = self.store.sweeps.get(job_id)
            beat = (self.store.heartbeats.get(trainer["device_id"]) or {}).get("body") or {}
            if not job:
                _send(conn, 404, {"error": "unknown sweep"})
                return
            if job.get("device_id") != trainer["device_id"]:
                _send(conn, 403, {"error": "wrong trainer"})
                return
            if action == "claim":
                if beat.get("game_id") or beat.get("kill_latched"):
                    _send(conn, 409, {"error": "trainer is not idle"})
                    return
                if job.get("status") not in ("assigned", "scanning"):
                    _send(conn, 409, {"error": "sweep is not open"})
                    return
                job["status"] = "scanning"
                _send(conn, 200, dict(job))
                return
            if action == "fail":
                reason = str(body.get("reason") or "")
                if len(reason.strip()) < 2:
                    _send(conn, 422, {"error": "reason"})
                    return
                if job.get("status") == "failed":
                    _send(conn, 200, dict(job))
                    return
                if job.get("status") not in ("assigned", "scanning"):
                    _send(conn, 409, {"error": "sweep is no longer active"})
                    return
                job["status"] = "failed"
                job["decision"] = reason
                _send(conn, 200, dict(job))
                return
            digest = sha256_bytes(json.dumps(
                {k: v for k, v in body.items() if k not in ("device_id", "session_id")},
                sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if job.get("has_candidate"):
                if self.store.sweep_payloads.get(job_id) != digest:
                    _send(conn, 409, {"error": "sweep already has different data"})
                    return
                _send(conn, 200, dict(job))
                return
            if job.get("status") != "scanning":
                _send(conn, 409, {"error": "claim the sweep first"})
                return
            problem = _sweep_problem(body, self._match(job.get("map_id"), ""))
            if problem:
                _send(conn, problem[0], {"error": problem[1]})
                return
            job["status"] = "submitted"
            job["has_candidate"] = True
            job["candidate"] = {k: v for k, v in body.items() if k not in ("device_id", "session_id")}
            self.store.sweep_payloads[job_id] = digest
            _send(conn, 200, dict(job))

    def _calibration_assignments(self, conn, trainer):
        with self.store.lock:
            rows = [dict(job) for job in self.store.calibrations.values()
                    if job.get("device_id") == trainer["device_id"] and job.get("status") in ("assigned", "scanning")]
        _send(conn, 200, {"assignments": rows})

    def _calibration_status(self, conn, trainer, job_id):
        with self.store.lock:
            job = self.store.calibrations.get(job_id)
        if not job or job.get("device_id") != trainer["device_id"]:
            _send(conn, 404, {"error": "unknown calibration"})
            return
        _send(conn, 200, dict(job))

    def _calibration_action(self, conn, req, trainer, path):
        parts = path[len(API + "/calibrations/"):].split("/")
        if len(parts) != 2 or parts[1] not in ("claim", "submit", "fail"):
            _send(conn, 404, {"error": "not found"})
            return
        job_id, action = parts
        body = _json_body(req) or {}
        with self.store.lock:
            job = self.store.calibrations.get(job_id)
            beat = (self.store.heartbeats.get(trainer["device_id"]) or {}).get("body") or {}
            if not job:
                _send(conn, 404, {"error": "unknown calibration"})
                return
            if job.get("device_id") != trainer["device_id"]:
                _send(conn, 403, {"error": "wrong trainer"})
                return
            if action == "claim":
                if body.get("prepared") is not True:
                    _send(conn, 422, {"error": "prepared challenge was not confirmed"})
                    return
                if beat.get("game_id") or beat.get("kill_latched") or beat.get("paused"):
                    _send(conn, 409, {"error": "trainer is not idle"})
                    return
                if job.get("status") not in ("assigned", "scanning"):
                    _send(conn, 409, {"error": "calibration is not open"})
                    return
                job["status"] = "scanning"
                _send(conn, 200, dict(job))
                return
            if action == "fail":
                reason = str(body.get("reason") or "")
                if len(reason.strip()) < 2:
                    _send(conn, 422, {"error": "reason"})
                    return
                if job.get("status") == "failed":
                    _send(conn, 200, dict(job))
                    return
                if job.get("status") not in ("assigned", "scanning"):
                    _send(conn, 409, {"error": "calibration is no longer active"})
                    return
                job["status"] = "failed"
                job["decision"] = reason
                _send(conn, 200, dict(job))
                return
            digest = sha256_bytes(json.dumps(
                {k: v for k, v in body.items() if k not in ("device_id", "session_id")},
                sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if job.get("has_payload"):
                if self.store.calibration_payloads.get(job_id) != digest:
                    _send(conn, 409, {"error": "calibration already has different data"})
                    return
                _send(conn, 200, dict(job))
                return
            if job.get("status") != "scanning":
                _send(conn, 409, {"error": "claim the calibration first"})
                return
            if body.get("slots") or body.get("canonical_slots"):
                _send(conn, 422, {"error": "slot positions are not accepted"})
                return
            needed = ("prepared", "land_scanned", "water_scanned", "large_scanned", "track_complete", "alignment_verified")
            if any(body.get(key) is not True for key in needed):
                _send(conn, 422, {"error": "calibration is incomplete"})
                return
            if int(body.get("frames") or 0) < 10 or body.get("bloon_color") not in ("purple", "blue"):
                _send(conn, 422, {"error": "track capture is incomplete"})
                return
            if body.get("round_end") not in ("victory", "wave_empty"):
                _send(conn, 422, {"error": "wave has not ended"})
                return
            job["status"] = "submitted"
            job["has_payload"] = True
            job["payload"] = {k: v for k, v in body.items() if k not in ("device_id", "session_id")}
            self.store.calibration_payloads[job_id] = digest
            _send(conn, 200, dict(job))

    def _admin_calibration(self, conn, req):
        body = _json_body(req) or {}
        action = str(body.get("action") or "")
        with self.store.lock:
            if action == "assign":
                job_id = str(body.get("id") or uuid.uuid4())
                job = {
                    "id": job_id,
                    "map_id": body.get("map_id") or "skull_tweak",
                    "device_id": body.get("device_id"),
                    "base_fingerprint": body.get("base_fingerprint"),
                    "base_revision": int(body.get("base_revision") or 0),
                    "status": "assigned",
                    "weights": body.get("weights") or {"proximity": 35, "coverage": 30, "dispersion": 25, "clearance": 10},
                    "slot_count": 64,
                    "reason": body.get("reason") or "test calibration",
                    "has_payload": False,
                }
                self.store.calibrations[job_id] = job
                _send(conn, 200, dict(job))
                return
            job = self.store.calibrations.get(str(body.get("id") or ""))
            if not job:
                _send(conn, 404, {"error": "unknown calibration"})
                return
            if action in ("reject", "cancel"):
                job["status"] = "rejected" if action == "reject" else "cancelled"
                job["decision"] = body.get("reason") or action
                _send(conn, 200, dict(job))
                return
            if action == "publish":
                job["status"] = "published"
                _send(conn, 200, dict(job))
                return
        _send(conn, 400, {"error": "unknown calibration action"})

    def _admin_sweep(self, conn, req):
        body = _json_body(req) or {}
        action = str(body.get("action") or "")
        with self.store.lock:
            if action == "assign":
                job_id = str(body.get("id") or uuid.uuid4())
                job = {
                    "id": job_id,
                    "map_id": body.get("map_id") or "skull_tweak",
                    "device_id": body.get("device_id"),
                    "base_revision": int(body.get("base_revision") or 1),
                    "status": "assigned",
                    "reason": body.get("reason") or "test assignment",
                    "has_candidate": False,
                }
                self.store.sweeps[job_id] = job
                _send(conn, 200, dict(job))
                return
            job = self.store.sweeps.get(str(body.get("id") or ""))
            if not job:
                _send(conn, 404, {"error": "unknown sweep"})
                return
            if action == "reject":
                job["status"] = "rejected"
                job["decision"] = body.get("reason") or "rejected"
                _send(conn, 200, dict(job))
                return
            if action == "publish":
                row = self._match(job.get("map_id"), "")
                candidate = job.get("candidate") or {}
                if row is None or not candidate:
                    _send(conn, 409, {"error": "nothing to publish"})
                    return
                geo = json.loads(row["geometry"].decode("utf-8"))
                nested = geo.get("geometry") if isinstance(geo.get("geometry"), dict) else geo
                scan = nested.setdefault("scan", {})
                scan["land_grid"] = candidate.get("land_grid")
                scan["water_grid"] = candidate.get("water_grid")
                rev = int(row.get("sweep_revision") or 1) + 1
                geo["sweep_revision"] = rev
                nested["sweep_revision"] = rev
                row["geometry"] = json.dumps(geo, sort_keys=True).encode("utf-8")
                row["geometry_sha256"] = sha256_bytes(row["geometry"])
                row["sweep_revision"] = rev
                job["status"] = "published"
                job["published_revision"] = rev
                _send(conn, 200, {"job": dict(job), "sweep_revision": rev})
                return
        _send(conn, 400, {"error": "unknown sweep action"})

    def _admin_publish(self, conn, req):
        body = _json_body(req)
        if not body or not body.get("map_id") or not body.get("fingerprint") or not body.get("model_b64"):
            _send(conn, 400, {"error": "map_id, fingerprint and model_b64 are required"})
            return
        try:
            raw = base64.b64decode(body["model_b64"])
        except (ValueError, TypeError):
            _send(conn, 400, {"error": "model_b64"})
            return
        with self.store.lock:
            row = self.store.publish(body, raw)
        _send(conn, 200, {"model_id": row["model_id"], "version": row["version"], "sha256": row["model_sha256"]})

    def _admin_command(self, conn, req):
        body = _json_body(req) or {}
        device = str(body.get("device_id") or "")
        cmd = body.get("command") or {}
        if not device or not cmd.get("id"):
            _send(conn, 400, {"error": "device_id and command.id are required"})
            return
        with self.store.lock:
            self.store.commands.setdefault(device, []).append(cmd)
        _send(conn, 200, {"queued": True})

    def _websocket(self, conn, req):
        key = req["headers"].get("sec-websocket-key", "")
        if not key:
            _send(conn, 400, {"error": "missing websocket key"})
            return
        accept = accept_value(key)
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Accept: %s\r\n"
            "\r\n"
        ) % accept
        conn.sendall(response.encode("ascii"))
        # Bytes already read past the headers belong to the first frames.
        ws = SocketWS(conn, mask_send=False)
        device = ""
        try:
            hello = ws.recv_text(timeout=5)
            if hello:
                msg = json.loads(hello)
                device = str(msg.get("device_id") or "")
                token = str(msg.get("trainer_token") or "")
                trainer = self.store.trainers.get(device)
                if trainer is None or trainer["token"] != token:
                    ws.send_text(json.dumps({"type": "error", "error": "bad credentials"}))
                    return
            while not self._stop.is_set():
                with self.store.lock:
                    queued = list(self.store.commands.get(device) or [])
                if queued:
                    ws.send_text(json.dumps({"type": "commands", "commands": queued}))
                try:
                    incoming = ws.recv_text(timeout=1.0)
                except (socket.timeout, TimeoutError):
                    continue
                if incoming is None:
                    return
        except Exception:
            return


def main():
    parser = argparse.ArgumentParser(description="Mock BTD6 distributed server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = MockServer(args.host, args.port).start()
    print("mock server on %s:%d  (protocol %s)" % (args.host, server.port, PROTOCOL_VERSION))
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
