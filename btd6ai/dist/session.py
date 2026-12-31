"""Connects one trainer to the server-owned brain and keeps that brain frozen during a game."""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from btd6ai.dist import CLIENT_VERSION, PROTOCOL_VERSION
from btd6ai.dist.archive import (
    build_zip, episode_arrays, knowledge_delta, snapshot_knowledge, write_zip)
from btd6ai.dist.cache import MapCache
from btd6ai.dist.controls import (
    ACTIONS, clear_latch, command_expired, load_latch, release_inputs, round_is_idle,
    validate_exploration, write_latch)
from btd6ai.dist.geometry import alignment_problems, field_for_screen
from btd6ai.dist.httpapi import ApiError, DiskGuard, header_value, public_error
from btd6ai.dist.httpapi import Client as HttpClient
from btd6ai.dist.identity import load_or_create
from btd6ai.dist.journal import Journal
from btd6ai.dist.paths import cache_dir, inbox_dir, open_start_path, safe_id, status_path
from btd6ai.dist import LEGACY_PROFILE, profile_from_packet
from btd6ai.dist.protocol import API, compatibility_errors, fingerprint, sha256_bytes, utc_now
from btd6ai.dist.recorder import GameRecorder
from btd6ai.dist import trace

LIMITATION = ("A remote kill cannot reach this PC while it is offline. "
              "The last heartbeat is the last moment the server could have been heard.")
CONNECTION_LABELS = {
    "connected": "connected",
    "pending_approval": "pending approval",
    "syncing": "syncing",
    "stale_session": "stale session",
    "offline_cache": "offline cached",
    "auth_failed": "auth failed",
    "incompatible": "incompatible profile",
    "identity_conflict": "identity conflict — restore the backed-up identity file",
    "stopped": "stopped",
    "waiting": "waiting for the server",
    "disconnected": "disconnected",
}
# The live server rejects JSON bodies over 1 MiB and game zips over 32 MiB.
JSON_BODY_LIMIT = 900_000
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


def pack_inventory(body, limit=JSON_BODY_LIMIT):
    """Split an inventory so each POST stays under the server's JSON body limit.

    A single game is sent even when that one entry is over the limit.
    The local `_unknown` bucket is omitted so an unnamed run is not assigned to a map.
    """
    header = {key: value for key, value in body.items() if key != "maps"}
    pieces = []
    for item in body.get("maps") or []:
        map_id = str(item.get("map_id") or "")
        if not map_id or map_id == "_unknown":
            continue
        games = list(item.get("games") or [])
        unsent = {}
        for packet in item.get("unsent_packets") or []:
            unsent[str(packet.get("game_id") or "")] = packet
        base = {key: value for key, value in item.items() if key not in ("games", "unsent_packets")}

        def emit(rows, base=base, unsent=unsent):
            packets = [unsent[str(game.get("game_id"))] for game in rows if str(game.get("game_id")) in unsent]
            pieces.append(dict(base, games=list(rows), unsent_packets=packets))

        if not games:
            emit([])
            continue
        chunk = []
        for game in games:
            trial = chunk + [game]
            envelope = dict(header, maps=[dict(base, games=trial, unsent_packets=[])])
            if chunk and len(json.dumps(envelope).encode("utf-8")) > limit:
                emit(chunk)
                chunk = [game]
            else:
                chunk = trial
        if chunk:
            emit(chunk)
    if not pieces:
        return [dict(header, maps=[])]
    batches = []
    current = []
    for piece in pieces:
        trial = current + [piece]
        if current and len(json.dumps(dict(header, maps=trial)).encode("utf-8")) > limit:
            batches.append(dict(header, maps=current))
            current = [piece]
        else:
            current = trial
    if current:
        batches.append(dict(header, maps=current))
    return batches


def _unique_specs(rows):
    seen = set()
    out = []
    for spec in rows:
        if not isinstance(spec, dict):
            continue
        key = (str(spec.get("map_id") or ""), str(spec.get("model_id") or spec.get("id") or ""), str(spec.get("sha256") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def receipt_matches(reply, game_id, digest, map_id):
    """A delivery counts only when the receipt names this exact packet."""
    if not isinstance(reply, dict) or reply.get("stored") is not True:
        return False
    if str(reply.get("game_id") or "") != str(game_id):
        return False
    if str(reply.get("sha256") or "").lower() != str(digest or "").lower():
        return False
    got_map = reply.get("map_id")
    if got_map not in (None, "") and str(got_map) != str(map_id):
        return False
    return True


def normalize_command(msg):
    """Accept a flat command or one nested under `command`. Flat fields win when both are set."""
    if not isinstance(msg, dict):
        return None
    nested = msg.get("command") if isinstance(msg.get("command"), dict) else {}
    out = dict(nested)
    for key in ("id", "action", "op", "device_id", "expires_at", "params", "session_id", "action_id"):
        if key in msg and msg.get(key) not in (None, ""):
            out[key] = msg[key]
    if not out.get("id"):
        out["id"] = str(out.get("action_id") or "")
    if not out.get("action") and not out.get("op"):
        return None
    return out


def _archived_identity(blob):
    """Map, game, fingerprint and model id stored inside the zip. Empty when the zip cannot be read."""
    import io
    import zipfile
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            meta = json.loads(zf.read("metadata.json").decode("utf-8"))
            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            except Exception:
                manifest = {}
    except Exception:
        return {}
    if not isinstance(meta, dict):
        meta = {}
    if not isinstance(manifest, dict):
        manifest = {}
    return {
        "map_id": str(meta.get("map_id") or manifest.get("map_id") or ""),
        "game_id": str(meta.get("game_id") or manifest.get("game_id") or ""),
        "fingerprint": str(meta.get("fingerprint") or manifest.get("fingerprint") or ""),
        "model_id": str(meta.get("model_id") or manifest.get("model_id") or ""),
    }


def apply_server_hero(cfg, hero_id):
    """Put the server's hero on the tower list. Returns False when the name is unknown."""
    from btd6ai.heroes import hero_by_id, tower_spec
    hero = hero_by_id(hero_id)
    if hero is None:
        return False
    spec = tower_spec(hero, True)
    cfg["towers"] = [t for t in (cfg.get("towers") or []) if not t.get("hero")]
    cfg["towers"].append(spec)
    prev = cfg.get("hero") if isinstance(cfg.get("hero"), dict) else {}
    cfg["hero"] = {
        "name": spec["name"],
        "hotkey": "u",
        "cost": int(hero["hard"]),
        "enabled": True,
        "as_tower": True,
        "save_from_round": int(prev.get("save_from_round", 8)),
    }
    return True


def _slot_positions(geometry, n_slots):
    spec = (geometry or {}).get("spec") if isinstance(geometry, dict) else {}
    rows = list((spec or {}).get("slots") or []) if isinstance(spec, dict) else []
    if not rows:
        rows = list((geometry or {}).get("slots") or [])
    by_index = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        index = row.get("id") if row.get("id") is not None else row.get("i")
        if index is None:
            continue
        try:
            by_index[int(index)] = (float(row.get("u") or 0.0), float(row.get("v") or 0.0))
        except (TypeError, ValueError):
            continue
    if len(by_index) == n_slots and all(i in by_index for i in range(n_slots)):
        return [by_index[i] for i in range(n_slots)]
    # No geometry yet: the hash still depends on the slot count and the index order.
    denom = max(1, n_slots)
    return [(i / denom, 0.0) for i in range(n_slots)]


def _warp_canonical(frame, matrix, width, height):
    """Local screenshot to the published reference frame. Alignment is not a stretch of the full desktop."""
    import cv2
    import numpy as np
    if frame is None:
        raise RuntimeError("calibration frame is missing")
    transform = np.asarray(matrix, dtype=float)
    inverse = np.linalg.inv(transform)
    return cv2.warpAffine(frame, inverse[:2].astype(np.float32), (int(width), int(height)))


def _local_field(cfg, geometry, matrix=None):
    screen = cfg.get("screen") or {}
    width = int(screen.get("w") or 1920)
    height = int(screen.get("h") or 1080)
    if matrix is not None:
        from btd6ai.dist.layout import apply_matrix, field_array
        corners = field_array(geometry)
        if corners:
            left, top = apply_matrix(matrix, [(corners[0], corners[1])])[0]
            right, bottom = apply_matrix(matrix, [(corners[2], corners[3])])[0]
            return {"left": left, "top": top, "width": max(1, right - left), "height": max(1, bottom - top)}
    if not geometry or not geometry.get("field"):
        return {"left": 0, "top": 0, "width": width, "height": height}
    field = geometry.get("field")
    if not isinstance(field, dict):
        return {"left": 0, "top": 0, "width": width, "height": height}
    ref = geometry.get("reference_screen") or {}
    base = (int(ref.get("w") or width), int(ref.get("h") or height))
    return field_for_screen((width, height), field, base)


class DistSession:
    def __init__(self, args, cfg, stop, log, local_dir):
        self.args = args
        self.cfg = cfg
        self.stop = stop
        self.log = log
        self.local_dir = local_dir
        dist = cfg.get("distributed") or {}
        self.map_id = safe_id(dist.get("map_id") or "skull_tweak", "map id")
        self.mode = str(dist.get("mode") or "test")
        self.hero = str(dist.get("hero") or "")
        self.allow_offline = bool(dist.get("allow_offline_cache", True))
        self.heartbeat_s = float(dist.get("heartbeat_s") or 5.0)
        self.base_url = str(dist.get("base_url") or "http://127.0.0.1:8765").rstrip("/")
        self.background = dist.get("background", True) is not False
        self.runs = args.runs
        self.identity = load_or_create(self.runs, dist.get("display_name") or "")
        retry_sleep = (lambda _seconds: None) if dist.get("fast_retry") else time.sleep
        self.http = HttpClient(
            self.base_url, self.identity["trainer_token"], log=log, sleep=retry_sleep,
            max_attempts=int(dist.get("max_attempts") or 6))
        self.cache = MapCache(self.runs, self.map_id)
        self.journal = Journal(os.path.join(cache_dir(self.runs, self.map_id, "queue"), "journal.jsonl"))
        self.trainer_id = ""
        self.session_id = ""
        self.revision = 0
        self.fingerprint = ""
        self.profile = dict(LEGACY_PROFILE)
        self.profile_error = ""
        self.connected = False
        self.connection = "disconnected"
        self.paused = False
        self._pause_from_alignment = False
        self.killed = load_latch(self.runs) is not None
        self.in_game = False
        self.ready = False
        self.installed = False
        self.block_reason = ""
        self.corrupt_block = False
        self.last_sync = ""
        self.last_heartbeat = ""
        self.last_error = ""
        self.archive_note = ""
        self.legacy_receipts = []
        self.legacy_problems = []
        self.sweep_revision = 0
        self.alignment_status = "waiting"
        self.alignment_rms = None
        self.align_M = None
        self.runtime_slots = []
        self.disabled_slots = []
        self.reference_ok = False
        self.sweep_job = {}
        self.sweep_cancel = False
        self.scan_fn = None
        self.play_enabled = True
        self.discover = False
        self.profile_ready = True
        self.calibration_job = {}
        self.calibration_phase = ""
        self.calibration_detail = ""
        self.calibration_cancel = False
        self.calibrate_fn = None
        self.frame_fn = None
        self.register_fn = None
        self._calibration_active = False
        self._calibration_status_at = 0.0
        self._calibration_fail_sent = False
        self._sweep_active = False
        self._next_align = 0.0
        self._enroll_attempt = 0
        self._next_enroll = 0.0
        self._net = threading.RLock()
        self._wake = threading.Event()
        self.active = {}
        self.staged_model = None
        self.staged_files = {}
        self.review = {}
        self.commands = []
        self._seen = set()
        self._ws_queue = []
        self.explore_percent = self._load_explore()
        self._explore_pending = self.explore_percent
        self.skip_armed = False
        self.sync_requested = False
        self.recorder = None
        self.game_id = ""
        self.game_started = 0.0
        self.start_accepted = False
        self.start_loop = False
        self._start_attempts = []
        self.server_held = False
        self.env = None
        self.last_game_towers = []
        self.pops_uploaded = None
        self.frozen = {}
        self._load_open_start()
        self.knowledge_before = {}
        self._lock = threading.Lock()
        self._threads = []
        self._closed = False
        self.hud = {"round": 0, "lives": 0, "money": 0, "task": "starting"}
        if self.killed:
            self.paused = True
            self.hud["task"] = "kill latched"
            self.log.warning("Kill switch is latched. Clear it from the server or this PC, then press Resume. No tower will be placed until then.")

    # ---------------------------------------------------------------- connection
    def _ws_url(self):
        base = self.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        return base + API + "/live"

    def _tower_names(self):
        return [str(t.get("name")) for t in (self.cfg.get("towers") or [])]

    def _n_slots(self):
        from btd6ai.dist.layout import canonical_slots
        slots = canonical_slots(self.cache.read_geometry() or {})
        if slots:
            return len(slots)
        return len(self.cfg.get("slots") or [])

    def select_profile(self, packet=None):
        """Choose the observation profile the server advertised. Legacy stays until v2 is named."""
        packet = self.cache.read_geometry() if packet is None else packet
        profile, err = profile_from_packet(packet or {})
        self.profile = profile
        self.profile_error = err
        if err:
            self.connection = "incompatible"
            self.block_reason = err
            self.ready = False
            self.log.warning("Observation profile rejected: %s", err)
        return profile

    def apply_profile(self, cfg=None):
        cfg = self.cfg if cfg is None else cfg
        cfg["observation"] = dict(self.profile or LEGACY_PROFILE)
        return cfg["observation"]

    def recompute_fingerprint(self):
        geometry = self.cache.read_geometry() or {}
        self.select_profile(geometry)
        self.revision = int(geometry.get("revision") or geometry.get("map_revision") or self.revision or 0)
        agent_cfg = self.cfg.get("agent") or {}
        positions = _slot_positions(geometry, self._n_slots())
        self.fingerprint = fingerprint(
            self.map_id, self.revision, self.mode, self.hero, self._tower_names(), positions,
            float(agent_cfg.get("gamma", 0.98)), int(agent_cfg.get("n_step", 8)), self.profile)
        self.apply_profile()
        return self.fingerprint

    def reload_knowledge(self, knowledge):
        """Replace the in-memory knowledge with the server file promoted for this game."""
        from btd6ai.buildmodel import Knowledge
        path = self.cache.knowledge_path()
        if knowledge is None or not os.path.exists(path):
            if knowledge is not None:
                knowledge.drop_retired()
            return knowledge
        fresh = Knowledge(path)
        for key in Knowledge.KEYS:
            setattr(knowledge, key, getattr(fresh, key))
        knowledge.drop_retired()
        return knowledge

    def _approval_due(self):
        return time.monotonic() >= self._next_enroll

    def _schedule_enroll(self):
        """Wait at least two heartbeat intervals, then back off, so approval is not polled in a tight loop."""
        self._enroll_attempt += 1
        step = min(4, max(0, self._enroll_attempt - 1))
        delay = min(30.0, max(2.0 * self.heartbeat_s, self.heartbeat_s * (2 ** step)))
        self._next_enroll = time.monotonic() + delay

    def _session_live_locked(self):
        return bool(self.connected and self.session_id and self.connection == "connected" and not self._closed)

    def _note_handshake_error(self, exc, stage):
        """Record one handshake failure. Does not mint an identity or a session id."""
        if self._closed:
            return
        detail = public_error(getattr(exc, "body", None), self.identity.get("trainer_token") or "")
        self.last_error = ("HTTP %s %s" % (exc.status, detail)).strip()
        self.connected = False
        if exc.status == 401 and stage == "register":
            self.http.auth_blocked = True
            self.session_id = ""
            self.connection = "auth_failed"
            self.block_reason = detail or (
                "credentials were rejected. Retries are stopped. "
                "Restore the backed-up identity.json. A new identity will not be created.")
            self.log.warning("Authentication failed: %s", self.block_reason)
        elif exc.status == 401:
            self.session_id = ""
            self.connection = "stale_session"
            self.block_reason = detail or "the session expired; reconnecting with the saved identity"
        elif exc.status == 403:
            self.http.auth_blocked = False
            self.session_id = ""
            self.connection = "pending_approval"
            self.block_reason = detail or "waiting for the host to approve this trainer"
            self._schedule_enroll()
        elif exc.status == 409 and stage == "register":
            self.connection = "identity_conflict"
            self.block_reason = detail or "this device id is already registered with a different token"
            if "identity.json" not in self.block_reason:
                self.block_reason += ". Restore the backed-up identity.json. A new identity will not be created."
            self.log.warning("%s", self.block_reason)
        elif exc.status in (400, 409, 422):
            self.connection = "incompatible"
            self.block_reason = detail or "the server rejected this map, mode, or profile"
            self.log.warning("%s", self.block_reason)
        elif exc.status == 0:
            self._consider_offline(self.last_error or "could not reach the server")
        else:
            self._consider_offline(self.last_error or "could not reach the server")
        self.publish_status()

    def _ensure_session_locked(self):
        """Register and connect once. A live session is reused. Pending approval waits out its backoff."""
        if self._closed or self.connection in ("auth_failed", "identity_conflict"):
            return False
        if self._session_live_locked():
            return True
        if self.connection == "pending_approval" and not self._approval_due():
            return False
        try:
            self._register_and_connect_locked()
        except ApiError:
            return False
        return self._session_live_locked()

    def bootstrap(self):
        """Register, sync, and apply the server hero. Does not start a game."""
        self.recompute_fingerprint()
        self._restore_calibration_job()
        try:
            self.full_sync()
        except Exception as exc:
            if not self._closed and self.connection not in (
                    "pending_approval", "auth_failed", "identity_conflict", "incompatible",
                    "offline_cache", "waiting", "stale_session"):
                self.last_error = public_error(str(exc), self.identity.get("trainer_token") or "")
                self._consider_offline("%s: %s" % (type(exc).__name__, self.last_error))
        self._apply_cached_hero()
        self.publish_status()
        if self.background and not self._closed:
            self._start_threads()
        return self.connection

    def _consider_offline(self, reason):
        self.connected = False
        manifest = self.cache.read_manifest() if self.cache.has_verified_model() else None
        if self.allow_offline and manifest and not self.corrupt_block:
            self.connection = "offline_cache"
            self.block_reason = ""
            self.log.info("Server unreachable. Using the last verified cache for %s. %s", self.map_id, LIMITATION)
        else:
            self.connection = "waiting"
            self.block_reason = reason or "waiting for a server model"
            self.log.info("No verified server model is available yet. This PC will not start from its own brain.")

    def _register_and_connect(self):
        with self._net:
            self._register_and_connect_locked()

    def _register_and_connect_locked(self):
        """Caller holds the handshake lock. A connect without a session id is not a success."""
        if self.connection == "auth_failed" or (self.http.auth_blocked and self.connection == "auth_failed"):
            raise ApiError(401, {"error": "credentials were rejected"}, False)
        body = {
            "device_id": self.identity["device_id"],
            "trainer_token": self.identity["trainer_token"],
            "display_name": self.identity["display_name"],
            "requested_at": utc_now(),
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
        }
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/register", body=body)
        except ApiError as exc:
            self._note_handshake_error(exc, "register")
            raise
        if isinstance(reply, dict) and reply.get("trainer_id"):
            self.trainer_id = str(reply["trainer_id"])
        connect = {
            "device_id": self.identity["device_id"],
            "display_name": self.identity["display_name"],
            "requested_at": utc_now(),
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "mode": self.mode,
            "hero": self.hero,
            "fingerprint": self.fingerprint,
            "session_id": self.session_id,
        }
        if not self.discover:
            connect["map_id"] = self.map_id
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/connect", body=connect)
        except ApiError as exc:
            detail = public_error(getattr(exc, "body", None), self.identity.get("trainer_token") or "")
            if (not self.discover and exc.status == 409
                    and "not provisioned" in str(detail).lower()):
                # An unknown slug must not be retried. Discovery connects with no map id.
                self.discover = True
                self.profile_ready = False
                connect.pop("map_id", None)
                try:
                    _status, reply, _hdr = self.http.call("POST", API + "/trainers/connect", body=connect)
                except ApiError as again:
                    self.connected = False
                    self.session_id = ""
                    self._note_handshake_error(again, "connect")
                    raise
            else:
                self.connected = False
                self.session_id = ""
                self._note_handshake_error(exc, "connect")
                raise
        session_id = ""
        if isinstance(reply, dict):
            session_id = str(reply.get("session_id") or "").strip()
        if not session_id:
            self.connected = False
            self.session_id = ""
            self.connection = "waiting"
            self.block_reason = "server connect did not return a session id"
            self.last_error = self.block_reason
            self.publish_status()
            raise ApiError(0, {"error": self.block_reason}, False)
        self.session_id = session_id
        self.http.session_id = session_id
        self.http.auth_blocked = False
        if isinstance(reply, dict) and reply.get("sweep_revision") is not None:
            self.sweep_revision = int(reply.get("sweep_revision") or self.sweep_revision or 0)
        self.http.invalid = False
        self.connected = True
        self.connection = "connected"
        self.last_error = ""
        self.block_reason = ""
        self._enroll_attempt = 0
        if isinstance(reply, dict):
            server_hero = str(reply.get("hero") or "")
            if server_hero and server_hero != self.hero:
                self.hero = server_hero
                if not apply_server_hero(self.cfg, server_hero):
                    self.block_reason = "server selected an unknown hero %s" % server_hero
                    self.ready = False
                self.recompute_fingerprint()
            if reply.get("map_revision") is not None:
                self.revision = int(reply.get("map_revision") or 0)
        if self.discover:
            self.profile_ready = False
            self.block_reason = "waiting for a calibration assignment or a published map"
        else:
            self.profile_ready = True
        self.log.info("Connected as %s (%s) for %s / %s / hero %s",
                      self.identity["display_name"], self.identity["device_id"],
                      "(unprovisioned)" if self.discover else self.map_id, self.mode, self.hero or "(server)")

    def _apply_cached_hero(self):
        manifest = self.cache.read_manifest() or {}
        hero = self.hero or str(manifest.get("hero") or "")
        if hero:
            self.hero = hero
            apply_server_hero(self.cfg, hero)
            self.recompute_fingerprint()

    def full_sync(self):
        """Inventory, uploads the server asked for, then the server's current artifacts.

        When a session is already live, that session is reused. Otherwise the handshake
        runs first. Nothing that needs a session is sent while approval is still pending.
        """
        with self._net:
            if self._closed:
                return
            if self.connection in ("auth_failed", "identity_conflict"):
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
            try:
                self._full_sync_locked()
            except ApiError as exc:
                if self._closed:
                    return
                if exc.status == 401:
                    self.session_id = ""
                    self.connected = False
                    self.connection = "stale_session"
                if exc.status == 401 and self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                        return
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                self._note_handshake_error(exc, "sync")

    def _full_sync_locked(self):
        """Caller holds the handshake lock and a live session. Does not open another session."""
        if not self._session_live_locked():
            return
        prior = self.connection
        self.connection = "syncing"
        self.publish_status()
        if self.discover and not self.profile_ready:
            # No profile exists yet. Inventory and brain fetch would 404 or attach the wrong map.
            self.connection = "connected"
            self.last_sync = utc_now()
            self.publish_status()
            return
        merged = {"already_stored": [], "conflicts": [], "upload": [], "models": [], "knowledge": [], "geometry": []}
        try:
            self._full_sync_body(merged)
        except BaseException:
            if not self._closed and self.connection == "syncing":
                self.connected = False
                self.connection = prior if prior not in ("syncing", "connected") else "stale_session"
            raise
        self.last_sync = utc_now()
        self.sync_requested = False
        if not self._closed:
            self.connected = True
            self.connection = "connected"
            self.last_error = ""
        self.publish_status()

    def _full_sync_body(self, merged):
        for body in pack_inventory(self.inventory_body()):
            _status, reply, _hdr = self.http.call("POST", API + "/sync/inventory", body=body)
            if not isinstance(reply, dict):
                continue
            for key in merged:
                merged[key].extend(reply.get(key) or [])
            # `known` is the older name for the conflicts list.
            merged["conflicts"].extend(reply.get("known") or [])
        for item in merged["already_stored"]:
            self._apply_server_record(item)
        for item in merged["conflicts"]:
            self._apply_server_record(item)
        for item in merged["upload"]:
            if item.get("kind") != "game":
                self._send_requested(item)
        for spec in _unique_specs(merged["geometry"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            self._fetch_bytes("geometry", spec)
        self.recompute_fingerprint()
        pinned_model = ""
        for spec in _unique_specs(merged["models"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            if spec.get("fingerprint") and spec.get("fingerprint") != self.fingerprint:
                continue
            self._fetch_model(spec)
            pinned_model = str(spec.get("model_id") or spec.get("id") or pinned_model)
        for spec in _unique_specs(merged["knowledge"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            if spec.get("fingerprint") and spec.get("fingerprint") != self.fingerprint:
                continue
            self._fetch_bytes("knowledge", spec, model_id=pinned_model)
        self._fetch_reference()
        self._upload_pending_all()
        self.publish_status()

    def inventory_body(self):
        """Every local map the cache knows about, plus legacy run files. No credentials."""
        maps = {}
        root = os.path.join(self.runs, "_distributed", "maps")
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                maps[name] = {"map_id": name, "games": [], "unsent_packets": [], "legacy": {}, "model": {}}
        maps.setdefault(self.map_id, {"map_id": self.map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
        for _name, journal in self._journals():
            for map_id, rows in journal.by_map().items():
                bucket = maps.setdefault(map_id, {"map_id": map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
                for row in rows:
                    bucket["games"].append({"game_id": row["game_id"], "sha256": row["sha256"], "uploaded": row["uploaded"]})
                    if not row["uploaded"]:
                        bucket["unsent_packets"].append({
                            "game_id": row["game_id"], "sha256": row["sha256"], "bytes": row["bytes"]})
        self._add_legacy(maps)
        return {
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "requested_at": utc_now(),
            "maps": list(maps.values()),
        }

    def _known_profiles(self):
        """Exact (map, mode) folders this trainer may offer. Other names are not guessed onto a map."""
        profiles = {(self.map_id, self.mode)}
        extra = (self.cfg.get("distributed") or {}).get("profiles") or []
        if isinstance(extra, list):
            for row in extra:
                if isinstance(row, dict) and row.get("map_id") and row.get("mode"):
                    profiles.add((safe_id(str(row["map_id"]), "map id"), str(row["mode"])))
        return profiles

    def _canonical_run(self, map_id, mode):
        return "%s__%s" % (map_id, mode)

    def _retired_run(self, name):
        low = name.lower()
        return name.count("__") != 1 or "retired" in low or "backup" in low

    def _add_legacy(self, maps):
        """Offer only the exact configured run folder for each known profile.

        A retired or backup folder must not replace that entry, even when its name sorts later.
        Folders that do not match a known profile stay out of the map inventory.
        """
        self.legacy_problems = []
        if not os.path.isdir(self.runs):
            return
        profiles = self._known_profiles()
        chosen = {}
        for name in sorted(os.listdir(self.runs)):
            if name.startswith("_"):
                continue
            folder = os.path.join(self.runs, name)
            if not os.path.isdir(folder):
                continue
            if self._retired_run(name):
                continue
            map_id, mode = name.split("__", 1)
            if (map_id, mode) not in profiles:
                continue
            if map_id in chosen:
                continue
            legacy = self._legacy_folder(folder, name)
            legacy["unknown_ancestry"] = False
            legacy["run"] = name
            chosen[map_id] = legacy
        for map_id, legacy in chosen.items():
            bucket = maps.setdefault(map_id, {"map_id": map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
            bucket["legacy"] = legacy
            if legacy.get("model"):
                # Hash only. Local weights are never uploaded.
                bucket["model"] = dict(legacy["model"])

    def _legacy_folder(self, folder, name):
        legacy = {}
        for label, filename in (("replay", "replay.npz"), ("knowledge", "knowledge.json"), ("model", "model.npz")):
            path = os.path.join(folder, filename)
            if not os.path.isfile(path):
                continue
            try:
                size = os.path.getsize(path)
                with open(path, "rb") as fh:
                    digest = sha256_bytes(fh.read())
            except OSError as exc:
                note = "runs/%s/%s could not be read (%s) and was left in place" % (name, filename, type(exc).__name__)
                self.legacy_problems.append(note)
                self.log.warning("%s", note)
                continue
            entry = {
                "present": True,
                "sha256": digest,
                "bytes": int(size),
                "path_label": "runs/%s/%s" % (name, filename),
                "informational": label == "model",
            }
            if label != "model" and size > MAX_UPLOAD_BYTES:
                entry["oversized"] = True
                note = "runs/%s/%s is %d bytes, over the %d byte upload limit, and was left in place" % (
                    name, filename, size, MAX_UPLOAD_BYTES)
                self.legacy_problems.append(note)
                self.log.warning("%s", note)
            legacy[label] = entry
        return legacy

    def _run_inside(self, folder):
        """A single run-folder name inside runs/, or None when the path is not safe to read."""
        if not folder or folder in (".", "..") or os.path.basename(folder) != folder:
            return None
        if any(ch in folder for ch in "/\\:"):
            return None
        root = os.path.realpath(self.runs)
        path = os.path.realpath(os.path.join(self.runs, folder))
        try:
            if os.path.commonpath([root, path]) != root:
                return None
        except ValueError:
            return None
        if path == root or not os.path.isdir(path):
            return None
        return path

    def _journals(self):
        """One journal per map, so a pending game keeps the map it was played on."""
        found = []
        root = os.path.join(self.runs, "_distributed", "maps")
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                path = os.path.join(root, name, "queue", "journal.jsonl")
                if not os.path.isfile(path):
                    continue
                found.append((name, self.journal if name == self.map_id else Journal(path)))
        if not any(name == self.map_id for name, _journal in found):
            found.append((self.map_id, self.journal))
        return found

    def _upload_pending_all(self):
        for map_id, journal in self._journals():
            for row in journal.pending():
                # Upload through the journal that owns the row so its status is the one that gets saved.
                owner = self.journal if map_id == self.map_id else journal
                saved = self.journal
                self.journal = owner
                try:
                    self._upload_game(row.get("map_id") or map_id, row.get("game_id") or "")
                finally:
                    self.journal = saved
            for row in list(journal.rows):
                if row.get("status") == "stored" and str(row.get("review_state") or "") in (
                        "additional_review", "held", "review", "pending", ""):
                    self._settle_review(self.env, row.get("map_id") or map_id, row.get("game_id") or "")

    def _apply_server_record(self, item):
        """Reconcile one inventory or status record. A hash mismatch is never marked delivered."""
        if not isinstance(item, dict):
            return
        map_id = str(item.get("map_id") or "")
        game_id = str(item.get("game_id") or "")
        server_sha = str(item.get("sha256") or "")
        if not map_id or not game_id or not server_sha:
            return
        for _name, journal in self._journals():
            row = journal.get(map_id, game_id)
            if row is None:
                continue
            local = str(row.get("sha256") or "")
            if local.lower() != server_sha.lower():
                row["status"] = "conflict"
                row["last_error"] = "server has different bytes for this game id"
            elif item.get("stored") is True:
                row["status"] = "stored"
                row["review_state"] = str(item.get("review_state") or row.get("review_state") or "")
                row["training"] = str(item.get("training") or row.get("training") or "")
                row["duplicate"] = bool(item.get("duplicate"))
                if item.get("review_towers") is not None:
                    row["review_towers"] = item.get("review_towers")
                if item.get("additional_review_remaining") is not None:
                    row["additional_review_remaining"] = item.get("additional_review_remaining")
            else:
                return
            try:
                journal.upsert(row)
            except DiskGuard:
                self.log.error("could not record an existing receipt; the local zip is kept")
            return

    def _send_requested(self, item):
        kind = str(item.get("kind") or "game")
        map_id = str(item.get("map_id") or self.map_id)
        if kind == "model":
            self.log.info("Refusing to upload local weights. A model hash is informational only.")
            return
        if kind == "game":
            self._upload_game(map_id, str(item.get("game_id") or ""), forced=True)
            return
        if kind in ("legacy_replay", "legacy_knowledge"):
            self._upload_legacy(item)

    def _upload_legacy(self, item):
        label = "replay.npz" if item.get("kind") == "legacy_replay" else "knowledge.json"
        # The server names the run folder. We only read a canonical profile folder inside runs/.
        folder = str(item.get("run") or "")
        path_dir = self._run_inside(folder)
        map_id = str(item.get("map_id") or "")
        mode = str(item.get("mode") or "")
        if not mode and folder.count("__") == 1:
            named_map, named_mode = folder.split("__", 1)
            if named_map == map_id:
                mode = named_mode
        expected = self._canonical_run(map_id, mode) if map_id and mode else ""
        if path_dir is None or not expected or folder != expected or (map_id, mode) not in self._known_profiles() or self._retired_run(folder):
            note = "legacy import skipped: %s is not the canonical %s run" % (folder or "(missing)", map_id or "map")
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        if item.get("unknown_ancestry"):
            self.log.warning("legacy import skipped: %s has unknown ancestry", folder)
            return
        path = os.path.join(path_dir, label)
        if not os.path.isfile(path):
            note = "legacy import skipped: %s is missing and was not replaced" % path
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            note = "legacy import skipped: %s could not be read (%s) and was left in place" % (path, type(exc).__name__)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        if size > MAX_UPLOAD_BYTES:
            note = "legacy import skipped: %s is %d bytes, over the %d byte limit, and was left in place" % (
                path, size, MAX_UPLOAD_BYTES)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            note = "legacy import skipped: %s could not be read (%s) and was left in place" % (path, type(exc).__name__)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        digest = sha256_bytes(data)
        want = str(item.get("sha256") or "")
        if want and want.lower() != digest.lower():
            note = "legacy import skipped: %s no longer matches the hash that was offered" % folder
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        headers = {
            "X-Map-Id": map_id,
            "X-Kind": str(item.get("kind")),
            "X-Sha256": digest,
            "X-Filename": label,
            "X-Unknown-Ancestry": "0",
            "Content-Type": "application/octet-stream",
        }
        _status, reply, _hdr = self.http.call("POST", API + "/sync/import", raw=data, headers=headers, timeout=120.0)
        self._remember_legacy(item, reply, digest, len(data))

    def _remember_legacy(self, item, reply, digest, size):
        """A historical file is an archive for the server to inspect, not a new training job."""
        body = reply if isinstance(reply, dict) else {}
        review = str(body.get("review_state") or "held")
        training = str(body.get("training") or "not_promised")
        row = {
            "map_id": str(item.get("map_id") or ""),
            "kind": str(item.get("kind") or ""),
            "sha256": digest,
            "bytes": int(size),
            "review_state": review,
            "training": training,
            "stored": body.get("stored") is True,
            "duplicate": bool(body.get("duplicate")),
        }
        self.legacy_receipts = [old for old in self.legacy_receipts
                                if not (old.get("map_id") == row["map_id"] and old.get("kind") == row["kind"]
                                        and old.get("sha256") == digest)]
        self.legacy_receipts.append(row)
        self.log.info("Historical %s for %s stored as %s (%s). It is not a new training job.",
                      row["kind"], row["map_id"], review, training)

    def _fetch_model(self, spec):
        model_id = str(spec.get("model_id") or spec.get("id") or "")
        want = str(spec.get("sha256") or "")
        if want and want == self.cache.model_sha() and not self.corrupt_block:
            self.active = dict(spec)
            self.log.info("Server model %s is already the verified cache. Bytes reused.", model_id or want[:12])
            return
        query = {"map_id": self.map_id, "fingerprint": self.fingerprint}
        path = API + "/models/" + model_id if model_id else API + "/models/latest"
        try:
            _status, data, hdrs = self.http.call("GET", path, query=query, accept_raw=True, timeout=120.0)
        except ApiError as exc:
            if exc.status == 404:
                self.block_reason = "server has no compatible model for this map yet"
                self.ready = False
                return
            raise
        if isinstance(data, dict):
            self.block_reason = str(data.get("error") or data.get("reason") or "model was not a weight file")
            return
        announced = header_value(hdrs, "X-Sha256") or want
        ok, staged, err = self.cache.stage("model", model_id or "latest", data, announced or want)
        if not ok:
            self.corrupt_block = True
            self.block_reason = err or "corrupt model download"
            self.ready = False
            self.log.error("Model download rejected. The previous cache is unchanged. %s", self.block_reason)
            return
        manifest = {
            "model_id": model_id,
            "version": spec.get("version"),
            "sha256": announced or sha256_bytes(data),
            "schema": spec.get("schema") or "btd6ai-npz-1",
            "hero": self.hero,
            "map_id": self.map_id,
            "fingerprint": self.fingerprint,
            "mode": self.mode,
        }
        # A higher number already on disk does not win. The server's file is the brain.
        if self.in_game:
            self.staged_model = {"path": staged, "manifest": manifest}
            self.log.info("A new model arrived during a game. It stays staged until this game ends.")
            return
        self._activate_staged(staged, manifest)

    def _activate_staged(self, path, manifest):
        ok, err = self.cache.activate_model(path, manifest)
        if not ok:
            self.corrupt_block = True
            self.block_reason = err
            self.ready = False
            self.log.error("%s", err)
            return
        self.corrupt_block = False
        self.block_reason = ""
        self.active = dict(manifest)
        self.staged_model = None
        self.installed = False
        self.log.info("Activated server model %s version %s", manifest.get("model_id"), manifest.get("version"))

    def _fetch_bytes(self, kind, spec, model_id=""):
        paths = []
        if kind == "knowledge":
            # The model id pins the knowledge to the weights inventory just selected.
            if model_id:
                paths.append(API + "/models/" + model_id + "/knowledge")
            paths.append(API + "/knowledge/latest")
        else:
            paths.append(API + "/maps/" + str(spec.get("map_id") or self.map_id))
        query_fp = self.fingerprint
        if kind == "geometry" and not self.cache.read_geometry():
            # The fingerprint is computed from this file, so the first request cannot name it yet.
            query_fp = ""
        query = {"map_id": spec.get("map_id") or self.map_id}
        if kind == "geometry":
            # The inventory sha may be the seed hash. The response header is the terrain that was sent.
            if spec.get("sweep_revision"):
                query["sweep_revision"] = spec.get("sweep_revision")
        else:
            query["fingerprint"] = query_fp
        data = None
        hdrs = {}
        for path in paths:
            try:
                _status, data, hdrs = self.http.call("GET", path, query=query, accept_raw=True)
                break
            except ApiError as exc:
                if exc.status == 404 and path != paths[-1]:
                    continue
                if exc.status == 404:
                    return
                raise
        if not isinstance(data, (bytes, bytearray)):
            self.corrupt_block = True
            self.block_reason = "corrupt %s download; the body was not raw bytes" % kind
            self.ready = False
            self.log.error(self.block_reason)
            return
        blob = bytes(data)
        announced = header_value(hdrs, "X-Sha256")
        if kind == "geometry" and announced:
            want = announced
        else:
            want = str(spec.get("sha256") or announced or "")
        if want and sha256_bytes(blob) != want:
            self.corrupt_block = True
            self.block_reason = "corrupt %s download; the previous copy is unchanged" % kind
            self.ready = False
            self.log.error(self.block_reason)
            return
        ok, staged, err = self.cache.stage(kind, "latest", blob, sha256_bytes(blob))
        if not ok:
            self.block_reason = err
            return
        if self.in_game:
            self.staged_files[kind] = staged
            return
        self.cache.activate_json(kind, staged, sha256_bytes(blob))
        if kind == "geometry":
            self.recompute_fingerprint()
            self._note_geometry()

    def _fetch_reference(self):
        """Optional calibration image. A missing route leaves local calibration as it is."""
        try:
            _status, data, _hdrs = self.http.call(
                "GET", API + "/maps/" + self.map_id + "/reference", accept_raw=True, timeout=60.0)
        except ApiError:
            return
        if not isinstance(data, (bytes, bytearray)) or not data:
            return
        from btd6ai.dist.layout import reference_sha
        want = reference_sha(self.cache.read_geometry() or {})
        announced = header_value(_hdrs, "X-Sha256")
        got = sha256_bytes(bytes(data))
        if (want and got != want) or (announced and got != announced):
            self.reference_ok = False
            self.alignment_status = "failed"
            self.block_reason = "the map reference image did not match its published hash"
            self.log.error(self.block_reason)
            return
        self.reference_ok = True
        self._note_geometry()
        dest = os.path.join(cache_dir(self.runs, self.map_id, "geometry"), "reference.jpg")
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        except OSError:
            self.log.info("the map reference image could not be saved; calibration is unchanged")

    def _needs_alignment(self):
        from btd6ai.dist.layout import has_canonical
        return has_canonical(self.cache.read_geometry() or {})

    def _note_geometry(self):
        """A new terrain revision keeps the slot transform. A new reference must be registered again."""
        from btd6ai.dist.layout import has_canonical, reference_sha, sweep_revision
        packet = self.cache.read_geometry() or {}
        rev = sweep_revision(packet)
        if rev:
            self.sweep_revision = rev
        if not has_canonical(packet):
            return
        if self.align_M is not None and self.alignment_status == "verified" and self.reference_ok:
            self._apply_transform(self.align_M, self.alignment_rms)
        else:
            self.alignment_status = "waiting"
            self.runtime_slots = []
        if reference_sha(packet) and not self.reference_ok:
            self.alignment_status = "waiting"

    def _apply_transform(self, matrix, rms):
        from btd6ai.dist.layout import apply_matrix, canonical_slots, dartling_spot, slot_aims, terrain_cells
        packet = self.cache.read_geometry() or {}
        slots = canonical_slots(packet)
        if not slots:
            return False
        local = apply_matrix(matrix, [item["xy"] for item in slots])
        self.align_M = matrix
        self.runtime_slots = [list(point) for point in local]
        self.cfg["slots"] = [list(point) for point in local]
        self.cfg["slot_kinds"] = [item["kind"] for item in slots]
        self.cfg["slot_big"] = [bool(item["large"]) for item in slots]
        self.cfg["slot_room"] = [int(item.get("room") or 0) for item in slots]
        screen = self.cfg.get("screen") or {}
        width, height = int(screen.get("w") or 0), int(screen.get("h") or 0)
        spot = dartling_spot(packet)
        if spot is not None:
            mapped = apply_matrix(matrix, [spot])[0]
            if width > 0 and height > 0 and not (0 <= mapped[0] < width and 0 <= mapped[1] < height):
                self.cfg["dartling_spot"] = None
                self.log.warning("The server Dartling target is off this screen. Aiming will not click it.")
            else:
                self.cfg["dartling_spot"] = [int(mapped[0]), int(mapped[1])]
        aims = slot_aims(packet)
        if aims:
            local_aims = []
            for aim in aims:
                if aim is None:
                    local_aims.append(None)
                    continue
                point = apply_matrix(matrix, [aim])[0]
                if width > 0 and height > 0 and not (0 <= point[0] < width and 0 <= point[1] < height):
                    local_aims.append(None)
                else:
                    local_aims.append([int(point[0]), int(point[1])])
            self.cfg["slot_aim"] = local_aims
        disabled = []
        if width > 0 and height > 0:
            disabled = [i for i, (x, y) in enumerate(local) if not (0 <= x < width and 0 <= y < height)]
        hud_off = self._hud_slots(local, width, height)
        disabled = sorted(set(disabled) | set(hud_off))
        self.disabled_slots = disabled
        self.cfg["slot_off"] = list(disabled)
        land, water, step = terrain_cells(packet, matrix)
        land, water = self._mask_terrain(land, width, height), self._mask_terrain(water, width, height)
        self._terrain = (land, water, step)
        self.alignment_rms = None if rms is None else float(rms)
        self.alignment_status = "verified"
        self._terrain_key = (int(self.sweep_revision or 0), tuple(self.runtime_slots))
        if self.disabled_slots:
            self.log.warning("Alignment left %d slots off on this screen: %s",
                             len(self.disabled_slots), ", ".join(str(i) for i in self.disabled_slots))
        else:
            self.log.info("Alignment verified. RMS %s. All %d slots are on this screen.",
                          self.alignment_rms, len(self.runtime_slots))
        if str(self.block_reason).startswith("calibrate this screen"):
            self.block_reason = ""
        return True

    def _hud_slots(self, points, width, height):
        if width <= 0 or height <= 0:
            return []
        try:
            from btd6ai import slotscan
            slotscan.fit_screen(width, height)
        except Exception:
            return []
        return [i for i, (x, y) in enumerate(points) if slotscan.in_hud(x, y)]

    def _mask_terrain(self, points, width, height):
        if width <= 0 or height <= 0:
            return list(points)
        try:
            from btd6ai import slotscan
            slotscan.fit_screen(width, height)
        except Exception:
            slotscan = None
        kept = []
        for x, y in points:
            if not (0 <= x < width and 0 <= y < height):
                continue
            if slotscan is not None and slotscan.in_hud(x, y):
                continue
            kept.append((x, y))
        return kept

    def verify_alignment(self, env=None, matrix=None, frame=None):
        """Register this screen to the published reference. Does not move slots or rewrite the standalone map file."""
        if not self._needs_alignment():
            self.alignment_status = "verified"
            return True
        if self.in_game:
            return self.alignment_status == "verified"
        if matrix is None:
            matrix, rms = self._register_frame(env, frame)
            if matrix is None:
                self.alignment_status = "failed" if rms == "failed" else "waiting"
                self.block_reason = "calibrate this screen against the server map before play"
                return False
        else:
            rms = 0.0
        return self._apply_transform(matrix, rms)

    def _register_frame(self, env, frame):
        from btd6ai import screenmap
        from btd6ai.dist.layout import reference_sha
        packet = self.cache.read_geometry() or {}
        path = os.path.join(cache_dir(self.runs, self.map_id, "geometry"), "reference.jpg")
        if not self.reference_ok or not os.path.isfile(path):
            return None, "waiting"
        if frame is None and env is not None and getattr(env, "game", None) is not None:
            try:
                frame = env.game.frame()
            except Exception:
                frame = None
        if frame is None:
            return None, "waiting"
        try:
            import cv2
            ref = cv2.imread(path)
        except Exception:
            ref = None
        if ref is None:
            return None, "failed"
        from btd6ai.dist.layout import reference_scale
        ref_scale = reference_scale(packet, ref.shape[1])
        screen = self.cfg.get("screen") or {}
        screen_w = float(screen.get("w") or 0)
        img_scale = (float(frame.shape[1]) / screen_w) if screen_w > 0 else 1.0
        fit = screenmap.register(ref, ref_scale, frame, img_scale)
        if not fit or not fit.get("ok"):
            self.alignment_rms = None if not fit else fit.get("rms")
            return None, "failed"
        if reference_sha(packet) and not self.reference_ok:
            return None, "failed"
        return fit.get("M"), fit.get("rms")

    def apply_runtime(self, env):
        """Put the transformed canonical slots and server terrain on this game. Safe only between games."""
        if self.in_game or env is None or not self._needs_alignment():
            return
        if self.alignment_status != "verified" or not self.runtime_slots:
            return
        model = getattr(env, "model", None)
        if model is not None:
            model.slots = [tuple(point) for point in self.runtime_slots]
            model.n_slots = len(model.slots)
            model.slot_kind = list(self.cfg.get("slot_kinds") or [])
            model.slot_off = set(self.disabled_slots)
            model.slot_big = list(self.cfg.get("slot_big") or [])
            if self.cfg.get("slot_room"):
                model.slot_room = list(self.cfg.get("slot_room") or [])
        env._server_terrain = getattr(self, "_terrain", ([], [], 20))
        env._valid_pts = None
        env.cfg = self.cfg

    def slots_are_canonical(self, env=None):
        from btd6ai.dist.layout import slots_match
        if not self._needs_alignment():
            return True
        if self.alignment_status != "verified":
            return False
        actual = None
        if env is not None and getattr(env, "model", None) is not None:
            actual = getattr(env.model, "slots", None)
        if actual is None:
            actual = self.cfg.get("slots") or []
        return slots_match(actual, self.runtime_slots)

    # ---------------------------------------------------------------- weights
    def attach(self, agent, env):
        """Load the verified server weights into memory. Never writes them back."""
        agent.distributed = True
        self.env = env
        if self.profile_error:
            self.ready = False
            self.block_reason = self.profile_error
            self.hud["task"] = "incompatible observation"
            self.publish_status()
            return False
        if int(getattr(env.model, "obs_dim", 0) or 0) != int((self.profile or {}).get("obs_dim") or 0):
            self.ready = False
            self.block_reason = "observation size %s does not match the server profile %s" % (
                getattr(env.model, "obs_dim", 0), (self.profile or {}).get("obs_dim"))
            self.hud["task"] = "incompatible observation"
            self.publish_status()
            return False
        errors, _hidden = compatibility_errors(env.model)
        if errors:
            self.ready = False
            self.block_reason = "; ".join(errors)
            self.hud["task"] = "incompatible brain"
            self.log.error("Distributed play is blocked: %s", self.block_reason)
            self.publish_status()
            return False
        if self.corrupt_block:
            self.ready = False
            self.publish_status()
            return False
        if str(self.block_reason).startswith("server selected an unknown hero"):
            self.ready = False
            self.publish_status()
            return False
        if self.connection in ("pending_approval", "auth_failed", "identity_conflict"):
            self.ready = False
            self.publish_status()
            return False
        if not self.cache.has_verified_model():
            self.ready = False
            if self.connection == "offline_cache":
                self.block_reason = "offline cache failed verification"
            elif not self.block_reason:
                self.block_reason = "waiting for the server to publish a compatible model"
            self.hud["task"] = "waiting for model"
            self.log.info(self.block_reason)
            self.publish_status()
            return False
        if self.connection == "waiting" and not self.allow_offline:
            self.ready = False
            self.publish_status()
            return False
        try:
            agent.install_published(self.cache.active_model_path())
        except Exception as exc:
            self.ready = False
            self.corrupt_block = True
            self.block_reason = "could not activate the server model: %s" % exc
            self.log.error(self.block_reason)
            self.publish_status()
            return False
        self.installed = True
        self.block_reason = ""
        self.apply_runtime(env)
        if self._needs_alignment() and not self.slots_are_canonical(env):
            self.ready = False
            self.block_reason = "calibrate this screen against the server map before play"
            self.hud["task"] = "waiting for alignment"
            self.publish_status()
            return False
        self.ready = self.connection in ("connected", "offline_cache") and not self.corrupt_block
        if not self.active:
            self.active = self.cache.read_manifest() or {}
        self.hud["task"] = "ready"
        self.publish_status()
        return self.ready

    def ready_for_game(self):
        if self._calibration_active or str((self.calibration_job or {}).get("status") or "") in (
                "scanning", "submitting", "submitted"):
            return False
        if self.killed or self.corrupt_block or self.block_reason or self.server_held:
            return False
        if self._unsettled_review():
            return False
        if not self.installed or not self.ready:
            return False
        if self._needs_alignment() and not self.slots_are_canonical():
            return False
        return self.connection in ("connected", "offline_cache")

    def promote_pending(self, agent, env):
        """Between games: a staged server model becomes the one the next game uses."""
        if self.staged_model:
            staged = self.staged_model
            self.staged_model = None
            self._activate_staged(staged["path"], staged["manifest"])
        for kind, path in list(self.staged_files.items()):
            try:
                with open(path, "rb") as fh:
                    blob = fh.read()
            except OSError:
                continue
            self.cache.activate_json(kind, path, sha256_bytes(blob))
            if kind == "geometry":
                self._note_geometry()
        self.staged_files = {}
        if self.cache.read_geometry():
            self.recompute_fingerprint()
        self.attach(agent, env)

    # ---------------------------------------------------------------- play
    def _load_open_start(self):
        path = open_start_path(self.runs)
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        if isinstance(data, dict) and data.get("game_id") and data.get("accepted"):
            self.game_id = str(data.get("game_id") or "")
            self.start_accepted = True

    def _save_open_start(self):
        path = open_start_path(self.runs)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not self.start_accepted or not self.game_id:
                if os.path.isfile(path):
                    os.remove(path)
                return
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"game_id": self.game_id, "accepted": True, "at": utc_now()}, fh)
            os.replace(tmp, path)
        except OSError:
            pass

    def _clear_open_start(self):
        self.start_accepted = False
        self._save_open_start()

    def _note_start_attempt(self):
        now = time.time()
        self._start_attempts = [t for t in self._start_attempts if now - t < 10.0]
        self._start_attempts.append(now)
        self.start_loop = len(self._start_attempts) >= 4

    def _wait_start_jitter(self, retry_after=0.0):
        delay = float(retry_after or 0.0)
        if delay <= 0:
            delay = 1.0 + (time.time() % 1.7)
        delay = min(30.0, max(0.8, delay))
        self.log.warning("game start is waiting %.1fs before another try", delay)
        sleeper = getattr(self.http, "sleep", None) or time.sleep
        sleeper(delay)

    def _upload_open_game(self):
        """Upload or keep any pending zip for the open start. A stored game clears the server lock."""
        game_id = self.game_id
        if not game_id:
            return False
        row = None
        try:
            row = self.journal.get(self.map_id, game_id)
        except Exception:
            row = None
        if row and row.get("status") != "stored":
            try:
                self._upload_game(self.map_id, game_id)
            except Exception as exc:
                self.log.warning("could not upload the open game %s (%s)", game_id, exc)
        try:
            row = self.journal.get(self.map_id, game_id)
        except Exception:
            row = None
        if row and row.get("status") == "stored":
            state = str(row.get("review_state") or "")
            if state not in ("accepted", "rejected"):
                self._settle_review(self.env, self.map_id, game_id)
                try:
                    row = self.journal.get(self.map_id, game_id)
                except Exception:
                    row = None
                state = str((row or {}).get("review_state") or "")
            if state in ("accepted", "rejected"):
                self._clear_open_start()
                self.game_id = ""
                return True
            return False
        return False

    def _reconnect_to_clear_start(self):
        """An unfinished start is cleared when this trainer disconnects or connects again."""
        if self.session_id and self.connected:
            try:
                self.http.call("POST", API + "/trainers/disconnect", body={
                    "device_id": self.identity["device_id"],
                    "session_id": self.session_id,
                    "requested_at": utc_now(),
                }, timeout=5.0)
            except ApiError:
                pass
        self.connected = False
        self.session_id = ""
        self.http.session_id = ""
        self.connection = "stale_session"
        self._clear_open_start()
        self.game_id = ""
        try:
            with self._net:
                self._ensure_session_locked()
        except Exception as exc:
            self.log.warning("reconnect after an open start failed (%s)", exc)

    def begin_game(self, env, agent):
        self.env = env
        try:
            self.full_sync()
        except Exception as exc:
            self.log.warning("sync before the game failed (%s)", exc)
        self.promote_pending(agent, env)
        if self.paused or self.killed:
            return False
        if not self.ready_for_game():
            return False
        if self.start_accepted and self.game_id and not self.in_game:
            if not self._upload_open_game():
                self.log.warning("a game start is still open (%s). Reconnecting so the server can clear it.", self.game_id)
                self._reconnect_to_clear_start()
                self.hud["task"] = "waiting to start"
                self.publish_status()
                return False
        self.apply_runtime(env)
        if self._needs_alignment() and not self.slots_are_canonical(env):
            self.ready = False
            self.block_reason = "calibrate this screen against the server map before play"
            return False
        try:
            self.reload_knowledge(getattr(env, "k", None) or getattr(env.model, "k", None))
            if getattr(env, "model", None) is not None:
                env.model.k = env.k if getattr(env, "k", None) is not None else env.model.k
        except Exception as exc:
            self.log.warning("could not reload server knowledge: %s", exc)
        self.game_id = str(uuid.uuid4())
        self.game_started = time.time()
        self.in_game = True
        self.start_accepted = False
        env._highlight = {"runs": self.runs, "game_id": self.game_id}
        env._highlight_taken = False
        self.frozen = {
            "model_id": str((self.active or {}).get("model_id") or ""),
            "model_sha256": str((self.active or {}).get("sha256") or self.cache.model_sha()),
            "version": (self.active or {}).get("version"),
            "map_revision": int(self.revision),
            "sweep_revision": int(self.sweep_revision or 0),
            "alignment_verified": self.alignment_status == "verified",
            "fingerprint": self.fingerprint,
            "hero": self.hero,
            "mode": self.mode,
            "map_id": self.map_id,
            "obs_dim": int((self.profile or {}).get("obs_dim") or 0),
            "obs_schema": str((self.profile or {}).get("obs_schema") or ""),
        }
        try:
            self.knowledge_before = snapshot_knowledge(env.model.k)
        except Exception:
            self.knowledge_before = {}
        self.recorder = GameRecorder(_local_field(self.cfg, self.cache.read_geometry(), self.align_M))
        trace.set_sink(self.recorder.on_trace)
        trace.note("hero_reset", hero=self.hero, as_tower=True, phase="game_start")
        self.hud["task"] = "in game"
        started = {
            "game_id": self.game_id,
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "map_id": self.map_id,
            "map_revision": self.frozen["map_revision"],
            "sweep_revision": self.frozen.get("sweep_revision"),
            "alignment_verified": self.frozen.get("alignment_verified"),
            "mode": self.mode,
            "hero": self.hero,
            "fingerprint": self.fingerprint,
            "model_id": self.frozen["model_id"],
            "started_at": utc_now(),
            "exploration": self.explore_percent,
        }
        if self.connected and self.session_id and self.connection == "connected" and not self.http.auth_blocked:
            self._note_start_attempt()
            try:
                self.http.call("POST", API + "/games/start", body=started)
                self.start_accepted = True
                self.start_loop = False
                self._save_open_start()
            except ApiError as exc:
                detail = public_error(exc.body, self.identity.get("trainer_token") or "")
                if self._closed:
                    pass
                elif exc.status == 409:
                    self.log.warning("game start was refused (%s %s). The open game must be uploaded or the trainer must reconnect.",
                                     exc.status, detail)
                    self.in_game = False
                    self.start_accepted = False
                    self.game_id = ""
                    self._reconnect_to_clear_start()
                    self.block_reason = detail or "Finish or upload the current game before starting another"
                    self.hud["task"] = "waiting to start"
                    self.publish_status()
                    return False
                elif exc.status == 429:
                    self.log.warning("game start was rate limited (%s %s). Waiting before another start.", exc.status, detail)
                    self._wait_start_jitter(exc.retry_after)
                    self.in_game = False
                    self.game_id = ""
                    self.hud["task"] = "waiting to start"
                    self.publish_status()
                    return False
                # A missing live start is allowed. The upload still uses the same game id.
                self.log.warning("game start was not acknowledged (%s %s). The game will still upload.", exc.status, detail)
                if exc.status == 401:
                    self.connected = False
                    self.session_id = ""
                    self.connection = "stale_session"
                    self.last_error = ("HTTP 401 %s" % detail).strip()
                elif exc.status == 403:
                    self.connected = False
                    self.http.auth_blocked = False
                    self.session_id = ""
                    self.connection = "pending_approval"
                    self.block_reason = detail or "waiting for the host to approve this trainer"
                    self._schedule_enroll()
        self.publish_status()
        try:
            from btd6ai import troubleshoot
            troubleshoot.collect(self.runs, env=env, session=self, extra={"game_started": True})
        except Exception:
            pass
        return True

    def note_step(self, env, obs, mask, action, reason, info):
        if self.recorder is None:
            return
        self.recorder.note_step(env, obs, mask, action, reason, info)
        self.hud["round"] = int(getattr(env, "rounds_done", 0) or 0)
        self.hud["lives"] = int(getattr(env, "lives", 0) or 0)
        self.hud["money"] = int(getattr(env, "money", 0) or 0)

    def finish(self, env, agent, outcome, result=None):
        """Seal rewards, write the zip, and upload. Outcome is never rewritten into a defeat."""
        trace.set_sink(None)
        self.in_game = False
        if outcome not in ("victory", "defeat", "abort", "crash", "tracking_loss", "timeout"):
            outcome = "abort"
        arrays = episode_arrays(agent)
        recorder = self.recorder or GameRecorder()
        tower_rows = []
        if getattr(env, "model", None) is not None:
            recovery = getattr(env, "pop_recovery", None) or {}
            for tw in env.model.towers:
                fact = env.model.tower_facts(tw, getattr(env, "rounds_done", env.model.round_now))
                targeting = ""
                try:
                    targeting = env.model.target_name(tw)
                except Exception:
                    targeting = ""
                seen = getattr(tw, "target_mismatch", None)
                if isinstance(seen, dict) and seen.get("seen"):
                    targeting = str(seen.get("seen"))
                step = recovery.get(int(tw.slot), "read" if fact["pops_known"] else "unknown")
                row = {
                    "at": utc_now(), "tower": fact["tower"], "slot": fact["slot"],
                    "pops": fact["pops"], "pops_known": bool(fact["pops_known"]),
                    "state": "read" if fact["pops_known"] else "unknown",
                    "counter_kind": fact["counter_kind"],
                    "placed_round": fact["placed_round"], "observed_round": fact["observed_round"],
                    "rounds_owned": fact["rounds_owned"], "tiers": fact["tiers"],
                    "read_age": fact["read_age"], "targeting": targeting,
                    "pop_ok": bool(fact["pops_known"] or fact["counter_kind"] == "none"),
                    "pop_recovery": step}
                recorder.pops.append(row)
                tower_rows.append(row)
        # An abort before any tower is placed is not a new finished game for the troubleshooting tab.
        keep_previous = (not tower_rows) and outcome not in ("victory", "defeat")
        if not keep_previous:
            self.last_game_towers = tower_rows
            self.pops_uploaded = len(tower_rows)
            try:
                env.last_game_towers = tower_rows
            except Exception:
                pass
        try:
            after = snapshot_knowledge(env.model.k)
        except Exception:
            after = {}
        from btd6ai.buildmodel import PRICE_KEYS
        delta = knowledge_delta(self.knowledge_before, after, PRICE_KEYS)
        if not delta.get("keys"):
            delta = {}
        ledger = getattr(env, "ledger", None)
        rewards = {
            "steps": recorder.rewards,
            "final": ledger.as_dict() if ledger is not None else {},
            "adjustments_finalized": True,
            "defeat_penalty_applied": outcome == "defeat",
            "scoring_unchanged": True,
        }
        partial = outcome not in ("victory", "defeat") or bool(arrays.get("partial"))
        meta = {
            "schema": "btd6ai.gamezip.v1",
            "game_id": self.game_id or str(uuid.uuid4()),
            "trainer_id": self.trainer_id,
            "device_id": self.identity["device_id"],
            "display_name": self.identity["display_name"],
            "map_id": self.frozen.get("map_id") or self.map_id,
            "map_revision": self.frozen.get("map_revision", self.revision),
            "sweep_revision": self.frozen.get("sweep_revision"),
            "alignment_verified": bool(self.frozen.get("alignment_verified")),
            "fingerprint": self.frozen.get("fingerprint") or self.fingerprint,
            "mode": self.frozen.get("mode") or self.mode,
            "hero": self.frozen.get("hero") or self.hero,
            "model_id": self.frozen.get("model_id") or "",
            "model_sha256": self.frozen.get("model_sha256") or "",
            "started_at": utc_now() if not self.game_started else datetime.fromtimestamp(self.game_started, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ended_at": utc_now(),
            "exploration": self.explore_percent,
            "exploration_changes": recorder.exploration_changes,
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "monkey_knowledge": False,
        }
        hud_round = getattr(env, "end_hud_round", None)
        if hud_round is None and not getattr(env, "hud_round_failed", False):
            hud_round = getattr(env, "hud_round", None)
        if getattr(env, "hud_round_failed", False):
            hud_round = None
        result_body = {
            "outcome": outcome,
            "last_round": int(getattr(env, "rounds_done", 0) or 0),
            "rounds_done": int(getattr(env, "rounds_done", 0) or 0),
            "hud_round": None if hud_round is None else int(hud_round),
            "partial": partial,
            "technical_failure": outcome in ("abort", "crash", "tracking_loss", "timeout"),
            "summary": result or {},
        }
        diagnostics = recorder.diagnostics(outcome)
        game = getattr(env, "game", None)
        diagnostics["opening_cash"] = getattr(env, "opening_cash", None)
        diagnostics["money_ocr"] = str(getattr(game, "money_ocr", None) or getattr(env, "money_ocr", None) or "ok")
        diagnostics["cash_unreadable"] = bool(getattr(game, "cash_unreadable", False) or getattr(env, "cash_unreadable", False))
        diagnostics["cash_recovery_failed"] = bool(
            getattr(game, "cash_recovery_failed", False) or getattr(env, "cash_recovery_failed", False))
        diagnostics["cash_crop_adjusted"] = bool(
            getattr(game, "cash_crop_adjusted", False) or getattr(env, "cash_crop_adjusted", False))
        expected = sum(1 for row in tower_rows if row.get("counter_kind") != "none")
        read_n = sum(1 for row in tower_rows if row.get("pops") is not None)
        unknown_n = sum(1 for row in tower_rows if row.get("counter_kind") != "none" and row.get("pops") is None)
        diagnostics["placed_towers"] = len(tower_rows)
        diagnostics["pops_expected"] = int(expected or 0)
        diagnostics["pops_read"] = int(read_n or 0)
        diagnostics["pops_unknown"] = int(unknown_n or 0)
        diagnostics["pops_recovery_used"] = bool(getattr(env, "pops_recovery_used", False))
        diagnostics["hud_round"] = result_body["hud_round"]
        diagnostics["hud_round_failed"] = bool(getattr(env, "hud_round_failed", False))
        if diagnostics["hud_round_failed"]:
            diagnostics.setdefault("flags", []).append("hud_round_read_failed")
        highlight = None
        if outcome in ("victory", "defeat"):
            try:
                from btd6ai.dist.highlight import load_highlight
                highlight = load_highlight(self.runs, meta["game_id"])
            except Exception as exc:
                self.log.warning("highlight photo could not be read (%s); uploading without it", exc)
                highlight = None
        try:
            blob, manifest = build_zip(
                meta, recorder.actions, {"events": recorder.towers}, recorder.pops, rewards,
                delta, result_body, diagnostics, arrays, highlight=highlight)
            dest = os.path.join(cache_dir(self.runs, meta["map_id"], "games"), meta["game_id"] + ".zip")
            write_zip(dest, blob)
        except DiskGuard as exc:
            self.last_error = "disk full; the game is kept in memory and was not deleted: %s" % exc
            self.log.error(self.last_error)
            self.publish_status()
            return None
        digest = sha256_bytes(blob)
        row = {
            "game_id": meta["game_id"],
            "map_id": meta["map_id"],
            "sha256": digest,
            "fingerprint": meta.get("fingerprint") or "",
            "model_id": meta.get("model_id") or "",
            "path": dest,
            "bytes": len(blob),
            "status": "pending",
            "review_state": "",
            "created_at": utc_now(),
            "attempts": 0,
        }
        try:
            self.journal.upsert(row)
        except DiskGuard:
            self.log.error("could not update the upload journal; the zip at %s is kept", dest)
        self._upload_game(meta["map_id"], meta["game_id"])
        self._settle_review(env, meta["map_id"], meta["game_id"])
        self._note_archive(outcome, partial)
        env._highlight = None
        stored = False
        review = ""
        try:
            row = self.journal.get(meta["map_id"], meta["game_id"])
            stored = bool(row and row.get("status") == "stored")
            review = str((row or {}).get("review_state") or "")
        except Exception:
            stored = False
        if (stored and review in ("accepted", "rejected")) or not self.start_accepted:
            self._clear_open_start()
            self.game_id = ""
        self.recorder = None
        self.hud["task"] = "between games"
        self.publish_status()
        try:
            from btd6ai import troubleshoot
            extra = {"game_finished": True}
            if keep_previous:
                extra = {"kept_previous_game": True}
            troubleshoot.collect(self.runs, env=env, session=self, extra=extra)
        except Exception:
            pass
        return digest

    def _note_archive(self, outcome, partial):
        """A stored packet is not the same thing as a game the server trained on."""
        review = self.review if isinstance(self.review, dict) else {}
        state = str(review.get("review_state") or "")
        training = str(review.get("training") or "")
        reason = public_error({"reason": review.get("reason")} if review.get("reason") else {},
                              self.identity.get("trainer_token") or "")
        if outcome not in ("victory", "defeat") or partial or training in ("not_promised", "archived", "held"):
            text = "Archived without training (%s" % outcome
            if state or training:
                text += ", %s" % " / ".join(part for part in (state, training) if part)
            text += "). A stored packet is not a trained game. The model stays frozen until the next game."
            if reason:
                text += " " + reason
            self.archive_note = text
        elif training:
            self.archive_note = "Server training status: %s." % training
        else:
            self.archive_note = ""

    def _defer_upload(self, row, reason):
        """Keep the zip pending. A 2xx without a matching receipt is not delivery."""
        attempts = int(row.get("attempts") or 1)
        delay = min(30.0, 0.5 * (2 ** max(0, attempts - 1)))
        row["status"] = "pending"
        row["last_error"] = reason
        row["next_try"] = time.time() + delay
        try:
            self.journal.upsert(row)
        except DiskGuard:
            pass
        self.log.warning("upload of %s not confirmed (%s). The zip is kept.", row.get("game_id"), reason)

    def _remember_receipt(self, row, reply, blob):
        review = str((reply or {}).get("review_state") or "")
        row["status"] = "stored"
        row["review_state"] = review
        row["training"] = str((reply or {}).get("training") or "")
        row["duplicate"] = bool((reply or {}).get("duplicate"))
        row["last_error"] = ""
        if isinstance(reply, dict) and reply.get("review_towers") is not None:
            row["review_towers"] = reply.get("review_towers")
        if isinstance(reply, dict) and reply.get("additional_review_remaining") is not None:
            row["additional_review_remaining"] = reply.get("additional_review_remaining")
        self.review = reply if isinstance(reply, dict) else {}
        if str(row.get("game_id") or "") and str(row.get("game_id") or "") == str(self.game_id or ""):
            self._clear_open_start()
        if review in ("held", "rejected"):
            held = os.path.join(cache_dir(self.runs, row.get("map_id") or self.map_id, "held"), row["game_id"] + ".zip")
            try:
                write_zip(held, blob)
            except DiskGuard:
                pass
            self.log.info("Server %s game %s. The zip stays available for review and is not used for training.", review, row["game_id"])
        try:
            self.journal.upsert(row)
        except DiskGuard:
            self.log.error("receipt could not be journaled; the zip is kept and will be offered again")
        try:
            from btd6ai.dist.highlight import drop_highlight
            drop_highlight(self.runs, row.get("game_id") or "")
        except Exception:
            pass

    def _reconcile_upload(self, row, game_id, digest, map_id, blob):
        """A lost receipt can be closed from the status route without posting the zip again."""
        try:
            _status, reply, _hdr = self.http.call("GET", API + "/games/" + game_id + "/status")
        except ApiError as exc:
            if exc.status == 404:
                return False
            return False
        if not isinstance(reply, dict):
            return False
        server_sha = str(reply.get("sha256") or "")
        if server_sha and server_sha.lower() != str(digest).lower():
            row["status"] = "conflict"
            row["last_error"] = "server has different bytes for this game id"
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            return True
        if receipt_matches(reply, game_id, digest, map_id):
            self._remember_receipt(row, reply, blob)
            return True
        return False

    def _upload_game(self, map_id, game_id, forced=False):
        row = self.journal.get(map_id, game_id)
        if row is None or not row.get("path"):
            return None
        if row.get("status") == "stored" and not forced:
            return row
        if row.get("status") in ("conflict", "invalid"):
            return row
        nxt = row.get("next_try")
        if nxt and float(nxt) > time.time() and not forced:
            return None
        try:
            with open(row["path"], "rb") as fh:
                blob = fh.read()
        except OSError as exc:
            self.log.warning("upload skipped, file missing: %s", exc)
            return None
        if len(blob) > MAX_UPLOAD_BYTES:
            row["status"] = "invalid"
            row["last_error"] = "zip exceeds 32 MiB; it was kept locally and not sent"
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            self.log.error(row["last_error"])
            return None
        digest = sha256_bytes(blob)
        archived = _archived_identity(blob)
        # The journal row keeps the map and game id it was created with.
        # The headers follow the zip, so a later map switch cannot relabel the packet.
        send_map = archived.get("map_id") or str(row.get("map_id") or map_id)
        send_game = archived.get("game_id") or str(row.get("game_id") or game_id)
        send_fp = archived.get("fingerprint") or str(row.get("fingerprint") or "")
        send_model = archived.get("model_id") or str(row.get("model_id") or "")
        if self._reconcile_upload(row, send_game, digest, send_map, blob):
            return row
        headers = {
            "Content-Type": "application/zip",
            "X-Game-Id": send_game,
            "X-Map-Id": send_map,
            "X-Sha256": digest,
            "X-Content-SHA256": digest,
        }
        if send_fp:
            headers["X-Fingerprint"] = send_fp
        if send_model:
            headers["X-Model-Id"] = send_model
        row["attempts"] = int(row.get("attempts") or 0) + 1
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/games/upload", raw=blob, headers=headers, timeout=120.0)
        except ApiError as exc:
            row["last_error"] = "HTTP %s" % exc.status
            if exc.status == 409:
                row["status"] = "conflict"
            elif exc.status in (400, 422):
                row["status"] = "invalid"
            else:
                self._defer_upload(row, "HTTP %s" % exc.status)
                return None
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            self.log.warning("upload of %s not confirmed (%s). The zip is kept.", send_game, exc.status)
            return None
        except DiskGuard:
            return None
        if not receipt_matches(reply, send_game, digest, send_map):
            self._defer_upload(row, "receipt did not match this game")
            return None
        self._remember_receipt(row, reply, blob)
        return reply

    def _review_state_of(self, row=None, reply=None):
        if isinstance(reply, dict) and reply.get("review_state"):
            return str(reply.get("review_state") or "")
        if isinstance(row, dict):
            return str(row.get("review_state") or "")
        review = self.review if isinstance(self.review, dict) else {}
        return str(review.get("review_state") or "")

    def _unsettled_review(self):
        """A stored game still waiting on additional review or an operator hold."""
        try:
            journals = self._journals()
        except Exception:
            journals = [(self.map_id, self.journal)]
        for _name, journal in journals:
            for row in journal.rows:
                if row.get("status") != "stored":
                    continue
                state = str(row.get("review_state") or "")
                if state in ("additional_review", "held", "review", "pending"):
                    return row
        return None

    def _review_wait(self, seconds):
        delay = float(seconds)
        sleeper = getattr(self.http, "sleep", None) or time.sleep
        end = time.time() + delay
        while time.time() < end:
            if self.stop.is_set() or self._closed:
                return False
            try:
                self.pump(self.env, None)
            except Exception:
                pass
            left = end - time.time()
            if left <= 0:
                break
            sleeper(min(0.2, left))
        return not self.stop.is_set()

    def _poll_game_status(self, game_id):
        try:
            _status, reply, _hdr = self.http.call("GET", API + "/games/" + game_id + "/status")
        except ApiError as exc:
            if exc.status in (429,) or exc.status >= 500 or exc.status == 0:
                wait = exc.retry_after if exc.status == 429 and exc.retry_after else 2.0
                self._review_wait(min(30.0, max(1.0, wait)))
            return None
        return reply if isinstance(reply, dict) else None

    def _reread_listed_towers(self, env, towers):
        reader = getattr(env, "reread_review_towers", None) if env is not None else None
        if reader is not None:
            try:
                got = reader(towers)
                if isinstance(got, list) and got:
                    return got
            except Exception as exc:
                self.log.warning("additional review reread failed (%s)", exc)
        out = []
        for item in towers or []:
            if not isinstance(item, dict):
                continue
            try:
                slot = int(item.get("slot"))
            except (TypeError, ValueError):
                continue
            out.append({
                "name": str(item.get("name") or ""),
                "slot": slot,
                "pops": None,
                "pops_known": False,
            })
        return out

    def _post_reread(self, game_id, towers):
        body = {"towers": towers}
        try:
            _status, reply, _hdr = self.http.call(
                "POST", API + "/games/" + game_id + "/reread", body=body, timeout=60.0)
        except ApiError as exc:
            if exc.status == 409:
                return self._poll_game_status(game_id)
            if exc.status in (429,) or exc.status >= 500 or exc.status == 0:
                wait = exc.retry_after if exc.status == 429 and exc.retry_after else 2.0
                self._review_wait(min(30.0, max(1.0, wait)))
                return self._poll_game_status(game_id)
            self.log.warning("reread of %s failed (%s)", game_id, exc.status)
            return None
        return reply if isinstance(reply, dict) else None

    def _settle_review(self, env, map_id, game_id):
        """Do not start the next game until the receipt is accepted or rejected."""
        fast = bool((self.cfg.get("distributed") or {}).get("fast_retry"))
        reread_posted = False
        while not self.stop.is_set() and not self._closed:
            row = None
            try:
                row = self.journal.get(map_id, game_id)
            except Exception:
                row = None
            if row is None:
                return
            if row.get("status") in ("conflict", "invalid"):
                return
            if row.get("status") != "stored":
                self._upload_game(map_id, game_id, forced=True)
                if not self._review_wait(0.2 if fast else 1.0):
                    return
                continue
            state = self._review_state_of(row)
            if state in ("", "pending"):
                reply = self._poll_game_status(game_id)
                if isinstance(reply, dict) and reply.get("stored") is True:
                    try:
                        with open(row["path"], "rb") as fh:
                            blob = fh.read()
                    except OSError:
                        blob = b""
                    self._remember_receipt(row, reply, blob)
                    continue
                if not self._review_wait(0.2 if fast else (1.0 + (time.time() % 0.4))):
                    return
                continue
            if state == "accepted":
                self.hud["task"] = "between games"
                self.publish_status()
                return
            if state == "rejected":
                row["status"] = "stored"
                row["review_state"] = "rejected"
                try:
                    self.journal.upsert(row)
                except DiskGuard:
                    pass
                held = os.path.join(cache_dir(self.runs, map_id, "held"), game_id + ".zip")
                if row.get("path") and os.path.isfile(row["path"]) and not os.path.isfile(held):
                    try:
                        with open(row["path"], "rb") as fh:
                            write_zip(held, fh.read())
                    except (OSError, DiskGuard):
                        pass
                self.log.info("Server rejected game %s. It will not train. The next game starts after this one is left behind.", game_id)
                self.hud["task"] = "between games"
                self.publish_status()
                return
            if state == "additional_review":
                self.hud["task"] = "rereading towers for additional review"
                self.publish_status()
                if reread_posted:
                    reply = self._poll_game_status(game_id)
                    if isinstance(reply, dict):
                        row["review_state"] = str(reply.get("review_state") or row.get("review_state") or "")
                        self.review = reply
                        try:
                            self.journal.upsert(row)
                        except DiskGuard:
                            pass
                    if not self._review_wait(0.2 if fast else 1.0):
                        return
                    continue
                towers = row.get("review_towers") or (self.review or {}).get("review_towers") or []
                readings = self._reread_listed_towers(env, towers)
                reply = self._post_reread(game_id, readings)
                reread_posted = True
                if isinstance(reply, dict):
                    try:
                        with open(row["path"], "rb") as fh:
                            blob = fh.read()
                    except OSError:
                        blob = b""
                    if reply.get("stored") is True:
                        self._remember_receipt(row, reply, blob)
                    else:
                        row["review_state"] = str(reply.get("review_state") or row.get("review_state") or "")
                        self.review = reply
                        try:
                            self.journal.upsert(row)
                        except DiskGuard:
                            pass
                continue
            # held, or any other wait: poll until an operator or the server moves it.
            self.hud["task"] = "waiting for the server to finish reviewing this game"
            self.publish_status()
            reply = self._poll_game_status(game_id)
            if isinstance(reply, dict):
                row["review_state"] = str(reply.get("review_state") or row.get("review_state") or "")
                if reply.get("review_towers") is not None:
                    row["review_towers"] = reply.get("review_towers")
                self.review = reply
                try:
                    self.journal.upsert(row)
                except DiskGuard:
                    pass
            if not self._review_wait(0.2 if fast else (1.0 + (time.time() % 0.4))):
                return

    def _settle_open_reviews(self, env=None):
        row = self._unsettled_review()
        if not row:
            return
        self._settle_review(env if env is not None else self.env, row.get("map_id") or self.map_id, row.get("game_id") or "")

    # ---------------------------------------------------------------- controls
    def pump(self, env=None, agent=None):
        """Acknowledge queued server commands immediately, including during a placement."""
        if self._closed:
            return
        self._drain_inbox(env, agent)
        with self._lock:
            queued = list(self._ws_queue)
            self._ws_queue.clear()
        for cmd in queued:
            self.handle_command(cmd, env, agent, source="remote")
        self._apply_exploration(agent)
        self.enforce_hold(env)

    def poll(self, env, agent):
        self.env = env
        self.pump(env, agent)
        now = time.time()
        if now - float(getattr(self, "_trouble_at", 0.0) or 0.0) >= 0.4:
            self._trouble_at = now
            try:
                from btd6ai import troubleshoot
                troubleshoot.collect(self.runs, env=self.env, session=self)
            except Exception:
                pass
        self._live_alignment(env)
        self.enforce_hold(env)
        if self.sync_requested and not self.in_game:
            self._consume_sync()
        if not self.in_game:
            self._settle_open_reviews(env)
            self._retry_sweep_submit()
            self._retry_calibration_submit()
            if (self.calibration_job or {}).get("id"):
                self._poll_calibration_status()
            if self._needs_alignment() and self.alignment_status != "verified" and env is not None:
                now = time.monotonic()
                if now >= getattr(self, "_next_align", 0.0):
                    self._next_align = now + 2.0
                    self.verify_alignment(env)
                    self.apply_runtime(env)
        self.publish_status()

    def _explore_path(self):
        return os.path.join(self.runs, "_distributed", "explore.json")

    def _load_explore(self):
        try:
            with open(self._explore_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            percent = float((data or {}).get("percent"))
        except (OSError, TypeError, ValueError):
            return None
        if percent < 0 or percent > 100:
            return None
        return percent

    def _save_explore(self, percent):
        path = self._explore_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"percent": float(percent)}, fh)
            os.replace(tmp, path)
        except OSError:
            pass

    def _apply_exploration(self, agent):
        if self._explore_pending is None:
            return
        percent = float(self._explore_pending)
        self.explore_percent = percent
        self._save_explore(percent)
        if agent is None:
            return
        self._explore_pending = None
        agent.explore_override = percent / 100.0
        index = len(self.recorder.actions) if self.recorder is not None else 0
        if self.recorder is not None:
            self.recorder.note_exploration(percent, index)
        self.log.info("Exploration is now %.1f%% (from the next decision)", percent)

    def automation_held(self):
        return bool(self.paused or self.killed)

    def enforce_hold(self, env=None):
        from btd6ai import failsafe, livefeed
        held = self.automation_held()
        try:
            failsafe.get().hold_automation = held
        except Exception:
            pass
        if not held:
            return
        path = livefeed.pause_path(self.runs)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.isfile(path):
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("killed" if self.killed else "paused")
            except OSError:
                pass
        if env is not None and self.killed:
            release_inputs(env)

    def _live_alignment(self, env):
        if env is None or getattr(env, "game", None) is None or self.killed:
            return
        problems = self.alignment_problems()
        if problems and not self.paused:
            self.paused = True
            self._pause_from_alignment = True
            self.hud["task"] = "paused: " + ",".join(problems)
            release_inputs(env)
            self.log.info("Input suspended (%s). Automation resumes when the check passes again.", ", ".join(problems))
        elif (not problems and self.paused and getattr(self, "_pause_from_alignment", False)
              and not self.killed):
            self.paused = False
            self._pause_from_alignment = False
            self._clear_pause_file()
            self.hud["task"] = "in game" if self.in_game else "ready"
            self.log.info("BTD6 is back in front and the screen checks passed. Automation resumed.")

    def alignment_problems(self):
        from btd6ai import winutil
        expected = self.cfg.get("screen") or {}
        expected_screen = (int(expected.get("w") or 0), int(expected.get("h") or 0))
        actual = _measured_screen()
        if actual == (0, 0):
            actual = None
            expected_screen = None
        focused = None
        if getattr(self, "_check_focus", True):
            try:
                focused = winutil.foreground_state()
            except Exception:
                focused = None
        if getattr(self.args, "sim", False):
            focused = None
        return alignment_problems(expected_screen, actual, self.cfg.get("dpi"), _measured_dpi(), focused)

    def take_skip(self):
        armed = self.skip_armed
        self.skip_armed = False
        return armed

    def _queue_command(self, cmd):
        cmd = normalize_command(cmd)
        if not cmd:
            return
        cid = str(cmd.get("id") or "")
        if cid and cid in self._seen:
            return
        with self._lock:
            if cid and any(str(item.get("id") or "") == cid for item in self._ws_queue):
                return
            self._ws_queue.append(cmd)

    def handle_command(self, cmd, env=None, agent=None, source="remote"):
        cmd = normalize_command(cmd)
        if not isinstance(cmd, dict):
            return {"result": "rejected", "reason": "empty command"}
        action = str(cmd.get("action") or cmd.get("op") or "")
        cid = str(cmd.get("id") or "")
        now = datetime.now(timezone.utc)
        if cid and cid in self._seen:
            # One acknowledgement per action id, including when the socket and the heartbeat both deliver it.
            return {"id": cid, "action": action, "result": "rejected", "reason": "duplicate"}
        if command_expired(cmd, now):
            if cid:
                self._seen.add(cid)
            return self._finish_ack(cmd, "timed_out", "expired")
        target = str(cmd.get("device_id") or "")
        if target and target != self.identity["device_id"]:
            return self._finish_ack(cmd, "rejected", "different trainer")
        if action not in ACTIONS:
            if cid:
                self._seen.add(cid)
            return self._finish_ack(cmd, "rejected", "unknown action")
        if cid:
            self._seen.add(cid)
        if source == "remote" and not self.connected and action != "stop":
            # Stop can still be pressed on this PC. A remote command only arrives when we are connected,
            # except a command that was queued and we then lost the link: still apply ones already in hand.
            pass
        if action == "stop":
            self.paused = True
            self._pause_from_alignment = False
            self.skip_armed = False
            if env is not None:
                release_inputs(env)
            self.hud["task"] = "paused"
            self.enforce_hold(env)
            return self._finish_ack(cmd, "applied", "paused")
        if action == "resume":
            if self.killed:
                return self._finish_ack(cmd, "rejected", "kill latch is set; clear_kill first")
            problems = self.alignment_problems() if env is not None and getattr(env, "game", None) is not None else []
            if problems:
                return self._finish_ack(cmd, "rejected", "not resuming: " + ", ".join(problems))
            self.paused = False
            self._pause_from_alignment = False
            self._clear_pause_file()
            self.hud["task"] = "in game" if self.in_game else "ready"
            self.enforce_hold(env)
            return self._finish_ack(cmd, "applied", "resumed")
        if action == "skip_round":
            if self._calibration_active or str((self.calibration_job or {}).get("status") or "") in ("scanning", "submitting"):
                return self._finish_ack(cmd, "rejected", "no action taken: calibration is in progress")
            if self.killed or self.paused:
                return self._finish_ack(cmd, "rejected", "no action taken: automation is held")
            if env is None or not round_is_idle(env):
                return self._finish_ack(cmd, "rejected", "no action taken: wave active or state uncertain")
            if env is not None:
                release_inputs(env)
            self.skip_armed = True
            return self._finish_ack(cmd, "applied", "start round once")
        if action == "kill":
            write_latch(self.runs, source)
            self.killed = True
            self.paused = True
            self.skip_armed = False
            if env is not None:
                release_inputs(env)
            self.hud["task"] = "killed"
            self.enforce_hold(env)
            self.log.info("Kill switch latched. The game is left as it is. clear_kill or a local clear can release it.")
            return self._finish_ack(cmd, "applied", "latched")
        if action == "clear_kill":
            # Pause is durable before the latch file goes away. Resume is a separate command.
            self.paused = True
            self.skip_armed = False
            if env is not None:
                release_inputs(env)
            self.enforce_hold(env)
            clear_latch(self.runs)
            self.killed = False
            self.hud["task"] = "kill cleared"
            self.enforce_hold(env)
            self.log.info("Kill latch cleared. Automation stays paused until Resume.")
            return self._finish_ack(cmd, "applied", "latch cleared; still paused")
        if action == "screenshot":
            return self._handle_screenshot(cmd, env)
        if action == "sync":
            if self.in_game:
                self.sync_requested = True
                return self._finish_ack(cmd, "applied", "staged until the next game")
            # Ack on this session before any reconnect. A new session expires commands that were not acked.
            acked = self._finish_ack(cmd, "applied", "sync started")
            self.sync_requested = True
            self._consume_sync()
            return acked
        if action == "exploration":
            percent, reason = validate_exploration(cmd.get("params") or {})
            if percent is None:
                return self._finish_ack(cmd, "rejected", reason)
            self._explore_pending = percent
            self.explore_percent = float(percent)
            self._save_explore(percent)
            return self._finish_ack(cmd, "applied", "exploration %.1f%% at the next decision" % percent)
        return self._finish_ack(cmd, "rejected", "not handled")

    def _handle_screenshot(self, cmd, env=None):
        """Capture the current screen and upload it. Play continues either way."""
        self._finish_ack(cmd, "received", "capturing")
        try:
            blob, ctype = self._capture_screenshot(env)
        except Exception as exc:
            return self._finish_ack(cmd, "failed", "capture failed: %s" % type(exc).__name__)
        if not blob:
            return self._finish_ack(cmd, "failed", "capture failed")
        headers = {
            "Content-Type": ctype,
            "X-Command-ID": str(cmd.get("id") or ""),
        }
        try:
            self.http.call("POST", API + "/trainers/screenshot", raw=blob, headers=headers, timeout=30.0)
        except ApiError as exc:
            return self._finish_ack(cmd, "failed", "upload failed: HTTP %s" % exc.status)
        except Exception as exc:
            return self._finish_ack(cmd, "failed", "upload failed: %s" % type(exc).__name__)
        return self._finish_ack(cmd, "applied", "screenshot uploaded")

    def _capture_screenshot(self, env=None):
        import cv2
        frame = None
        game = getattr(env, "game", None) if env is not None else None
        grab = getattr(game, "frame", None)
        if callable(grab):
            try:
                frame = grab()
            except Exception:
                frame = None
        if frame is None:
            from btd6ai.game_io import Screen
            screen = Screen()
            try:
                frame = screen.grab()
            finally:
                try:
                    screen.close()
                except Exception:
                    pass
        if frame is None or getattr(frame, "size", 0) == 0:
            raise RuntimeError("no screen")
        h, w = frame.shape[:2]
        if w < 32 or h < 32 or w > 7680 or h > 7680:
            raise RuntimeError("screenshot size")
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        blob = encoded.tobytes()
        if len(blob) > 8 * 1024 * 1024:
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
            blob = encoded.tobytes() if ok else blob
        if len(blob) > 8 * 1024 * 1024:
            raise RuntimeError("screenshot too large")
        return blob, "image/jpeg"

    def _clear_pause_file(self):
        from btd6ai import livefeed
        path = livefeed.pause_path(self.runs)
        try:
            os.remove(path)
        except OSError:
            pass

    def _finish_ack(self, cmd, result, reason):
        row = {
            "id": str(cmd.get("id") or ""),
            "action": str(cmd.get("action") or cmd.get("op") or ""),
            "result": result,
            "reason": reason,
            "at": utc_now(),
        }
        self.commands.append(row)
        self.commands = self.commands[-20:]
        if row["id"] and self.connected:
            body = {
                "device_id": self.identity["device_id"],
                "session_id": self.session_id,
                "action_id": row["id"],
                "result": result,
                "reason": reason,
                "applied_at": row["at"],
            }
            try:
                self.http.call("POST", API + "/commands/" + row["id"] + "/ack", body=body)
            except ApiError:
                pass
        self.publish_status()
        return row

    def _drain_inbox(self, env, agent):
        folder = inbox_dir(self.runs)
        if not os.path.isdir(folder):
            return
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(folder, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    item = json.load(fh)
                os.remove(path)
            except (OSError, ValueError):
                continue
            if not isinstance(item, dict):
                continue
            if item.get("op") == "clear_kill":
                self.handle_command({"action": "clear_kill", "id": item.get("id") or uuid.uuid4().hex}, env, agent, source="local")
                continue
            if item.get("op") == "align":
                self.verify_alignment(env)
                self.apply_runtime(env)
                continue
            if item.get("op") == "sweep_start":
                self.run_assigned_sweep(env)
                continue
            if item.get("op") == "sweep_cancel":
                self.sweep_cancel = True
                self.cancel_assigned_sweep("cancelled by the operator on this PC")
                continue
            if item.get("op") == "calibration_scan":
                if self._calibration_active:
                    continue
                self.run_prepared_calibration(env)
                continue
            if item.get("op") == "calibration_cancel":
                self.calibration_cancel = True
                if not self._calibration_active:
                    self.cancel_calibration("cancelled by the operator on this PC")
                continue
            cmd = item.get("command") if isinstance(item.get("command"), dict) else item
            self.handle_command(cmd, env, agent, source=str(item.get("source") or "local"))

    # ---------------------------------------------------------------- background
    def _start_threads(self):
        if self._threads:
            return
        beat = threading.Thread(target=self._heartbeat_loop, name="btd6-dist-heartbeat", daemon=True)
        live = threading.Thread(target=self._ws_loop, name="btd6-dist-live", daemon=True)
        beat.start()
        live.start()
        self._threads = [beat, live]

    def _note_assignments(self, rows):
        """Remember the server's assignment. Scanning starts only when the operator asks."""
        mine = [row for row in rows or [] if isinstance(row, dict) and row.get("map_id") in (None, "", self.map_id)]
        if not mine:
            if self.sweep_job.get("status") in ("assigned", "scanning"):
                self.sweep_job = {}
            return
        job = dict(mine[0])
        saved = {}
        try:
            from btd6ai.dist.sweep import load_job
            saved = load_job(self.runs)
        except Exception:
            saved = {}
        if saved.get("id") == job.get("id") and saved.get("candidate"):
            job["status"] = saved.get("status") or job.get("status")
            job["candidate"] = saved.get("candidate")
        self.sweep_job = job

    def _finite_rms(self):
        try:
            value = float(self.alignment_rms)
        except (TypeError, ValueError):
            return None
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value

    def _sweep_stop(self):
        job = self.sweep_job or {}
        lost = bool(getattr(self, "_sweep_active", False)) and not job.get("id")
        cancelled = str(job.get("status") or "") in ("cancelled", "failed", "rejected")
        return bool(self.sweep_cancel or self.killed or self.stop.is_set() or self.paused or lost or cancelled)

    def run_assigned_sweep(self, env=None):
        """Claim and scan only while idle. A running game is left alone."""
        from btd6ai.dist import sweep as sweepmod
        if self.in_game:
            self.sweep_job["message"] = "waiting for the current game to end"
            self.publish_status()
            return
        if self.killed or self.paused:
            self.sweep_job["message"] = "the scan waits until this PC is not held"
            return
        job = dict(self.sweep_job or {})
        if not job.get("id") or str(job.get("device_id") or self.identity["device_id"]) != self.identity["device_id"]:
            self.sweep_job["message"] = "no sweep is assigned to this PC"
            return
        if job.get("map_id") not in (None, "", self.map_id):
            self.sweep_job["message"] = "open the assigned map before scanning"
            return
        if not self.connected or not self.session_id:
            self.sweep_job["message"] = "connect before claiming the sweep"
            return
        self.sweep_cancel = False
        self.send_heartbeat()
        try:
            _status, claimed, _hdr = self.http.call("POST", API + "/sweeps/" + str(job["id"]) + "/claim", body={
                "device_id": self.identity["device_id"], "session_id": self.session_id})
        except ApiError as exc:
            self.sweep_job["message"] = "sweep claim was refused (%s)" % exc.status
            self.publish_status()
            return
        if isinstance(claimed, dict):
            job.update(claimed)
        self.sweep_job = job
        self._sweep_active = True
        sweepmod.save_job(self.runs, {"id": job.get("id"), "status": "scanning"})
        try:
            land, water = self._scan_assigned(env)
            from btd6ai.dist.layout import grids_from_hits
            land_grid, water_grid = grids_from_hits(self.cache.read_geometry() or {}, self.align_M, land, water)
            reply = sweepmod.submit_candidate(
                self, job, land_grid, water_grid,
                "trainer probe of the published lattice after image registration")
            self.sweep_job = dict(reply)
            self.sweep_job["message"] = "submitted; waiting for the server review"
        except Exception as exc:
            self.cancel_assigned_sweep(str(exc)[:200] or "sweep failed")
        self._sweep_active = False
        self.publish_status()

    def _scan_assigned(self, env):
        if self.scan_fn is not None:
            return self.scan_fn(self)
        if self.alignment_status != "verified" or self.align_M is None:
            raise RuntimeError("calibrate this screen before scanning")
        self.send_heartbeat()
        game = getattr(env, "game", None) if env is not None else None
        if game is None:
            raise RuntimeError("open the assigned empty map before scanning")
        from btd6ai import campaign as C
        from btd6ai.dist.sweep import probe_lattice
        roster = [n for n in C.roster_for(self.mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
        land_key, water_key = C.scan_probe_keys(roster)
        return probe_lattice(game, self.cache.read_geometry() or {}, self.align_M, land_key, water_key, self._sweep_stop)

    def cancel_assigned_sweep(self, reason):
        job = self.sweep_job or {}
        self.sweep_cancel = True
        if job.get("id") and self.connected and self.session_id and job.get("status") in ("assigned", "scanning", "submitting"):
            try:
                self.http.call("POST", API + "/sweeps/" + str(job["id"]) + "/fail", body={
                    "device_id": self.identity["device_id"],
                    "session_id": self.session_id,
                    "reason": reason if len(reason) >= 2 else "sweep stopped",
                })
            except ApiError:
                pass
        job["status"] = "failed"
        job["message"] = reason
        self.sweep_job = job
        self.publish_status()

    def adopt_published_layout(self, cfg=None):
        """Copy the server's ordered slots into the runtime config. Does not invent positions."""
        from btd6ai.dist.layout import canonical_slots
        cfg = self.cfg if cfg is None else cfg
        slots = canonical_slots(self.cache.read_geometry() or {})
        if not slots:
            return False
        if self.runtime_slots and len(self.runtime_slots) == len(slots):
            cfg["slots"] = [list(point) for point in self.runtime_slots]
        else:
            cfg["slots"] = [list(item["xy"]) for item in slots]
        cfg["slot_kinds"] = [item["kind"] for item in slots]
        cfg["slot_big"] = [bool(item["large"]) for item in slots]
        cfg["slot_room"] = [int(item.get("room") or 0) for item in slots]
        return True

    def layout_mismatch(self, env):
        if env is None or getattr(env, "model", None) is None:
            return False
        if int(getattr(env.model, "n_slots", 0) or 0) != int(self._n_slots() or 0):
            return True
        return int(getattr(env.model, "obs_dim", 0) or 0) != int((self.profile or {}).get("obs_dim") or 0)

    def _restore_calibration_job(self):
        from btd6ai.dist.calibrate import load_job
        if (self.calibration_job or {}).get("id"):
            return
        saved = load_job(self.runs)
        if saved.get("id"):
            self.calibration_job = dict(saved)

    def _note_calibrations(self, rows):
        from btd6ai.dist.calibrate import assignments_from, load_job
        mine = [row for row in assignments_from(rows)
                if str(row.get("device_id") or self.identity["device_id"]) == self.identity["device_id"]]
        saved = {}
        try:
            saved = load_job(self.runs)
        except Exception:
            saved = {}
        current = dict(self.calibration_job or {})
        pending_other = bool(saved.get("payload") and saved.get("id") and current.get("id")
                             and str(saved.get("id")) != str(current.get("id")))
        if pending_other:
            return
        if saved.get("payload") and saved.get("id") and str(saved.get("status") or "") in ("submitting", "submitted"):
            if not mine or str(mine[0].get("id")) != str(saved.get("id")):
                kept = dict(current or saved)
                kept["id"] = saved.get("id")
                kept["payload"] = saved.get("payload")
                kept["status"] = saved.get("status") or kept.get("status")
                self.calibration_job = kept
                return
        if not mine:
            # Disappearance from the active list is not a rejection. Keep submitted and terminal history.
            if str(current.get("status") or "") in ("assigned",) and not self._calibration_active:
                self._poll_calibration_status(force=True)
            return
        job = dict(mine[0])
        if saved.get("id") == job.get("id") and saved.get("payload"):
            job["payload"] = saved.get("payload")
            if str(saved.get("status") or "") in ("submitting", "submitted"):
                job["status"] = saved.get("status")
        if current.get("id") == job.get("id") and str(current.get("status") or "") in (
                "submitted", "published", "rejected", "cancelled", "failed"):
            return
        self.calibration_job = job
        if not self.calibration_phase:
            self.calibration_phase = "Awaiting prepared challenge"

    def _apply_calibration_status(self, status):
        if not isinstance(status, dict) or not status.get("id"):
            return
        current = dict(self.calibration_job or {})
        if current.get("id") and str(current.get("id")) != str(status.get("id")):
            return
        merged = dict(current)
        merged.update(status)
        if current.get("payload"):
            merged["payload"] = current.get("payload")
        state = str(status.get("status") or "")
        reason = str(status.get("decision") or status.get("reason") or status.get("message") or "")
        if reason:
            merged["message"] = reason
        self.calibration_job = merged
        try:
            from btd6ai.dist.calibrate import load_job, save_job
            saved = load_job(self.runs, status.get("id"))
            saved.update({"id": status.get("id"), "status": state or saved.get("status")})
            if merged.get("payload"):
                saved["payload"] = merged.get("payload")
            save_job(self.runs, saved)
        except Exception:
            pass
        if state == "submitted":
            self.calibration_phase = "Awaiting approval"
        elif state == "published":
            self.calibration_phase = "Published"
            if not self.in_game and not self._calibration_active:
                self.sync_requested = True
        elif state == "rejected":
            self.calibration_phase = "Rejected"
        elif state == "cancelled":
            self.calibration_phase = "Cancelled"
            self.calibration_cancel = True
        elif state == "failed":
            self.calibration_phase = "Failed"
            self.calibration_cancel = True
        elif state == "assigned" and not self._calibration_active:
            self.calibration_phase = self.calibration_phase or "Awaiting prepared challenge"
        self.publish_status()

    def _poll_calibration_status(self, force=False):
        from btd6ai.dist import calibrate as cal
        job = self.calibration_job or {}
        job_id = job.get("id")
        if not job_id or not self.connected or not self.session_id:
            return {}
        now = time.monotonic()
        if not force and now < self._calibration_status_at:
            return {}
        self._calibration_status_at = now + cal.STATUS_POLL_S
        status = cal.job_status(self, job_id)
        if status:
            self._apply_calibration_status(status)
        return status

    def _calibration_stop(self):
        job = self.calibration_job or {}
        if self._calibration_active:
            self._poll_calibration_status()
            job = self.calibration_job or {}
        lost = bool(self._calibration_active) and not job.get("id")
        cancelled = str(job.get("status") or "") in ("cancelled", "failed", "rejected")
        uncertain = self._calibration_active and (not self.connected or not self.session_id or self._closed)
        return bool(self.calibration_cancel or self.killed or self.paused or self.stop.is_set()
                    or lost or cancelled or uncertain or self.in_game)

    def _set_calibration_phase(self, phase, detail="", beat=True):
        self.calibration_phase = phase
        self.calibration_detail = str(detail or "")
        if not self.in_game:
            self.hud["task"] = phase
        if detail:
            self.calibration_job["message"] = detail
        self.publish_status()
        if not beat:
            return
        try:
            self.send_heartbeat()
        except Exception:
            pass

    def _calibration_fail_message(self, exc):
        from btd6ai.dist.httpapi import public_error
        if isinstance(exc, ApiError):
            detail = public_error(exc.body, self.identity.get("trainer_token") or "")
            text = ("HTTP %s %s" % (exc.status, detail)).strip()
            return text[:240] or "calibration failed"
        text = str(exc or "calibration failed").strip() or "calibration failed"
        return text[:240]

    def _ensure_assignment_geometry(self, job):
        """Use the assignment map's published geometry. Never register against another map's cache."""
        from btd6ai.dist.layout import field_array, lattice, reference_sha, sweep_revision
        assigned = str(job.get("map_id") or "")
        new_map = job.get("base_fingerprint") in (None, "")
        if new_map:
            return {}
        if assigned and assigned != self.map_id:
            raise RuntimeError("Switch trainer to %s and open challenge" % assigned)
        packet = self.cache.read_geometry() or {}
        want_fp = str(job.get("base_fingerprint") or "")
        want_rev = int(job.get("base_revision") or 0)
        have_fp = str(packet.get("fingerprint") or self.fingerprint or "")
        have_rev = int(sweep_revision(packet) or self.sweep_revision or 0)
        stale = (not packet or lattice(packet) is None or not field_array(packet)
                 or (want_fp and have_fp and want_fp != have_fp)
                 or (want_rev and have_rev and want_rev != have_rev)
                 or not self.reference_ok)
        if stale and self.connected and self.session_id:
            self.full_sync()
            packet = self.cache.read_geometry() or {}
            have_fp = str(packet.get("fingerprint") or self.fingerprint or "")
            have_rev = int(sweep_revision(packet) or self.sweep_revision or 0)
        if lattice(packet) is None or not field_array(packet):
            raise RuntimeError("the assigned map geometry is missing")
        if want_fp and have_fp and want_fp != have_fp:
            raise RuntimeError("cached geometry does not match the assigned fingerprint")
        if want_rev and have_rev and want_rev != have_rev:
            raise RuntimeError("cached geometry does not match the assigned sweep revision")
        if reference_sha(packet) and not self.reference_ok:
            self._fetch_reference()
        if reference_sha(packet) and not self.reference_ok:
            raise RuntimeError("the assigned map reference did not match its published hash")
        return packet

    def _grab_calibration_frame(self, env, game):
        if self.frame_fn is not None:
            frame = self.frame_fn(self)
            if frame is None:
                raise RuntimeError("the game screenshot is missing")
            return frame
        if game is None:
            raise RuntimeError("open the prepared challenge on the game display before scanning")
        try:
            from btd6ai import winutil
            winutil.focus_window()
        except Exception:
            pass
        for left in (3, 2, 1):
            self._set_calibration_phase("Aligning", "focus the game, %d" % left)
            if hasattr(game, "sleep"):
                from btd6ai.envbase import AutomationHeld, UserStop
                try:
                    game.sleep(1.0)
                except (UserStop, AutomationHeld):
                    raise RuntimeError("calibration stopped")
        frame = game.frame()
        if frame is None:
            raise RuntimeError("the game screenshot is missing")
        state = ""
        try:
            state = game.state(frame)
        except Exception:
            state = ""
        if state in ("victory", "defeat", "paused", "reward"):
            raise RuntimeError("the prepared challenge is not on an empty idle screen")
        if state == "other":
            # Custom challenges sometimes miss the Play-button anchor. Reject only terminal screens.
            pass
        elif state and state != "idle":
            raise RuntimeError("the prepared challenge is not idle")
        return frame

    def _preflight_calibration(self, env, job):
        """Fresh alignment from an actual game frame. Claim happens only after this succeeds."""
        from btd6ai.dist.layout import lattice
        new_map = job.get("base_fingerprint") in (None, "")
        game = getattr(env, "game", None) if env is not None else None
        if game is None and self.frame_fn is None:
            if getattr(self.args, "sim", False):
                raise RuntimeError("open the prepared challenge on the game display before scanning")
            from btd6ai.game_io import Game
            game = Game(self.cfg, stop_check=self._calibration_stop)
            game.command_pump = lambda: self.pump(env, None)
            game.hold_check = lambda: self.killed or self.paused
        self._set_calibration_phase("Aligning")
        if not new_map:
            self._ensure_assignment_geometry(job)
        frame = self._grab_calibration_frame(env, game)
        if new_map:
            matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            self.align_M = matrix
            self.alignment_status = "verified"
            self.alignment_rms = 0.0
            return game, frame, matrix
        if self.register_fn is not None:
            matrix = self.register_fn(self, frame)
            if matrix is None:
                raise RuntimeError("this screen did not match the assigned map reference")
            if not self.verify_alignment(matrix=matrix, frame=frame):
                raise RuntimeError("this screen did not match the assigned map reference")
            return game, frame, self.align_M
        if not self.verify_alignment(frame=frame):
            if self.alignment_status == "waiting":
                raise RuntimeError("the assigned map reference is not ready")
            rms = self.alignment_rms
            detail = "this screen did not match the assigned map reference"
            if rms is not None:
                detail += " (RMS %s)" % rms
            raise RuntimeError(detail)
        if self.align_M is None or lattice(self.cache.read_geometry() or {}) is None:
            raise RuntimeError("alignment did not produce a usable transform")
        return game, frame, self.align_M

    def run_prepared_calibration(self, env=None):
        """Claim and scan only after the operator confirms the prepared challenge."""
        from btd6ai.dist import calibrate as cal
        from btd6ai.dist.httpapi import public_error
        if self._calibration_active:
            return
        if self.in_game:
            self.calibration_job["message"] = "waiting for the current game to end"
            self.publish_status()
            return
        if self.killed or self.paused:
            self.calibration_job["message"] = "the scan waits until this PC is not held"
            self.publish_status()
            return
        job = dict(self.calibration_job or {})
        if not job.get("id") or str(job.get("device_id") or self.identity["device_id"]) != self.identity["device_id"]:
            self.calibration_job["message"] = "no calibration is assigned to this PC"
            self.publish_status()
            return
        if str(job.get("status") or "") in ("submitted", "published", "rejected", "cancelled", "failed"):
            self.calibration_job["message"] = "this calibration is no longer waiting for a scan"
            self.publish_status()
            return
        assigned = str(job.get("map_id") or "")
        new_map = job.get("base_fingerprint") in (None, "")
        if assigned and assigned != self.map_id and not new_map:
            self.calibration_job["message"] = "Switch trainer to %s and open challenge" % assigned
            self.publish_status()
            return
        if not self.connected or not self.session_id:
            self.calibration_job["message"] = "connect before claiming the calibration"
            self.publish_status()
            return
        self.calibration_cancel = False
        self._calibration_fail_sent = False
        self._set_calibration_phase("Awaiting prepared challenge")
        try:
            game, frame, matrix = self._preflight_calibration(env, job)
        except Exception as exc:
            self.calibration_job["message"] = self._calibration_fail_message(exc)
            self.calibration_phase = "Failed"
            self.publish_status()
            return
        try:
            claimed = cal.claim(self, job)
        except ApiError as exc:
            detail = public_error(exc.body, self.identity.get("trainer_token") or "")
            self.calibration_job["message"] = ("HTTP %s %s" % (exc.status, detail)).strip()
            self.publish_status()
            return
        job.update(claimed)
        self.calibration_job = job
        self._calibration_active = True
        cal.save_job(self.runs, {"id": job.get("id"), "status": "scanning"})
        try:
            if self.calibrate_fn is not None:
                payload = self.calibrate_fn(self)
            else:
                payload = self._capture_calibration(env, job, game=game, empty=frame, matrix=matrix)
            self._set_calibration_phase("Uploading")
            reply = cal.submit_payload(self, job, payload)
            self.calibration_job = dict(reply)
            self.calibration_job["message"] = "submitted; waiting for the server review"
            self._set_calibration_phase("Awaiting approval")
        except ApiError as exc:
            status = cal.job_status(self, job.get("id"))
            if str(status.get("status") or "") in ("submitted", "published", "rejected", "cancelled", "failed"):
                self._apply_calibration_status(status)
            elif exc.retryable or exc.status in (0, 401, 429) or exc.status >= 500:
                saved = cal.load_job(self.runs, job.get("id"))
                saved["status"] = "submitting"
                cal.save_job(self.runs, saved)
                self.calibration_job["status"] = "submitting"
                self.calibration_job["message"] = self._calibration_fail_message(exc)
                self._set_calibration_phase("Uploading", self.calibration_job["message"])
            else:
                self.cancel_calibration(self._calibration_fail_message(exc))
        except Exception as exc:
            status = cal.job_status(self, job.get("id"))
            if str(status.get("status") or "") in ("cancelled", "rejected", "failed", "published", "submitted"):
                self._apply_calibration_status(status)
            else:
                self.cancel_calibration(self._calibration_fail_message(exc))
        self._calibration_active = False
        self.publish_status()

    def _capture_calibration(self, env, job, game=None, empty=None, matrix=None):
        from btd6ai import campaign as C
        from btd6ai.dist import calibrate as cal
        from btd6ai.dist.layout import classify_lattice, lattice
        from btd6ai.dist.sweep import probe_lattice
        if self._calibration_stop():
            raise RuntimeError("calibration stopped")
        if game is None:
            game = getattr(env, "game", None) if env is not None else None
        if game is None and self.frame_fn is None:
            if getattr(self.args, "sim", False):
                raise RuntimeError("open the prepared challenge on the game display before scanning")
            from btd6ai.game_io import Game
            game = Game(self.cfg, stop_check=self._calibration_stop)
            game.command_pump = lambda: self.pump(env, None)
            game.hold_check = lambda: self.killed or self.paused
        if empty is None:
            empty = game.frame() if game is not None else self._grab_calibration_frame(env, game)
        new_map = job.get("base_fingerprint") in (None, "")
        packet = self.cache.read_geometry() or {}
        matrix = matrix if matrix is not None else self.align_M
        jpeg = None
        if new_map:
            frame, field, step_x, step_y = cal.new_map_frame(empty)
            jpeg = cal.reduced_jpeg(empty)
            matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            packet = {
                "map_id": job.get("map_id"),
                "reference_screen": frame,
                "geometry": {"field": field, "canonical": {"frame": frame},
                             "scan": {"land_grid": ["0"], "water_grid": ["0"], "step_x": step_x, "step_y": step_y}},
            }
            rows, cols = cal.lattice_shape(field, step_x, step_y)
            blank = ["0" * cols for _ in range(rows)]
            packet["geometry"]["scan"]["land_grid"] = blank
            packet["geometry"]["scan"]["water_grid"] = blank
            base = cal.new_map_envelope(job, frame, field, step_x, step_y, jpeg)
        else:
            if lattice(packet) is None:
                raise RuntimeError("the published lattice is missing")
            base = cal.existing_envelope(packet, job)
            field = base["field"]
        land_key, water_key = cal.calibration_probe_keys()
        local_size = (int(empty.shape[1]), int(empty.shape[0]))
        classified = classify_lattice(packet, matrix, local_size[0], local_size[1])
        coarse = cal.select_probe_points(classified, cal.slot_keep_points(packet, classified))
        self._set_calibration_phase(
            "Terrain land", "%d probes, %d HUD exclusions" % (len(coarse), classified["excluded"]))
        land_hits, water_hits = probe_lattice(
            game, packet, matrix, land_key, water_key, self._calibration_stop,
            on_progress=lambda text: self._set_calibration_phase("Terrain land", text, beat=False))
        land_grid = cal.hits_to_grid(packet, matrix, land_hits, local_size)
        self._set_calibration_phase("Terrain water")
        water_grid = cal.hits_to_grid(packet, matrix, water_hits, local_size)
        if not cal.disjoint(land_grid, water_grid):
            raise RuntimeError("land and water overlap")
        self._set_calibration_phase("Large clearance")
        large_hits = None
        for name in C.BIG_PROBES:
            key = C.TOWER_BY_NAME.get(name, {}).get("hotkey")
            if not key:
                continue
            found = cal.probe_key_hits(
                game, packet, matrix, key, self._calibration_stop, label=name,
                on_progress=lambda text: self._set_calibration_phase("Large clearance", text, beat=False))
            large_hits = found if large_hits is None else {pt: large_hits[pt] and found[pt] for pt in large_hits}
        if large_hits is None:
            raise RuntimeError("no large-tower probe was available")
        large_raw = cal.hits_to_grid(packet, matrix, large_hits, local_size)
        large_grid = cal.and_grids(large_raw, land_grid)
        if not cal.subset_of(large_grid, land_grid):
            raise RuntimeError("large clearance is not a subset of land")
        if not new_map:
            ok, reason = cal.retained_slots_ok(packet, land_grid, water_grid, large_grid)
            if not ok:
                raise RuntimeError(reason)
        game.clear_placement()
        self._set_calibration_phase("Track filling")
        from btd6ai import slotscan
        canon_w = int(base["reference_screen"]["w"])
        canon_h = int(base["reference_screen"]["h"])
        slotscan.fit_screen(canon_w, canon_h)
        captured = cal.capture_wave(
            game, empty, self._calibration_stop,
            on_progress=lambda text: self._set_calibration_phase(
                "Track filling" if str(text).startswith("waiting") else (
                    "Validating" if str(text).startswith("analyzing") else "Track capture"),
                str(text), beat=False),
            matrix=matrix, canon_size=(canon_w, canon_h), field=field, hud_boxes=slotscan.HUD_BOXES)
        self._set_calibration_phase("Validating")
        if isinstance(captured, dict):
            line, usable = captured["line"], captured["usable"]
            color, round_end = captured["color"], captured["round_end"]
        else:
            frames, round_end = captured
            empty_c = cal.warp_canonical(empty, matrix, canon_w, canon_h)
            frames_c = [cal.warp_canonical(frame, matrix, canon_w, canon_h) for frame in frames]
            color = cal.detect_color(frames_c, empty_c)
            if color not in ("purple", "blue"):
                raise RuntimeError("the prepared wave was not purple or blue")
            line, usable = cal.accumulate_track(
                frames_c, empty_c, color, field, slotscan.HUD_BOXES, stop_check=self._calibration_stop)
        track_grid = cal.rasterize_track(line, field, base["step_x"], base["step_y"])
        if usable < cal.MIN_FRAMES or not cal.track_complete(track_grid):
            raise RuntimeError("the captured track is incomplete")
        if self._calibration_stop():
            raise RuntimeError("calibration stopped")
        status = cal.job_status(self, job.get("id"))
        if str(status.get("status") or "") in ("cancelled", "failed", "rejected"):
            self._apply_calibration_status(status)
            raise RuntimeError(str(status.get("decision") or "the server cancelled this calibration"))
        return cal.finish_payload(base, land_grid, water_grid, large_grid, track_grid, usable, color, round_end)

    def cancel_calibration(self, reason):
        from btd6ai.dist import calibrate as cal
        job = dict(self.calibration_job or {})
        self.calibration_cancel = True
        status = {}
        if job.get("id") and self.connected and self.session_id:
            status = cal.job_status(self, job.get("id"))
            if status:
                self._apply_calibration_status(status)
                job = dict(self.calibration_job or job)
        state = str((status or job).get("status") or "")
        if state in ("cancelled", "rejected", "failed", "published", "submitted"):
            if state == "cancelled":
                self.calibration_phase = "Cancelled"
            return
        if (job.get("id") and self.connected and self.session_id
                and state in ("assigned", "scanning", "submitting")
                and not self._calibration_fail_sent):
            cal.fail_job(self, job, reason)
            self._calibration_fail_sent = True
            later = cal.job_status(self, job.get("id"))
            if later:
                self._apply_calibration_status(later)
                if str(later.get("status") or "") in ("cancelled", "rejected", "failed", "submitted", "published"):
                    return
        job["status"] = "failed"
        job["message"] = reason
        self.calibration_job = job
        try:
            saved = cal.load_job(self.runs, job.get("id"))
            saved.update({"id": job.get("id"), "status": "failed", "message": reason})
            if job.get("payload"):
                saved["payload"] = job.get("payload")
            cal.save_job(self.runs, saved)
        except Exception:
            pass
        self._set_calibration_phase("Failed", reason)

    def _retry_calibration_submit(self):
        from btd6ai.dist import calibrate as cal
        saved = cal.load_job(self.runs)
        body = saved.get("payload")
        if not isinstance(body, dict) or saved.get("status") not in ("submitting", "submitted"):
            return
        if not self.connected or not self.session_id or not saved.get("id"):
            return
        status = cal.job_status(self, saved.get("id"))
        if status:
            self._apply_calibration_status(status)
            state = str(status.get("status") or "")
            if state in ("submitted", "published", "rejected", "cancelled", "failed"):
                saved["status"] = state
                if state != "submitted":
                    saved["payload"] = saved.get("payload")
                cal.save_job(self.runs, saved)
                return
        if saved.get("status") == "submitted":
            return
        if str((status or {}).get("status") or saved.get("status") or "") not in ("scanning", "submitting"):
            return
        try:
            reply = cal.submit_payload(self, {"id": saved["id"]}, body)
        except ApiError:
            return
        if isinstance(reply, dict):
            saved["status"] = str(reply.get("status") or saved.get("status"))
            cal.save_job(self.runs, saved)
            self.calibration_job = dict(reply)

    def _retry_sweep_submit(self):
        from btd6ai.dist import sweep as sweepmod
        saved = sweepmod.load_job(self.runs)
        body = saved.get("candidate")
        if not isinstance(body, dict) or saved.get("status") not in ("submitting", "submitted"):
            return
        if not self.connected or not self.session_id or not saved.get("id"):
            return
        body = dict(body)
        body["device_id"] = self.identity["device_id"]
        body["session_id"] = self.session_id
        try:
            _status, reply, _hdr = self.http.call(
                "POST", API + "/sweeps/" + str(saved["id"]) + "/submit", body=body, timeout=60.0)
        except ApiError:
            return
        if isinstance(reply, dict):
            saved["status"] = str(reply.get("status") or saved.get("status"))
            sweepmod.save_job(self.runs, saved)
            self.sweep_job = dict(reply)
            if reply.get("status") in ("published", "rejected", "cancelled", "failed"):
                saved["candidate"] = None
                sweepmod.save_job(self.runs, saved)

    def _consume_sync(self):
        """Run one inventory sync. Simultaneous callers share the handshake and do not open two sessions."""
        with self._net:
            if self._closed:
                self.sync_requested = False
                return
            if not self.sync_requested or self.in_game:
                return
            self.sync_requested = False
            if self.connection in ("auth_failed", "identity_conflict"):
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
            try:
                self._full_sync_locked()
            except ApiError as exc:
                if self._closed:
                    return
                if exc.status == 401:
                    self.session_id = ""
                    self.connected = False
                    self.connection = "stale_session"
                if exc.status == 401 and self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                        return
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                self._note_handshake_error(exc, "sync")

    def _heartbeat_loop(self):
        while not self._closed and not self.stop.is_set():
            self.send_heartbeat()
            if self._closed or self.stop.is_set():
                break
            self._wake.wait(self.heartbeat_s)
            self._wake.clear()

    def send_heartbeat(self):
        if self._closed:
            return
        with self._net:
            if self._closed:
                return
            if self.connection in ("auth_failed", "identity_conflict"):
                self.connected = False
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
                try:
                    self._full_sync_locked()
                except ApiError as exc:
                    if not self._closed:
                        self._note_handshake_error(exc, "sync")
                    return
            self._post_heartbeat_locked(True)

    def _post_heartbeat_locked(self, renew):
        if self._closed or not self.session_id:
            return
        body = {
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "requested_at": utc_now(),
            "state": self.hud.get("task") or "",
            "map_id": self.map_id,
            "mode": self.mode,
            "hero": self.hero,
            "round": self.hud.get("round"),
            "lives": self.hud.get("lives"),
            "money": self.hud.get("money"),
            "task": self.hud.get("task"),
            "game_id": self.game_id or None,
            "exploration": self.explore_percent,
            "active_model_id": (self.active or {}).get("model_id"),
            "outstanding_uploads": self.journal.outstanding(),
            "kill_latched": self.killed,
            "kill_reachable": bool(self.connected and self.session_id),
            "paused": self.paused,
            "pending_model_id": (self.staged_model or {}).get("manifest", {}).get("model_id"),
            "map_revision": int(self.frozen.get("map_revision") or self.revision or 0) if self.in_game else int(self.revision or 0),
            "sweep_revision": int(self.frozen.get("sweep_revision") or self.sweep_revision or 0) if self.in_game else int(self.sweep_revision or 0),
            "alignment_status": self.alignment_status,
            "alignment_rms": self._finite_rms(),
            "disabled_slots": len(self.disabled_slots),
        }
        body.update(self._heartbeat_health())
        job = self.calibration_job or {}
        scanning = bool(self._calibration_active) or str(job.get("status") or "") in ("scanning", "submitting")
        if self.in_game:
            pass
        elif scanning and job.get("id"):
            body["game_id"] = None
            body["calibration_job_id"] = str(job.get("id"))
            body["calibration_phase"] = str(self.calibration_phase or job.get("status") or "")
            body["calibration_detail"] = str(self.calibration_detail or job.get("message") or "")[:180]
            body["task"] = self.calibration_phase or body.get("task")
            if job.get("map_id") and (self.discover or str(job.get("map_id")) == str(self.map_id)
                                      or job.get("base_fingerprint") in (None, "")):
                body["map_id"] = job.get("map_id")
        elif job.get("id"):
            body["calibration_job_id"] = str(job.get("id"))
            body["calibration_phase"] = str(self.calibration_phase or job.get("status") or "")
            body["calibration_detail"] = str(self.calibration_detail or job.get("message") or "")[:180]
            if self.discover:
                body["map_id"] = None
        elif self.discover:
            body["map_id"] = None
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/heartbeat", body=body, timeout=8.0)
        except ApiError as exc:
            if self._closed:
                return
            if exc.status == 401 and renew:
                self.connected = False
                self.session_id = ""
                self.connection = "stale_session"
                detail = public_error(exc.body, self.identity.get("trainer_token") or "")
                self.last_error = ("HTTP 401 %s" % detail).strip()
                if self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                    self._post_heartbeat_locked(False)
                return
            self._note_handshake_error(exc, "heartbeat")
            return
        if self._closed:
            return
        self.connected = True
        self.connection = "connected"
        self.last_heartbeat = utc_now()
        self.last_error = ""
        if isinstance(reply, dict):
            for cmd in reply.get("pending_commands") or []:
                self._queue_command(cmd)
            if reply.get("current_sweep_revision") and not self.in_game:
                # The heartbeat names the published terrain. The bytes still have to be fetched and hashed.
                if int(reply.get("current_sweep_revision") or 0) != int(self.sweep_revision or 0):
                    self.sync_requested = True
            if reply.get("sweep_assignments"):
                self._note_assignments(reply.get("sweep_assignments"))
            if "calibration_assignments" in reply:
                self._note_calibrations(reply.get("calibration_assignments"))
            if isinstance(reply.get("calibration_status"), dict):
                self._apply_calibration_status(reply.get("calibration_status"))
            elif (self.calibration_job or {}).get("id") and str((self.calibration_job or {}).get("status") or "") in (
                    "scanning", "submitting", "submitted"):
                self._poll_calibration_status()
            held = reply.get("held") or reply.get("trainer_held") or reply.get("on_hold") or reply.get("play_blocked")
            self.server_held = bool(held)
            if self.server_held:
                self.block_reason = public_error(reply, self.identity.get("trainer_token") or "") or "the server has put this trainer on hold"
        self.publish_status()
        try:
            from btd6ai import troubleshoot
            troubleshoot.collect(self.runs, env=self.env, session=self)
        except Exception:
            pass

    def _ws_loop(self):
        from btd6ai.dist.ws import client_connect
        delay = 1.0
        while not self._closed and not self.stop.is_set():
            if not self.session_id or self.connection in ("pending_approval", "auth_failed", "identity_conflict", "incompatible"):
                self._wake.wait(self.heartbeat_s)
                self._wake.clear()
                continue
            try:
                ws = client_connect(self._ws_url(), timeout=5.0)
                hello = json.dumps({
                    "type": "hello",
                    "device_id": self.identity["device_id"],
                    "trainer_token": self.identity["trainer_token"],
                    "session_id": self.session_id,
                })
                ws.send_text(hello)
                delay = 1.0
                while not self._closed and not self.stop.is_set():
                    text = ws.recv_text(timeout=self.heartbeat_s + 2)
                    if text is None:
                        break
                    try:
                        msg = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(msg, dict) and msg.get("type") == "commands":
                        for item in msg.get("commands") or []:
                            self._queue_command(item)
                    elif isinstance(msg, dict):
                        self._queue_command(msg)
            except Exception:
                if self._closed or self.stop.is_set():
                    break
                self._wake.wait(min(30.0, delay))
                self._wake.clear()
                delay = min(30.0, delay * 2)
                continue
            try:
                ws.close()
            except Exception:
                pass

    def _upload_counts(self):
        stored = 0
        for _name, journal in self._journals():
            for row in journal.rows:
                if row.get("status") == "stored":
                    stored += 1
        return stored

    def activity_text(self):
        """One sentence for the Main tab: what this trainer is doing right now."""
        if self.killed:
            return ("Kill switch is latched. Clear it from the server or this PC, then press Resume. "
                    "No tower will be placed until then.")
        if self.connection == "pending_approval":
            return "Waiting for the host to approve this trainer."
        if self.connection == "auth_failed":
            return "The server rejected this trainer's key. Restore the saved identity before starting again."
        if self.connection in ("waiting", "disconnected", "stale_session") and not self.ready:
            return "Connecting to the server. " + (self.block_reason or self.last_error or "No game has started.")
        if self.connection == "syncing":
            return "Syncing the server map, brain, and knowledge."
        cal = self.calibration_job or {}
        if str(cal.get("status") or "") in ("assigned", "scanning", "submitted", "submitting"):
            phase = self.calibration_phase or "Awaiting prepared challenge"
            return "Calibration %s. %s" % (cal.get("map_id") or self.map_id, phase)
        if not self.play_enabled and self.connected:
            job = self.sweep_job or {}
            if str(job.get("status") or "") in ("assigned", "scanning", "submitted", "submitting"):
                return "Connected to the server. A map sweep is assigned. Start training when the empty map is open."
            if self.discover:
                return "Connected to the server. This map is not published yet. Wait for a calibration assignment."
            return "Connected to the server. Training is not running."
        job = self.sweep_job or {}
        job_status = str(job.get("status") or "")
        if job_status in ("assigned", "scanning", "submitted", "submitting"):
            detail = job.get("message") or job.get("reason") or ""
            if self.in_game and job_status == "assigned":
                return "A map sweep is assigned. It waits until this game ends. " + detail
            if job_status == "scanning":
                return "Scanning the assigned map. " + detail
            if job_status in ("submitted", "submitting"):
                return "Sweep submitted. Waiting for the host to publish or reject it."
            return "A map sweep is assigned. Open the empty map, then scan it. " + detail
        if self._needs_alignment() and self.alignment_status != "verified":
            if self.alignment_status == "failed":
                return "Alignment failed. Leave the empty map on screen and press Scan prepared challenge."
            return "Calibrating this screen against the server map. Leave the empty map on screen."
        if self.disabled_slots and not self.in_game:
            ids = ", ".join(str(i) for i in self.disabled_slots)
            return "Alignment verified, but %d slots are off on this screen: %s." % (len(self.disabled_slots), ids)
        if self.block_reason and not self.ready:
            return str(self.block_reason)
        if self.paused:
            if self.hud.get("task") == "kill cleared":
                return "Kill cleared. Press Resume before the trainer will place a tower."
            return "Paused. Press Resume to continue."
        if self.in_game:
            return "In a game. Round %s, %s lives, $%s." % (
                self.hud.get("round") or 0, self.hud.get("lives") or 0, self.hud.get("money") or 0)
        if self.connection == "offline_cache":
            return "Server is offline. Using the last verified map and brain."
        if self.ready:
            return "Ready. The next game will use the server map and brain."
        task = str(self.hud.get("task") or "")
        return task or "Waiting to start."

    def publish_status(self):
        if self._closed:
            self.connection = "stopped"
            self.connected = False
        explore = self.explore_percent
        if explore is None:
            explore = None
        heartbeat_ok = bool(
            not self._closed and self.last_heartbeat and self.connected and self.session_id
            and self.connection == "connected" and not self.http.auth_blocked)
        payload = {
            "trainer_name": self.identity["display_name"],
            "device_id": self.identity["device_id"],
            "connection": self.connection,
            "connection_label": CONNECTION_LABELS.get(self.connection, self.connection),
            "connected": self.connected,
            "map_id": self.map_id,
            "mode": self.mode,
            "hero": self.hero,
            "round": self.hud.get("round"),
            "lives": self.hud.get("lives"),
            "money": self.hud.get("money"),
            "task": self.hud.get("task"),
            "game_time_s": round(time.time() - self.game_started, 1) if self.in_game and self.game_started else 0,
            "exploration_percent": explore,
            "active_model_id": (self.active or {}).get("model_id"),
            "active_model_version": (self.active or {}).get("version"),
            "pending_model_id": (self.staged_model or {}).get("manifest", {}).get("model_id"),
            "pending_model_version": (self.staged_model or {}).get("manifest", {}).get("version"),
            "last_sync": self.last_sync,
            "last_heartbeat": self.last_heartbeat,
            "last_error": self.last_error,
            "outstanding_uploads": self.journal.outstanding(),
            "stored_games": self._upload_counts(),
            "held_imports": len(self.legacy_receipts),
            "archive_note": self.archive_note,
            "legacy_problems": list(self.legacy_problems[-4:]),
            "kill_latched": self.killed,
            "paused": self.paused,
            "ready": bool(self.ready_for_game()) if not self._closed else False,
            "block_reason": self.block_reason,
            "limitation": LIMITATION,
            "controls_enabled": heartbeat_ok,
            "last_command": self.commands[-1] if self.commands else {},
            "recent_commands": self.commands[-8:],
            "review": self.review,
            "fingerprint": self.fingerprint,
            "obs_dim": int((self.profile or {}).get("obs_dim") or 0),
            "obs_schema": str((self.profile or {}).get("obs_schema") or ""),
            "board_slots": int((self.profile or {}).get("board_slots") or 0),
            "map_revision": int(self.revision or 0),
            "sweep_revision": int(self.sweep_revision or 0),
            "alignment_status": self.alignment_status,
            "alignment_rms": self._finite_rms(),
            "disabled_slots": len(self.disabled_slots),
            "disabled_slot_ids": list(self.disabled_slots),
            "runtime_slots": [list(point) for point in self.runtime_slots],
            "sweep_job": dict(self.sweep_job or {}),
            "calibration_job": dict(self.calibration_job or {}),
            "calibration_phase": self.calibration_phase,
            "calibration_detail": self.calibration_detail,
            "slot_count": self._n_slots(),
            "activity": self.activity_text(),
            "distributed": True,
        }
        path = status_path(self.runs)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, path)
        except OSError:
            pass
        return payload

    def close(self):
        self.calibration_cancel = True
        self._closed = True
        self._wake.set()
        trace.set_sink(None)
        threads = list(self._threads)
        self._threads = []
        for thread in threads:
            thread.join(timeout=max(2.0, self.heartbeat_s + 3.0))
        had_session = bool(self.session_id) and self.connection not in ("auth_failed", "pending_approval")
        if had_session:
            try:
                self.http.call("POST", API + "/trainers/disconnect", body={
                    "device_id": self.identity["device_id"],
                    "session_id": self.session_id,
                    "requested_at": utc_now(),
                }, timeout=5.0)
            except ApiError:
                pass
        self.connected = False
        self.connection = "stopped"
        self.block_reason = ""
        self.publish_status()


    def _heartbeat_health(self):
        """Screen size, DPI, cash health, and round counts for every heartbeat."""
        from btd6ai import winutil
        env = self.env
        game = getattr(env, "game", None) if env is not None else None
        window = winutil.game_client_size()
        screen = getattr(game, "screen", None)
        width = int(window[0]) if window else 0
        height = int(window[1]) if window else 0
        if width <= 0 or height <= 0:
            width = int(getattr(screen, "w", 0) or 0)
            height = int(getattr(screen, "h", 0) or 0)
        if width <= 0 or height <= 0:
            width, height = _measured_screen()
        width = min(7680, max(320, int(width or 0) or 320))
        height = min(4320, max(240, int(height or 0) or 240))
        dpi = int(winutil.display_dpi() or 96)
        dpi = min(480, max(48, dpi))
        money_ocr = str(getattr(game, "money_ocr", None) or getattr(env, "money_ocr", None) or "ok")
        if money_ocr not in ("ok", "unreadable", "recovered", "estimated"):
            money_ocr = "ok"
        payload = {
            "screen_width": width,
            "screen_height": height,
            "dpi": dpi,
            "money_ocr": money_ocr,
            "disabled_slots": len(self.disabled_slots),
        }
        if self.in_game and env is not None:
            hud_round = getattr(env, "hud_round", None)
            if hud_round is not None:
                try:
                    payload["hud_round"] = min(200, max(0, int(hud_round)))
                except (TypeError, ValueError):
                    pass
            payload["completed_rounds"] = min(200, max(0, int(getattr(env, "rounds_done", 0) or 0)))
        return payload


def _measured_screen():
    try:
        import ctypes
        user = ctypes.windll.user32
        return int(user.GetSystemMetrics(0)), int(user.GetSystemMetrics(1))
    except Exception:
        return 0, 0


def _measured_dpi():
    try:
        import ctypes
        return float(ctypes.windll.user32.GetDpiForSystem()) / 96.0
    except Exception:
        return None
