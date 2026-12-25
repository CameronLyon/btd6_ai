"""HTTP client for /api/v1. Tokens are sent and never written to the log.

Retries: timeouts and HTTP 5xx use jittered backoff capped at 30 seconds.
HTTP 429 waits for Retry-After. HTTP 401 is not retried for that one call.
The session decides whether a 401 is a revoked token or a stale session.
HTTP 403 means the host has not approved this trainer yet; the same identity is retried later.
A rejected packet (400, 409, 422) stops retries for that call.
POST /games/start treats 409 and 429 as a wait: the caller must not crash and must not mint a new game id.
"""
import json
import random
import time
import urllib.error
import urllib.request


class ApiError(Exception):
    def __init__(self, status, body, retryable, retry_after=0.0):
        super().__init__("HTTP %s" % status)
        self.status = int(status)
        self.body = body
        self.retryable = bool(retryable)
        self.retry_after = float(retry_after or 0.0)


class DiskGuard(Exception):
    """The disk refused a write. Callers must keep the data they already had."""


def public_error(body, secret=""):
    """Server text safe to show. The trainer token and authorization values are removed."""
    if isinstance(body, dict):
        parts = []
        for key in ("error", "reason", "message", "detail"):
            value = body.get(key)
            if isinstance(value, str) and value and value not in parts:
                parts.append(value)
        text = "; ".join(parts)
    elif isinstance(body, (bytes, bytearray)):
        text = ""
    else:
        text = str(body or "")
    if secret:
        text = text.replace(str(secret), "[redacted]")
    return text[:240]


def header_value(headers, name):
    """Header lookup that ignores case. HTTP intermediaries may rewrite `X-Sha256`."""
    if not headers:
        return ""
    want = name.lower()
    for key, value in headers.items():
        if str(key).lower() == want and value not in (None, ""):
            return str(value)
    return ""


def _parse_body(raw, content_type):
    if not raw:
        return {}
    if "json" in (content_type or "").lower() or raw[:1] in (b"{", b"["):
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {"raw": raw}
    return raw


class Client:
    def __init__(self, base_url, token, log=None, sleep=time.sleep, rng=None, max_attempts=6):
        self.base = str(base_url or "").rstrip("/")
        self.token = token or ""
        self.log = log
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.max_attempts = int(max_attempts)
        self.auth_blocked = False
        self.invalid = False
        self.session_id = ""

    def set_token(self, token):
        self.token = token or ""

    def _url(self, path, query=None):
        if not path.startswith("/"):
            path = "/" + path
        url = self.base + path
        if query:
            parts = []
            for key, value in query.items():
                if value is None:
                    continue
                parts.append("%s=%s" % (urllib.request.quote(str(key)), urllib.request.quote(str(value))))
            if parts:
                url += "?" + "&".join(parts)
        return url

    def request(self, method, path, body=None, raw=None, query=None, headers=None, timeout=30.0, accept_raw=False):
        """One attempt. `body` is encoded as JSON. `raw` is sent as the body bytes."""
        hdrs = {"Accept": "application/json"}
        if self.token:
            hdrs["Authorization"] = "Bearer " + self.token
        if self.session_id:
            hdrs["X-Session-ID"] = self.session_id
        if headers:
            hdrs.update(headers)
        data = raw
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json; charset=utf-8")
        req = urllib.request.Request(self._url(path, query), data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
                ctype = resp.headers.get("Content-Type", "")
                # Geometry and knowledge are hashed as the exact bytes on the wire.
                # Parsing them first and writing them back out changes the digest.
                if accept_raw:
                    return resp.status, payload, dict(resp.headers)
                return resp.status, _parse_body(payload, ctype), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
            parsed = _parse_body(payload, ctype)
            retry_after = 0.0
            if exc.headers and exc.headers.get("Retry-After"):
                try:
                    retry_after = float(exc.headers.get("Retry-After"))
                except (TypeError, ValueError):
                    retry_after = 0.0
            retryable = exc.code == 429 or exc.code >= 500
            if exc.code == 401:
                # One call stops. A stale session can still reconnect; only register marks the token revoked.
                retryable = False
            elif exc.code == 403:
                # Host approval is still pending. Keep the saved identity and try again later.
                retryable = False
            elif exc.code in (400, 409, 422):
                self.invalid = True
                retryable = False
            if path.endswith("/games/start") and exc.code in (409, 429):
                # A start that the server did not accept is a wait, not a crash and not a rejected packet.
                self.invalid = False
                retryable = False
            raise ApiError(exc.code, parsed, retryable, retry_after)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ApiError(0, {"error": "transport", "detail": type(exc).__name__}, True)

    def call(self, method, path, **kwargs):
        """Retry a retryable failure. Stops immediately on bad credentials or a rejected packet."""
        attempt = 0
        while True:
            attempt += 1
            try:
                return self.request(method, path, **kwargs)
            except ApiError as exc:
                if not exc.retryable or self.auth_blocked or attempt >= self.max_attempts:
                    raise
                if exc.status == 429 and exc.retry_after > 0:
                    delay = min(30.0, exc.retry_after)
                else:
                    cap = min(30.0, 0.5 * (2 ** (attempt - 1)))
                    delay = self.rng.uniform(0.0, cap) if cap else 0.0
                if self.log is not None:
                    self.log.warning("server %s %s failed (%s), retrying in %.1fs", method, path, exc.status, delay)
                if delay:
                    self.sleep(delay)
