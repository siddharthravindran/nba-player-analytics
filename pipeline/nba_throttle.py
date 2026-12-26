"""One shared limiter for every request to stats.nba.com (Dec 26, after the Dec 23 block).

Every nba_api call in every process goes through it once `install()` has run (nba_viz_utils runs it on import),
and plain `requests` calls to stats.nba.com can use `throttled_get()`. The state lives in one small file guarded
by a file lock, so the nightly run and a download script can't hit NBA.com at the same time or add up past the caps.

Rules
- One request at a time across all processes (the lock is held for the whole request).
- A gap between requests: 2.5 s for bulk downloads, 0.8 s for the nightly (the pace it already used).
- An hourly cap: 600 requests for bulk, 2500 for the nightly.
- Back off on trouble: a timeout, a dropped connection, HTTP 403 or 429 or a 5xx sets "blocked until" for every
  process: 3 hours after a bulk request fails, 30 minutes after a nightly one. While blocked, calls raise
  NBABlocked at once instead of knocking again. No retries live here, and nothing gets around a block
  (no new headers, proxies or IPs).
- Bulk downloads also refuse to start while the nightly is running (`bulk_ok()`).

Modes: install(mode="bulk") in download scripts; the default mode is "nightly". NBN_THROTTLE_MODE overrides.
Check the state any time: python3 pipeline/nba_throttle.py
"""
import fcntl
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "cache" / ".nba_throttle.json"
MODES = {
    "bulk": {"gap": 2.5, "per_hour": 600, "backoff": 3 * 3600},
    "nightly": {"gap": 0.8, "per_hour": 2500, "backoff": 30 * 60},
}
_mode = os.environ.get("NBN_THROTTLE_MODE", "nightly")


class NBABlocked(RuntimeError):
    """stats.nba.com is in back-off, or this process hit its hourly cap. Stop and come back later."""


def mode(m=None):
    global _mode
    if m:
        if m not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        _mode = os.environ.get("NBN_THROTTLE_MODE", m)
    return _mode


@contextmanager
def _locked():
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE.with_suffix(".lock"), "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)          # waits for any other process's request to finish
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _read():
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {"last": 0.0, "recent": [], "blocked_until": 0.0, "why": ""}


def _write(s):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s))
    tmp.replace(STATE)


def _bad(err=None, status=None):
    """Is this the kind of failure that means 'back off'? (Not a 400 for a bad parameter or a 404.)"""
    if status is not None:
        return status in (403, 429) or status >= 500
    name = type(err).__name__.lower()
    return any(k in name for k in ("timeout", "connection", "remotedisconnected", "protocol", "chunked"))


def call(fn, label=""):
    """Run fn() (one request to stats.nba.com) under the rules. Returns what fn returns."""
    cfg = MODES[_mode]
    with _locked():
        s, now = _read(), time.time()
        if s.get("blocked_until", 0) > now:
            left = int((s["blocked_until"] - now) / 60) + 1
            raise NBABlocked(f"stats.nba.com back-off for {left} more min ({s.get('why', '')})")
        s["recent"] = [t for t in s.get("recent", []) if t > now - 3600]
        if len(s["recent"]) >= cfg["per_hour"]:
            raise NBABlocked(f"hourly cap reached ({cfg['per_hour']} requests in {_mode} mode)")
        wait = s.get("last", 0) + cfg["gap"] - now
        if wait > 0:
            time.sleep(wait)
        status, err, out = None, None, None
        try:
            out = fn()
            status = getattr(out, "status_code", None)            # requests.Response
            if status is None:
                status = getattr(out, "_status_code", None)      # nba_api's NBAResponse
        except Exception as e:      # noqa: BLE001 (re-raised below)
            err = e
            status = getattr(getattr(e, "response", None), "status_code", None)
        done = time.time()
        s["last"], s["recent"] = done, s["recent"] + [done]
        trouble = (err is not None and _bad(err=err)) or (isinstance(status, int) and _bad(status=status))
        if trouble:
            s["blocked_until"] = done + cfg["backoff"]
            s["why"] = f"{label or 'request'}: {type(err).__name__ if err else 'HTTP ' + str(status)} at {time.strftime('%b %d %-I:%M%p')}"
        _write(s)
    if err is not None:
        raise err
    return out


def throttled_get(url, **kw):
    """requests.get for stats.nba.com, under the rules."""
    import requests
    return call(lambda: requests.get(url, **kw), label=url.split("?")[0].rsplit("/", 1)[-1])


_installed = [False]


def install(m=None):
    """Route every nba_api stats request through the limiter (safe to call more than once)."""
    mode(m)
    if _installed[0]:
        return
    from nba_api.stats.library.http import NBAStatsHTTP
    orig = NBAStatsHTTP.send_api_request

    def send(self, endpoint, parameters, *a, **k):
        return call(lambda: orig(self, endpoint, parameters, *a, **k), label=str(endpoint))

    NBAStatsHTTP.send_api_request = send
    _installed[0] = True


def nightly_running():
    out = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    return "pipeline/update_master" in out or "build_awards.py --publish" in out


def bulk_ok():
    """May a bulk download start now? Not during the nightly, and not in back-off."""
    if nightly_running():
        return False, "the nightly update is running"
    s = _read()
    if s.get("blocked_until", 0) > time.time():
        return False, f"in back-off until {time.strftime('%-I:%M%p', time.localtime(s['blocked_until']))} ({s.get('why', '')})"
    return True, ""


def status():
    s, now = _read(), time.time()
    n = len([t for t in s.get("recent", []) if t > now - 3600])
    b = s.get("blocked_until", 0)
    return {"requests_last_hour": n, "last": time.strftime("%b %d %-I:%M:%S%p", time.localtime(s["last"])) if s.get("last") else None,
            "blocked": b > now, "blocked_until": time.strftime("%b %d %-I:%M%p", time.localtime(b)) if b > now else None, "why": s.get("why", "")}


def clear_block():
    """Lift a back-off by hand (only after a person decides it's safe)."""
    with _locked():
        s = _read()
        s["blocked_until"], s["why"] = 0.0, ""
        _write(s)


if __name__ == "__main__":
    print(json.dumps(status(), indent=1))
