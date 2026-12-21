"""Run Ask's test set against the live Worker and grade the specs it returns.

    python3 pipeline/ask_eval_run.py                 # every question (costs money: ~2-4 cents a question)
    python3 pipeline/ask_eval_run.py --only A,B,L    # some groups
    python3 pipeline/ask_eval_run.py --ids A01,M18   # some questions

Each question goes to https://api.nothingbutnumbers.net/api/ask with the owner token (kept in the macOS keychain
item nothingbutnumbers-ask-admin, never printed), which skips the per-visitor limits but not the daily cap, and is
logged as the site's own testing. Follow-ups ("conv") send the previous question and spec, as the panel does.

Grading is on the spec, not wording: an item passes when the spec matches any one of its expected sets. Fields:
chart, stat, stat_xy, fact, award, players / players_has, teams, positions, season, season_type, season_from,
direction, top_n, floor (rotation players only), volume (enough attempts), filter, no_filter_on,
not_text (strings that must not appear anywhere in the reply). "note" is the expected answer for a person to check
against the drawn result, so those items are listed for review, not graded on it.
Minimums: the page applies the player pages' own (manifest.minimums), so a spec that adds its own games, minutes or
attempts filter fails ("own minimum") unless the question set that number. Ask's ranks themselves are checked against
the player pages without Claude: pipeline/ask_rank_check.py.
Results: data/ask_eval/<timestamp>.jsonl and a summary on screen.
"""
import argparse
import json
import threading
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.nothingbutnumbers.net/api/ask"
ORIGIN = "https://nothingbutnumbers.net"
FACT = {"award": "awards", "contract": "contracts", "game": "games", "injury": "injuries", "past_award": "past_awards",
        "story": "stories", "player": "players"}
GROUPS = {"G": ["PG", "SG"], "F": ["SF", "PF"], "BIG": ["PF", "C"], "WING": ["SG", "SF"]}
CURRENT = "2026-27"
RANKED = {"player_bar", "player_scatter", "player_season_change"}
MANIFEST = ROOT.parent / "nothing-but-numbers" / "ask" / "manifest.json"


def site_minimums():
    """{stat: [attempts column, how many]} the page applies by itself."""
    m = json.loads(MANIFEST.read_text()).get("minimums")
    if not m:
        raise SystemExit("the site's ask/manifest.json has no minimums yet: publish the site first")
    return m["columns"]


def fold(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().replace(".", "").replace("'", "").replace("’", "").strip()


def _pin_dns(host="api.nothingbutnumbers.net"):
    """If this machine's resolver can't find the API (a home router caching an old miss), ask Cloudflare's public
    resolver once and use that address for this run only."""
    import socket
    try:
        socket.getaddrinfo(host, 443)
        return
    except socket.gaierror:
        pass
    ip = subprocess.run(["dig", "+short", "@1.1.1.1", host], capture_output=True, text=True).stdout.split()
    if not ip:
        return
    real = socket.getaddrinfo
    socket.getaddrinfo = lambda h, *a, **k: real(ip[0] if h == host else h, *a, **k)
    print(f"(local DNS missed {host}; using {ip[0]} from 1.1.1.1)")


def token():
    return subprocess.run(["security", "find-generic-password", "-s", "nothingbutnumbers-ask-admin", "-w"],
                          capture_output=True, text=True, check=True).stdout.strip()


def ask(question, previous, tok):
    body = {"question": question, "page": "/eval", "previous": previous, "entry": "typed", "self": True,
            "anon_id": "eval-runner-0001", "session_id": "eval-session-0001"}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "Origin": ORIGIN, "Authorization": f"Bearer {tok}",
        "User-Agent": "nbn-ask-eval/1.0"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            out = json.loads(e.read())
        except Exception:
            out = {"error": f"http {e.code}"}
        out["status"] = e.code
    except Exception as e:
        out = {"error": f"{type(e).__name__}: {e}"}
    out["seconds"] = round(time.time() - t, 2)
    return out


def positions(ps):
    s = set()
    for p in ps or []:
        s.update(GROUPS.get(p, [p]))
    return s


def check(spec, e, raw, mins):
    """The fields of expected set e that the spec gets wrong ([] = pass)."""
    bad = []
    filt = spec.get("filters") or []
    cols = {f.get("column") for f in filt}
    if spec.get("chart") not in e.get("chart", [spec.get("chart")]):
        bad.append(f"chart {spec.get('chart')}")
        return bad
    if "stat" in e and spec.get("stat") not in e["stat"]:
        bad.append(f"stat {spec.get('stat')}")
    if "stat_xy" in e:
        x, y = e["stat_xy"]
        a, b = spec.get("stat"), spec.get("stat_y")
        if not ((a in x and b in y) or (a in y and b in x)):
            bad.append(f"stat_xy {a}/{b}")
    if "fact" in e and FACT.get(e["fact"], e["fact"]) != spec.get("fact"):
        bad.append(f"fact {spec.get('fact')}")
    if "award" in e and not str(spec.get("award") or "").startswith(e["award"]):
        bad.append(f"award {spec.get('award')}")
    got = {fold(p) for p in spec.get("players") or []}
    for k in ("players", "players_has"):
        if k in e:
            miss = [p for p in e[k] if fold(p) not in got and not any(fold(p).split()[-1] in g for g in got)]
            if miss:
                bad.append(f"players missing {miss}")
    if "teams" in e and set(e["teams"]) != set(spec.get("teams") or []):
        bad.append(f"teams {spec.get('teams')}")
    if "positions" in e and positions(e["positions"]) != positions(spec.get("positions")):
        bad.append(f"positions {spec.get('positions')}")
    if "season" in e and (spec.get("season") or CURRENT) != e["season"]:
        bad.append(f"season {spec.get('season')}")
    if "season_type" in e and spec.get("season_type") != e["season_type"]:
        bad.append(f"season_type {spec.get('season_type')}")
    if "season_from" in e and spec.get("season_from") != e["season_from"]:
        bad.append(f"season_from {spec.get('season_from')}")
    if "direction" in e and spec.get("direction") != e["direction"]:
        bad.append(f"direction {spec.get('direction')}")
    if "top_n" in e and spec.get("top_n") != e["top_n"]:
        bad.append(f"top_n {spec.get('top_n')}")
    site = [mins[c][0] for c in (spec.get("stat"), spec.get("stat_y")) if c in mins]        # attempts the page checks itself
    if spec.get("chart") in RANKED:
        asked = {e["filter"][0]} if "filter" in e else set()
        own = ({"GP", "MIN"} | set(site)) & cols - asked
        if own:
            bad.append(f"own minimum on {', '.join(sorted(own))}")
    elif e.get("floor") and not ({"GP", "MIN"} & cols):
        bad.append("no games/minutes floor")
    if "volume" in e and not any(c and c.startswith(e["volume"]) for c in cols | set(site)):
        bad.append(f"no {e['volume']} volume floor")
    if "filter" in e:
        c, op, v = e["filter"]
        if not any(f.get("column") == c and f.get("op") == op and float(f.get("value", -1)) == float(v) for f in filt):
            bad.append(f"filter {c} {op} {v} missing")
    if "substitute" in e and bool(spec.get("substitute")) != e["substitute"]:
        bad.append(f"substitute {spec.get('substitute')}")
    if "leave_out" in e and {fold(x) for x in e["leave_out"]} != {fold(x) for x in spec.get("leave_out") or []}:
        bad.append(f"leave_out {spec.get('leave_out')}")
    for k in ("last_n", "last_days"):
        if k in e and spec.get(k) != e[k]:
            bad.append(f"{k} {spec.get(k)}")
    for c in e.get("no_filter_on", []):
        if c in cols:
            bad.append(f"filter on {c}")
    for t in e.get("not_text", []):
        if t.lower() in raw.lower():
            bad.append(f"text {t!r}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--ids")
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=3)          # questions in flight at once; a conversation stays in order
    a = ap.parse_args()
    items = [json.loads(l) for l in open(ROOT / "pipeline" / "ask_eval.jsonl")]
    if a.only:
        items = [x for x in items if x["group"] in a.only.split(",")]
    if a.ids:
        items = [x for x in items if x["id"] in a.ids.split(",")]
    mins = site_minimums()
    tok = token()
    _pin_dns()
    out_dir = ROOT / "data" / "ask_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d_%H%M')}.jsonl"
    prev, rows, stop, lock = {}, [], threading.Event(), threading.Lock()

    def one(x):
        previous = prev.get(x["conv"]) if x["conv"] else None
        r = ask(x["question"], previous, tok)
        spec = r.get("spec")
        raw = json.dumps(r, ensure_ascii=False)
        if spec is None:
            fails = [f"no spec: {r.get('error')} {r.get('detail') or r.get('text') or ''}".strip()]
        else:
            tries = [check(spec, e, raw, mins) for e in x["expect"]]
            fails = [] if any(not t for t in tries) else min(tries, key=len)
            if x["conv"]:
                prev[x["conv"]] = {"question": x["question"], "spec": spec}
        notes = [e["note"] for e in x["expect"] if "note" in e]
        row = {"id": x["id"], "group": x["group"], "question": x["question"], "pass": not fails, "fails": fails,
               "notes": notes, "spec": spec, "repaired": r.get("repaired"), "seconds": r["seconds"], "reply": None if spec else r}
        with lock:
            rows.append(row)
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{'ok  ' if row['pass'] else 'FAIL'} {x['id']:5} {r['seconds']:5.1f}s  {x['question'][:60]}" + ("" if row["pass"] else f"  -> {'; '.join(fails)[:120]}"), flush=True)
        if r.get("error") == "budget":
            print("daily cap reached: stopping")
            stop.set()
            return
        time.sleep(a.pause)
    def chain(xs):
        for x in xs:
            if not stop.is_set():
                one(x)

    chains = {}
    for x in items:
        chains.setdefault(x["conv"] or x["id"], []).append(x)
    chain(chains.pop(next(iter(chains))))          # the first alone: it saves the instructions the rest reuse
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(chain, chains.values()))
    n, ok = len(rows), sum(r["pass"] for r in rows)
    print(f"\n{ok}/{n} passed ({100 * ok / max(n, 1):.0f}%)" + (" (stopped early)" if stop.is_set() else ""))
    by = {}
    for r in rows:
        by.setdefault(r["group"], [0, 0])
        by[r["group"]][0] += r["pass"]
        by[r["group"]][1] += 1
    print("  ".join(f"{g} {p}/{t}" for g, (p, t) in sorted(by.items())))
    print(f"results: {path}")


if __name__ == "__main__":
    main()
