"""How long Ask's typed questions take, by the kind of question, from the Worker's own log.

    python3 pipeline/ask_latency.py [--days 7] [--self] [--slow 10]

Visitors only unless --self (the eval runner, Muse and the user's ?nocount browsers). "instant" = drawn in the browser with
no Claude call. Times are the server's; a phone adds a few tenths. Read this before trying to make anything faster.
"""
import argparse
import collections
import json
import re
import statistics as st
import subprocess
import time
import urllib.request

URL = "https://api.nothingbutnumbers.net/api/ask/log"


def kind(question, spec):
    q, s = (question or "").lower().replace("\u2019", "'"), spec or {}
    if s.get("chart") == "none":
        return "refused" if s.get("reason") == "refused" else "no data"
    if s.get("chart") == "clarify":
        return "which one?"
    if s.get("substitute"):
        return "stand-in"
    if s.get("leave_out") or re.search(r"\b(not|aren't|isn't|besides|except|without|other than|outside)\b", q):
        return "exclusion"
    if re.search(r"\band (who|what|how|which|is|does)\b", q):
        return "two-part"
    if len(s.get("players") or []) > 1 or re.search(r"\b(vs|versus|compare|better)\b", q):
        return "compare"
    if s.get("fact") == "recent":
        return "recent games"
    return "fact lookup" if s.get("chart") == "fact" else "stat ranking"


def p95(t):
    return sorted(t)[max(0, int(len(t) * 0.95 + 0.999) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--self", action="store_true", dest="own")
    ap.add_argument("--slow", type=int, default=10)
    a = ap.parse_args()
    tok = subprocess.run(["security", "find-generic-password", "-s", "nothingbutnumbers-ask-admin", "-w"],
                         capture_output=True, text=True, check=True).stdout.strip()
    req = urllib.request.Request(f"{URL}?days={a.days}&limit=1000", headers={"Authorization": f"Bearer {tok}", "User-Agent": "nbn-ask-latency/1.0"})
    rows = json.loads(urllib.request.urlopen(req, timeout=30).read())
    groups, slow, instant = collections.defaultdict(list), [], 0
    for r in rows:
        if bool(r.get("self")) != a.own:
            continue
        if r.get("path") != "model":
            instant += r.get("path") in ("local", "cached")
            continue
        try:
            ms = json.loads(r["ms"])["total"] / 1000
            spec = json.loads(r["spec"]) if r.get("spec") else {}
        except (KeyError, TypeError, ValueError):
            continue
        k = kind(r.get("question"), spec)
        groups[k].append(ms)
        slow.append((ms, k, time.strftime("%b %d %H:%M", time.localtime(r["at"] / 1000)), r["question"][:80]))
    every = [t for v in groups.values() for t in v]
    print(f"{'the site and tests' if a.own else 'visitors'}, last {a.days} days: {len(every)} answered by Claude, {instant} instant or saved")
    for k, t in [("ALL", every)] * bool(every) + sorted(groups.items(), key=lambda x: -st.median(x[1])):
        print(f"{k:14}{len(t):5}  median {st.median(t):4.1f}s  p95 {p95(t):4.1f}s  under 4s {sum(x < 4 for x in t) / len(t):4.0%}")
    if slow:
        print("\nslowest:")
    for ms, k, at, q in sorted(slow, reverse=True)[:a.slow]:
        print(f"{ms:5.1f}s  {k:13} {at}  {q}")


if __name__ == "__main__":
    main()
