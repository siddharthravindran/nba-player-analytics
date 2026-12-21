"""Do Ask's ranks match the player pages? Compares every ranked player in every All stats number. Free: no Claude calls.

    /usr/bin/python3 pipeline/ask_rank_check.py [site folder]      # default: ../nothing-but-numbers
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site"))


def main():
    import pandas as pd
    import all_stats
    import build_awards as B
    site = Path(sys.argv[1]) if len(sys.argv) > 1 else B.SITE
    m, _, ranks = all_stats.prepare(pd.read_parquet(ROOT / "data" / "df_master_current.parquet"), B)
    tab = {}
    for _, _, stats in all_stats.GROUPS:
        for label, col, *_ in stats:
            order, n = ranks[label]
            tab[col] = {"n": n, "ranks": {m.at[i, "PLAYER_NAME"]: int(k) for i, k in order.items()}}
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "tab.json"
        f.write_text(json.dumps(tab))
        env = {**os.environ, "PATH": f"{Path.home()}/.local/node/bin:{os.environ['PATH']}"}
        sys.exit(subprocess.run(["node", str(ROOT / "pipeline" / "ask_rank_check.js"), str(ROOT / "site" / "ask_answer.js"), str(site), str(f)], env=env).returncode)


if __name__ == "__main__":
    main()
