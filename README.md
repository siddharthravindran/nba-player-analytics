# NBA analytics

Models and tools built on one NBA data pipeline (2015-16 on, about 1,000 stats per player-season). Four areas:

| Folder | What it is |
|---|---|
| [`salary/`](salary/README.md) | **Market Value**: a LightGBM model of how the league prices a player's profile (R² 0.85 out of time), with SHAP explanations and a Streamlit app |
| [`awards/`](awards/README.md) | Award models, each in two kinds: **who voters will pick** (trained on Basketball-Reference vote shares, tested a season at a time) and **who deserves it** (wins added, no voters). MVP, DPOY, All-NBA, All-Star, All-Defensive, Rookie, Sixth Man, Most Improved, Coach of the Year |
| [`team/`](team/README.md) | Front-office tools: season projection, trade value (backtested), trade machine, draft-pick values |
| [`pipeline/`](pipeline/README.md) | Data extraction (NBA stats API, Basketball-Reference), the nightly refresh, and the charting utilities |
| `ratings/` | The player rating model everything else uses: a ridge regression from the box, tracking and play-type stats onto LEBRON |

## Setup

```bash
pip install -r requirements.txt
```

Notebooks and scripts live at the repo root and start with `import nba_paths`, which puts every folder on the import
path; the modules import each other by name (`from awards import ...`). Data is in `data/`, API responses are cached in
`cache/` (not in git).

- `01_modeling.ipynb`: trains the salary model.
- `02_data_pipeline_exploration.ipynb`: the working notebook for everything else (kept out of git; its outputs are large).
