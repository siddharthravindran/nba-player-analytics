# Ask: plain-English charts on nothingbutnumbers.net

Design doc, 2026-12-14. Status: proposal. Nothing here is built, deployed or paid for yet.

## What we're building

A page, `ask.html`, where a fan types a question like "who's the best catch-and-shoot shooter this season?" and gets a chart. Under the chart is a line that says how the question was read.

It reuses the design of `pipeline/ask_plot.py` (`PlotAssistant`), which already works in the notebook:

1. Claude reads the question and returns a small JSON **spec**: the chart type, the columns, the season and the filters. It never writes code.
2. The spec is checked against the real data. Every column must exist, every season must be in the data, every player name must match a real player, and every filter is a numeric (column, op, value) triple. If the check fails, the error goes back to Claude once so it can fix the spec.
3. Plotting code we already wrote draws the spec.

The public version keeps that contract and changes where each step runs:

```
browser (ask.html, static, GitHub Pages)
   │  POST {question, previous_spec?}
   ▼
Cloudflare Worker  ── holds the API key (a Worker secret), rate limits, enforces the daily $ cap
   │  calls Claude, validates the spec against ask/manifest.json, repairs once
   ▼
returns {spec, describe, warnings}   ← the spec only, never data
   │
browser fetches the static data slices the spec names (ask/…json on Pages, CDN-cached)
   ▼
browser filters, ranks and draws an SVG chart, with "How I read your question" underneath
```

Why this design matters, and why it's worth talking about in interviews: the model's output is a small value in a closed set, so it can be checked. Any answer can be audited from the line under its chart. A prompt injection can't make the site run code or read anything outside the public data. The worst it can do is produce a valid but strange chart, or a "can't answer that".

---

## 1. Hosting: a Cloudflare Worker that returns the spec only

**Recommendation:** one Cloudflare Worker, on the Free plan to start, in JavaScript. It returns the validated spec only, not the data and not a rendered chart.

- **Why a Worker:** GitHub Pages can't keep a secret, so something has to hold the API key. A Worker is the smallest such thing. It has no server to run, and it starts in milliseconds, so the wait is just the Claude call. The Free plan allows "100,000 per day" requests and "10 milliseconds of CPU time per invocation" (Cloudflare Workers pricing page, checked 2026-12-14). Time spent waiting on the Claude call is network wait, not CPU time. Validating a spec is a few set lookups, well under 10 ms. The Paid plan, with a "minimum charge of $5 USD per month", is only needed if Free runs out.
- **Why spec only:** the browser already needs the data to draw the chart, so sending data from the Worker too would just double it. Specs are a few hundred bytes. The data slices are static files that the CDN caches. This keeps the Worker free of data: it holds no parquet and does no pandas work, and it can't leak anything that isn't already public.
- **What the Worker needs to validate:** `ask/manifest.json`, which the nightly build writes to the site. It lists the columns of each frame (player, team, monthly), the seasons and season types, the players in each season, the chart types enabled in v1, and the default sample floors. The Worker fetches it with a short cache TTL (about 1 h). The system prompt (the instructions plus the catalogue) is built nightly into `ask/prompt.json`. Python stays the one source of truth for `CHARTS`, `SPEC_SCHEMA`, `INSTRUCTIONS` and the catalogue, and the Worker never has its own copy that could drift.
- **Validation is ported to JS, with a parity test.** `PlotAssistant.render` validates and draws in the same pass. The Worker needs only the validation half: `_column`, `_season`, `_names` and the filter checks. Port that half to about 150 lines of JS. A fixtures file `ask/spec_fixtures.json` holds good specs, bad specs and the error each should raise. Python and JS must both pass it (see the eval plan).
- **Where it's served from:** a `*.workers.dev` URL works with no DNS changes. **The workers.dev subdomain is chosen per account and shows in every request URL, so it must be brand-only** (for example `nbn-ask`), never a personal name. A route on `nothingbutnumbers.net` only works if the domain's DNS is on Cloudflare (see open questions).
- **Secrets:** the key goes in with `wrangler secret put ANTHROPIC_API_KEY`, pasted by you from the keychain. It is never in the repo, never in `wrangler.toml`, and never in this doc. Use a dedicated Console workspace and key for the site, so it can be revoked without touching your notebook key.
- **CORS:** allow only `https://nothingbutnumbers.net`. That doesn't stop someone with curl, so the rate limits do the real work. It does stop other sites from embedding the endpoint.

**Rejected alternatives:**
- A Python Worker running `ask_plot.py` as-is: it would need pandas at the edge, and the validation code it would reuse is short.
- A small VM or Fly app: a server to patch, and it costs money even with no traffic.
- Calling Claude straight from the browser: that would expose the key.

### Request/response contract

```jsonc
// POST /ask
{ "question": "best catch and shoot shooters this year",   // ≤ 300 chars, trimmed
  "previous": { "question": "...", "spec": { ... } } }       // optional, for follow-ups; the Worker re-validates it

// 200
{ "spec": { ...SPEC_SCHEMA... },
  "describe": "Bars · Catch-and-shoot 3P% · 2026-27 regular season · ≥ 8 games, ≥ 15 min, ≥ 2 C&S 3PA a game · top 15",
  "warnings": ["Added a minimum of 2 catch-and-shoot 3-point attempts a game so a few lucky shots can't top the list."],
  "repaired": false }

// 200, can't be answered
{ "spec": { "chart": "none", "explanation": "..." }, "suggestions": ["...", "..."] }

// 429 { "error": "rate", "retry_after": 40 }   503 { "error": "budget" }   422 { "error": "invalid", "detail": "..." }
```

---

## 2. Data: static per-column JSON, historical seasons frozen, current season nightly

The master is `data/df_master_current.parquet`: 8,868 player-season rows × 782 columns. After `ask_plot` adds the profile and Basketball-Reference columns it is 839 columns, 826 of them numeric. It covers 2015-16 through 2026-27, regular season and playoffs. 2026-27 has only regular-season rows so far (495 players, max 26 GP as of today's file).

Measured today: shipping a whole season as one JSON file isn't viable for a page that may only need two columns.

| Slice (4 significant figures, columnar JSON) | Raw | gzip -9 |
|---|---|---|
| One season, all 826 numeric columns (2026-27, 495 rows) | 2.06 MB | 510 KB |
| One season, all columns (2025-26, 582 rows) | 2.46 MB | 640 KB |
| All seasons, all columns (8,868 rows) | 36.8 MB | 8.5 MB |
| **One column, all historical rows** (e.g. `PTS`, 8,373 rows) | 36 KB | **9–12 KB** |
| **One column, current season** (`PTS`, 495 rows) | 2.2 KB | **0.65–0.85 KB** |
| Row index, historical (season, type, name, team) | 286 KB | **29 KB** |
| Row index, current season | 11 KB | **4.5 KB** |

**Recommendation: one file per column, with history and the current season split.**

```
ask/manifest.json            columns per frame, seasons, players per season, chart types, floors
ask/prompt.json              system prompt text (instructions + catalogue), rebuilt nightly
ask/p/hist/_rows.json        row index for 2015-16 … 2025-26 (season, playoffs flag, name, team), frozen
ask/p/hist/<COL>.json        one array per column, aligned to _rows, frozen
ask/p/cur/_rows.json         2026-27 row index, nightly
ask/p/cur/<COL>.json         2026-27 values, nightly
ask/teams_2026-27.json       teams + zones + play types + contest frames (team charts only have this season on disk)
ask/monthly_2026-27.json     monthly player splits (only 2026-27 exists: Oct, Nov, Dec)
ask/profiles_2026-27.json    precomputed player_profiles.build_profiles output (phase 3)
```

- **A typical chart loads about 20–60 KB.** A current-season bar chart fetches the 4.5 KB row index plus the stat and filter columns at under 1 KB each. A career-trend chart fetches the 29 KB historical index plus about 12 KB per column. Both index files are cached after the first question. GitHub Pages serves JSON gzipped.
- **The historical files are written once, at season rollover, and never change.** Only `ask/p/cur/` (about 0.6 MB gzipped across all files) and the small team, monthly and manifest files are rewritten each night. That keeps git churn about the size of what the nightly build already rewrites. For scale, `.git` is 123 MB today after 36 commits. If the repo grows too fast, move `ask/p/` to Cloudflare R2 behind the same Worker. Don't do that for v1.
- **Seasons kept: all of them** (2015-16 → 2026-27, regular season and playoffs). Career-trend and season-change questions are some of the most natural ones fans ask, and history costs nothing per night once it's frozen.
- **Columns kept:** the same set the notebook catalogue offers, so eval results carry over one-to-one. Leave out:
  - identity and ID columns (`PLAYER_ID`, `TEAM_ID`, `SEASON_ID`, `BBR_ID`, …), except name and team in the row index;
  - the 60 Synergy outcome splits (`*_FT_POSS_PCT`, `*_TOV_POSS_PCT`, `*_SF_POSS_PCT`, `*_PLUSONE_POSS_PCT`, `*_SCORE_POSS_PCT`, `*_FGMX`). Fans don't ask for them, and they crowd the catalogue.

  That takes the catalogue from about 705 to about 645 master columns. Narrowing further (the 78 shot-clock and 63 dribble-count columns) is a decision to make from eval results, not now.
- **Add one thing the notebook lacks: skill columns.** `site/skills.py` ranks 11 skills (rim protection, catch-and-shoot, isolation, …) by points added per game over league average, shrunk toward league average for small samples. If Ask answers "best isolation scorer" with raw `ISO_PPP` and a floor, it will disagree with the site's own Isolation page. Export each skill's `VAL` as a column (`SKILL_ISOLATION`, …). Tell the model to use them for "best at X" questions. Make the response link the matching `skills/<slug>.html`. One site, one answer.
- **Where it's built:** a new `site/ask_data.py`, called from `build_awards.main()` the same way `skills.py` is. It writes everything under `ask/`, and `ask/p/hist/` only when that folder is missing or the season has rolled over.

**Names:** the data stores names ASCII-folded ("Luka Doncic", "Nikola Jokic"). Fans will type "Dončić" and "Jokić". `_names` in `ask_plot.py` relies on difflib (cutoff 0.75), which probably catches these but isn't guaranteed to. The JS port should fold accents (NFKD, strip combining marks) before matching. The same small fix would help the notebook (see follow-ups).

---

## 3. Charting in the browser: hand-written SVG, the same way the site already draws

The site has no Plotly. Charts are hand-built: `CHART_JS` in `build_awards.py` draws the award-race lines as plain SVG strings in vanilla JS, with the site's dark palette, JetBrains Mono axis labels and accent colours.

**Recommendation:** an `ask.js` of a few hundred lines that draws SVG in that same style, starting with v1's six charts:

| v1 chart (from `CHARTS`) | Browser rendering |
|---|---|
| `player_bar` | horizontal ranked bars, value label at the end, the site's `bars()` look |
| `player_scatter` | dots, top/outlier labels, quadrant lines at the league median (as `plot_team_quadrant`) |
| `player_trend_seasons` | one line per player across seasons, end labels (the `mvp_chart` look) |
| `player_season_change` | diverging bars, season A → season B |
| `team_bar` | ranked bars, team colours from the existing `team_tag` palette |
| `team_scatter` | dots labelled with team abbreviations (no logos in v1) |

Later phases add `player_trend_months`, `player_month_change`, the team heatmaps (`team_shot_zones`, `team_play_types`, `team_zone_stack`, `team_contest`) and the profile charts (`player_profile`, `player_compare`, `player_similar`).

- **Why not Plotly or another library:** the full Plotly bundle is several megabytes. That's a lot to load on the page fans would visit most for one chart. It also wouldn't look like the rest of the site. Six chart types with known shapes don't need a general-purpose library.
- **v1 has only six charts, so the public prompt lists only those six** (`CHARTS` filtered by `manifest.charts`). The model can't pick a chart the page can't draw. A question that needs a heatmap gets `chart: "none"` with a pointer to the page that has it.
- **Ranking matches the notebook:** `is_lower_better` decides sort direction, and "top" always means best. Export `is_lower_better` as a per-column flag in the manifest. Don't re-implement the rule in JS.
- **Mobile:** bars are the main case on a phone. Cap `top_n` at 15 on narrow screens and say so in the spec line.

---

## 4. Abuse and cost

### Prices (from the Claude pricing page, checked 2026-12-14)

| Model | Input | 5-min cache write | Cache hit | Output |
|---|---|---|---|---|
| Claude Opus 5.5 (`claude-opus-5-5`, what `ask_plot.py` uses) | $4 / MTok | $5 / MTok | $0.20 / MTok | $20 / MTok |
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | $2 / MTok | $2.50 / MTok | $0.10 / MTok | $10 / MTok |
| Claude Haiku 5.5 (`claude-haiku-5-5`, prompts ≤ 100K tokens) | $0.10 / MTok | $0.125 / MTok | $0.01 / MTok | $0.50 / MTok |

Thinking tokens are billed as output.

### Cost per question

These are estimates to confirm in phase 0, not measurements. Assumptions:

- **System prompt:** about 7,500 tokens, cached. Measured: `INSTRUCTIONS` plus today's catalogue is 22.6K characters (1.9K + 20.7K). Text heavy with column names tokenizes poorly, and the 4.7+ tokenizer produces about 30% more tokens than older ones, so expect roughly 6–8K tokens. The exact count comes from `count_tokens` in phase 0.
- **User turn:** about 400 tokens (date context, the question, the previous spec for follow-ups).
- **Output:** about 1,000 tokens (a spec is about 250 tokens; the rest is adaptive thinking at `effort: medium`, which is what `ask_plot.py` sends). This is the least certain number.

| Per question | Cache warm | Cache cold (writes the system prompt) |
|---|---|---|
| Opus 5.5 | **≈ $0.023** (0.0015 cache read + 0.0016 input + 0.020 output) | **≈ $0.059** (0.0375 write + 0.0016 + 0.020) |
| Sonnet 5.5 | ≈ $0.012 | ≈ $0.030 |
| Haiku 5.5 | ≈ $0.0006 | ≈ $0.0015 |

A repair (second call) adds about one warm call. **Plan on about $0.06 per question.** On a quiet site the 5-minute cache will usually be cold, because questions won't arrive within five minutes of each other. The 1-hour cache write costs $8/MTok on Opus 5.5 (about $0.06 for this prompt) and only pays off with at least two more questions within the hour. Start with 5 minutes and look at the logs.

**Model:** launch on **Opus 5.5 at `effort: medium`, the same configuration the notebook uses**, so the eval baseline is the system you already trust. The eval (section 6) then measures `effort: low`, Sonnet 5.5 and Haiku 5.5 on the same questions. Switching is your call once the numbers are in. At Haiku's price the daily cap would stop mattering, but only if its spec accuracy holds. Keep `fallbacks: "default"` (the server-side refusal fallback) as `ask_plot.py` has it.

**Lower `max_tokens` for the public endpoint.** `ask_plot.py` uses 16,000, which allows up to $0.32 of output per call on Opus. Use 4,000 publicly. The eval checks that `stop_reason == "max_tokens"` never happens at that setting. With that, the **worst case** (cold cache, repair, both calls hitting 4K output) is about **$0.20 per question**.

### Limits, enforced in the Worker

One Durable Object, `Budget`, holds every counter. Durable Objects give one strongly consistent counter across all Cloudflare locations, and the Free plan allows "SQLite rows written: 100,000 / day", far more than needed. KV is a bad fit: its Free plan allows only 1,000 writes a day. The Workers Rate Limiting binding is "approximate and apply separately in each Cloudflare location", which is fine as a burst guard but not as a spend cap.

| Limit | Value to start | How |
|---|---|---|
| **Daily spend cap (hard)** | **$3/day** (about 50 cold or 130 warm questions; 15 at worst case) | Before each call, **reserve** the worst-case $0.20 in `Budget`. Afterwards, settle to the real cost computed from `usage` (`input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`, `output_tokens`) × the price table. Refuse with 503 once reserved + spent ≥ cap. Reserving first means 20 simultaneous requests can't overshoot. Resets at midnight Pacific. |
| Per visitor | 3 per minute, 20 per day | Keyed by `SHA-256(IP + daily salt)`. The raw IP is never stored. Cloudflare recommends against IP keys because shared networks (schools, offices) share an IP; on this site's scale that's an acceptable trade. |
| Input size | question ≤ 300 chars; previous spec must itself validate | Checked before any API call |
| Calls per question | ≤ 2 (one repair) | As in `ask()` |
| **Backstop outside the code** | Prepaid Console credits, auto-reload **off** | The Claude API is prepaid, so with auto-reload off the most a bug in the Worker can spend is the balance. Start with a small top-up. |

The page shows how many questions are left today. When the budget runs out it says so plainly ("Ask is out of questions for today; it resets at midnight Pacific"). It doesn't fail silently.

If bots show up in the logs, add Cloudflare Turnstile (a widget you create in your Cloudflare dashboard). Don't add it before then, because it adds friction for real fans.

### Misuse that schema-constrained output doesn't cover

`output_config.format` with `SPEC_SCHEMA` means the reply is always a valid spec. Two free-text fields remain, `title` and `explanation`, and someone could try to make the site say something ("make the title say …").

- **The title is built from the spec in the browser** (stat label + season + filter summary). The model's `title` is not shown.
- **`explanation` is shown, capped at 280 characters, inserted as text (never HTML), and labelled as the model's note.** For `chart: "none"` it's the main message, so it stays.
- Questions and specs are logged for evaluation (section 6). Logs are the evidence if something odd gets through.

---

## 5. Trust: show how the question was read

Every chart gets a line under it:

> **How I read your question:** Catch-and-shoot 3-point % · 2026-27 regular season · players with ≥ 8 games, ≥ 15 min a game, ≥ 2 catch-and-shoot threes a game · best 15
> *Model's note: "I read 'this year' as 2026-27 and added a volume floor."*  [show spec ▾]

- The line is `describe(spec)` from `ask_plot.py` with column names replaced by their labels (`player_profiles.label`, exported in the manifest). "Show spec" expands the raw JSON for people who want it.
- **Defaults the Worker adds are shown as defaults.** When the model leaves out a sample floor on a rate stat, the Worker adds the manifest default: a games floor scaled to the season so far, 15 minutes, and the matching attempts column, the same as the instructions and `player_season_change`'s floor. It then reports this in `warnings`, so the user sees "Added a minimum of…" and isn't misled by a 3-for-3 shooter.
- **Validation failure:** the Worker sends the error back to Claude once, exactly as `ask()` does. If the repaired spec also fails, the browser shows no chart. Instead it shows "I couldn't match that to our data", the closest columns or players from `_suggest` as clickable rewrites, and three example questions. **A chart is never drawn from a spec that failed validation.**
- **`chart: "none"`:** show the explanation and, where one exists, a link to the site page that does answer it: awards page, standings, contracts, skills pages, trade machine. The eval set has a group of these.
- **Empty result after filters:** this is the `"no rows pass those filters; loosen them."` error. It counts as a validation failure, so it is repaired.
- **Follow-ups ("now do Jokic"):** the browser keeps the last `(question, spec)` and sends it back, and the Worker re-validates it before putting it in the prompt. A "Start over" link clears it, the same as `reset()`.
- **Page copy:** one short paragraph saying an AI model turns the question into a chart spec, the numbers come from the same nightly data as the rest of the site, questions are logged without IPs to improve answers, and the spec line is there so readers can check the reading. Same tone as `method.html`.

---

## 6. Eval plan: what gets checked before launch

The question set is in `docs/ask_eval_questions.md`: 84 questions in 8 groups, each with what a correct spec must contain. Phase 2 turns it into `pipeline/ask_eval.jsonl` and a runner.

1. **Spec accuracy, checked by code.** Each item lists required properties (`chart ∈ {…}`, `stat ∈ {…}`, `season == …`, `players ⊇ {…}`, "has a volume floor on FG3A", `chart == "none"`). These are checked by plain assertions, not an LLM judge. Most "correct" readings are sets of acceptable columns, so assertions cover them. A judge would add its own cost and noise.
   - The runner calls `PlotAssistant.plan()` and then the validation half of `render()`. The same loop runs in the Worker.
   - Run each item **3 times**. Report the pass rate per group and the items that pass only sometimes.
   - **Cost per full run on Opus 5.5 at medium:** 84 questions × about $0.025 warm (runs back to back keep the cache warm), about $2–3. Three repeats is about $7–9. Each configuration compared (low effort, Sonnet 5.5, Haiku 5.5) is about another $1–8. **These runs spend real money, so each one waits for your go-ahead.**
2. **Python↔JS validator parity (free).** `ask/spec_fixtures.json` holds about 40 hand-written specs: valid ones, a misspelled column, a season not in the data, an unknown player, an accent-folded name, an empty filter result, a non-numeric column. Both `PlotAssistant` validation and the Worker's JS must give the same verdict on each.
3. **Rendered answers match pandas (free).** For every passing spec in run 1, compute the top 5 rows in pandas and compare them with what `ask.js` draws from the JSON slices, using a headless page in the phase-4 test. This catches slice-export bugs such as misaligned rows, rounding, or a wrong lower-is-better flag. No model is involved.
4. **Fan review.** Your usual testers ask 15–20 questions of their own on a hidden URL, without seeing the eval set. Every reading they think is wrong goes into the eval set. Real fans are the domain QA for this site, and their catches matter most.
5. **Launch bar** (proposed, yours to set):
   - ≥ 90% of items pass on all 3 runs, and ≥ 97% pass at least 2 of 3;
   - **100%** of the "should be `none`" group returns `none`, with no chart made up for an unanswerable question;
   - **0** rate-stat bar charts without a sample floor (from the model or the Worker);
   - **0** `stop_reason == "max_tokens"` at `max_tokens = 4000`;
   - validator parity 100%, rendered-top-5 match 100%.
6. **After launch:** log `{date, question, spec, repaired, validation_error, chart, cost}` with no IP, in Durable Object storage or Workers Analytics Engine. Once a week, read the failures and the `none`s and add the good ones to the eval set. The eval set grows from real traffic.

---

## 7. Phased plan

Estimates are focused working days.

| Phase | What | Effort | Done when |
|---|---|---|---|
| **0. Decide & measure** | Answer the open questions below. Run `count_tokens` on today's system prompt to replace the ~7.5K estimate. Set up the Console workspace, key and prepaid credits, and the Cloudflare account (all done by you). | 0.5 d | real token count; accounts exist; cap and model agreed |
| **1. Data export** | `site/ask_data.py`: per-column slices, row indexes, manifest (with labels, lower-is-better flags, floors), `prompt.json`, skill columns, the team and monthly files. Hooked into `build_awards.main()`. | 1.5 d | nightly build writes `ask/`; sizes match section 2 |
| **2. Eval harness + baseline** | `ask_eval.jsonl` from the question doc; runner with assertions; 3 runs on Opus 5.5 at medium in the notebook with the v1 chart subset; prompt fixes; re-run. | 1.5 d + ~$10–20 of API | baseline report; launch-bar gaps known |
| **3. Worker** | Validation port, `Budget` Durable Object (reserve/settle, per-visitor limits), repair loop, default floors, `wrangler dev` locally, parity fixtures green. | 2 d | parity 100%; curl tests hit every error path; no deploy yet |
| **4. Page** | `ask.html` + `ask.js`: input, six SVG renderers, spec line, error and `none` states, follow-ups, "questions left today", mobile. Rendered-top-5 check. | 2.5 d | every eval spec renders; looks like the site |
| **5. Soft launch** | Deploy the Worker, publish `ask.html` without a nav link, $1/day cap, fan review for about a week. | 0.5 d + 1 week | launch bar met; fans' catches fixed |
| **6. Launch** | Nav link, raise the cap, a short write-up on `method.html`. | 0.5 d | |
| **Later** | Monthly and team-heatmap charts; profiles/compare/similar (from precomputed profiles); spec chips editable without a new model call (change season or top N for free); Turnstile if bots show up; model or effort change if the eval supports it. | — | |

**Total about 9 working days to a soft launch, plus about $10–25 of API spend for evaluation**, before any public traffic.

---

## Decisions (2026-12-14)

1. Model: the eval decides. Launch config is Opus 5.5 at medium; low effort, Sonnet 5.5 and Haiku 5.5 are measured against it.
2. Budget: $3/day, prepaid credits with auto-reload off.
3. DNS is on Cloudflare, so the Worker can be routed on `nothingbutnumbers.net` (e.g. `/api/ask`). No workers.dev name is needed.
4. Logging questions and specs (no IPs) is approved, with a sentence on the page.
5. (Clarified, see below.)
6. "Best at X" ranks by the skills pages' points-added columns.
7. `ask/` stays in the Pages repo; move to R2 only if growth becomes a problem.

## Open questions (as first asked)

1. **Model:** launch on Opus 5.5 at medium (the notebook's setup) and let the eval decide whether low effort, Sonnet 5.5 or Haiku 5.5 is good enough? The cost difference is about 40×, so this is the biggest cost lever.
2. **Daily cap and credits:** is $3/day and a small prepaid balance with auto-reload off the right starting point? Should the soft launch be at $1/day?
3. **Where the Worker lives:** is `nothingbutnumbers.net`'s DNS on Cloudflare (then `nothingbutnumbers.net/api/ask` is possible), or do we use a brand-only `*.workers.dev` name?
4. **Logging:** OK to log questions and specs, without IPs, for the eval loop, with one sentence about it on the page?
5. **v1 scope:** are the six charts in section 3 enough for launch, or is one of the heatmaps or the player profile a must-have?
6. **Skill columns:** agree that "best at X" questions should rank by the skills pages' points-added measure, so Ask and the skills pages never disagree?
7. **Data hosting:** keep `ask/` in the Pages repo (about 0.6 MB of nightly churn) and move it to R2 only if the repo grows too fast?

## Follow-ups noticed (not done here)

- ~~`PlotAssistant._names` doesn't fold accents~~ Fixed 2026-12-14: names are compared accent-folded (`_fold`). Before, accented full names matched through difflib, but accented surnames on their own ("Jokić", "Dončić", "Şengün") failed. The JS port must use the same fold.
- ~~`_names` silently picks one when a surname matches several players~~ Fixed 2026-12-14: a partial name that matches several players in the pool ("Curry" across all seasons, "Mitchell" this season) raises a `SpecError` listing them, so the repair step picks a full name. A surname that's unique in the pool still resolves ("Curry" this season → Stephen Curry).
- No nickname map: "Steph" and "Wemby" fail validation. The model usually writes full names (the instructions ask it to), so this only bites when the model echoes a nickname.
- `ask_plot.py`'s `max_tokens=16000` is generous even for the notebook. The eval will show whether 4,000 is enough everywhere.
