# Setting up on a new Mac

If the laptop is lost, stolen or replaced. **The site stays up the whole time**: the pages are on GitHub Pages and Ask
runs on Cloudflare. What stops is the nightly update, so the site freezes on its last day until this is done.
Plan on an afternoon.

## What lives where

| Piece | Where | Lost with the laptop? |
|---|---|---|
| Code (models, pipeline, site builder, Ask Worker) | this repo on GitHub | No |
| The site's pages | the site repo on GitHub, served by GitHub Pages | No |
| Data (stats, award history, odds, frozen predictions, saved models) | the private backup repo, pushed every night by `backup_to_github()` | No: at most one day |
| Ask (the Worker, its budget, its log) | Cloudflare | No |
| The Anthropic API key | a Cloudflare Worker secret | No |
| Buttondown API key, Ask admin token | macOS keychain | Yes, but reissue them (below) |
| `cache/` (NBA API responses) | laptop only | Yes, rebuilt as needed |
| Work not yet committed | laptop only | Yes: commit as things go live |

The trained models don't need saving: the nightly run refits them from the code and the data.

## 1. Tools

1. Sign in to the Mac with your own account, and keep it plugged in and awake at night (the nightly runs at game time).
2. Xcode command line tools (gives `git` and the system Python 3.9 the pipeline uses):
   ```bash
   xcode-select --install
   ```
3. GitHub CLI, then sign in (a browser window opens; type nothing secret into a chat):
   ```bash
   brew install gh && gh auth login
   ```
   No Homebrew? Install it from brew.sh first.
4. Node (for the Ask Worker's `wrangler`): any current LTS from nodejs.org, or `brew install node`.

## 2. The three repos, side by side in your home folder

The code expects them as siblings: `~/nba_data_vis`, `~/nothing-but-numbers`, `~/nba-data-backup`.
```bash
cd ~ && gh repo clone <you>/nba-player-analytics nba_data_vis
gh repo clone <you>/nothing-but-numbers
gh repo clone <you>/nba-data-backup
```

## 3. Data back into place

```bash
cp -R ~/nba-data-backup/data/. ~/nba_data_vis/data/
```
The backup's README says which tables are only backed up monthly; the first update below refreshes them.

## 4. Python packages

```bash
cd ~/nba_data_vis && /usr/bin/python3 -m pip install --user -r requirements-pipeline.txt
```
Site code must stay Python 3.9-safe; run everything with `/usr/bin/python3`.

## 5. Keys

- **Buttondown** (newsletter drafts): make a new API key in Buttondown's settings, then
  ```bash
  security add-generic-password -s nothingbutnumbers-buttondown -a nbn -w
  ```
  (it asks for the key; never paste it into a file or a chat). Revoke the old key in Buttondown.
- **Ask admin token** (reading the Ask log, owner tests): make a new random token, store it the same way under
  `nothingbutnumbers-ask-admin`, and set it on the Worker with `npx wrangler secret put` (the name the Worker reads is in
  `worker/ask/src/index.js`). The old one stops working.
- **Anthropic key**: nothing to do, it's in Cloudflare. To replace it: `cd worker/ask && npx wrangler secret put ANTHROPIC_API_KEY`.
- **Cloudflare**: `cd worker/ask && npm install && npx wrangler login` (browser sign-in).

## 6. Check it works, by hand first

```bash
cd ~/nba_data_vis && /usr/bin/python3 pipeline/update_master.py --extras
/usr/bin/python3 site/build_awards.py --publish
```
The first takes a while (it refreshes the monthly tables). The second rebuilds every page and pushes the site.
If stats.nba.com doesn't answer, wait: don't hammer it.

## 7. The nightly job

The launchd file is in `launchd/`. Its paths name the old home folder: fix them if your username changed, then
```bash
cp launchd/com.nbadatavis.update-master.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.nbadatavis.update-master.plist
```
It checks every 15 minutes from 7pm and runs about an hour after the last game ends. The laptop must be open,
plugged in and logged in. Logs: `logs/update_master.log`.

## 8. Lock down the old laptop

From iCloud's Find My: mark it lost or erase it. Then revoke its GitHub sessions (GitHub, Settings, Sessions and SSH
keys), its `gh` token, and the old Buttondown key and Ask admin token (step 5).
