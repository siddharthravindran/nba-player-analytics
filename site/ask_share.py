"""Share links for Ask: one small page per question, so X/iMessage show a matching banner.

Each page carries its own preview tags (title = the question, image = a team or page card) and sends the
visitor straight on to /?ask=<question>, which opens Ask and asks it. Pages live in the site's q/ folder,
which the publish step leaves alone. Add a question to SHARES and run: python3 site/ask_share.py
"""
import html
import pathlib
import urllib.parse

SITE = pathlib.Path.home() / "nothing-but-numbers"
BASE = "https://nothingbutnumbers.net"
SHARES = {   # slug: (question, card image under /cards/)
    "knicks-playoffs": ("Are the Knicks still a playoff team?", "knicks.jpg"),
    "heat-contenders": ("Are the Heat contenders?", "heat.jpg"),
    "team-contracts": ("Which teams have the best contracts?", "team-contracts.jpg"),
    "best-players": ("Who were the best players of 2026?", "share-best-players.jpg"),
    "underpaid-defenders": ("Are defenders underpaid?", "share-defpay.jpg"),
    # same question under a new address: X keeps the first picture it saw for a link (Dec 25 post showed contracts.jpg)
    "team-value": ("Which teams have the best contracts?", "team-contracts.jpg"),
    # Dec 26: Ask builds and grades trades; a Warriors angle for the first post
    "warriors-giannis": ("Who should the Warriors trade for Giannis?", "warriors-trade.jpg"),
    # warriors-porzingis removed Dec 31 (user): Porzingis went to Washington in the Anthony Davis trade. Its page now
    # just forwards to the Warriors page, so the Dec 26 post's link doesn't break.
    # Dec 30: the Play Types post (every team's best play; Ask answers one team's too)
    "best-play-types": ("What is every team's best play type?", "ask-best-play-types.jpg"),
    "play-types": ("What is every team's best play type?", "ask-best-play-types.jpg"),   # Dec 30: X had cached best-play-types with the old banner
    # Dec 31: switching-bigs card; Ask has no player switch numbers, so this one opens the page (a team click shows its bigs)
    "switch-bigs": ("Who are the NBA's best switching bigs?", "share-switch-bigs.jpg", "/ball-screens.html"),
    "point-of-attack": ("Who are the NBA's best point-of-attack defenders?", "share-poa.jpg", "/ball-screens.html"),
    "pull-up-threes": ("Who are the NBA's best pull-up shooters from three?", "share-pull-up-threes.jpg", "/skills/pull-up.html",
                       "Every player's pull-up shooting this season. From Nothing But Numbers."),
    "undersold-defenders": ("Which defenders do our ratings undersell?", "share-undersold-defenders.jpg", "/players.html",
                            "Every player's offense and defense ratings. From Nothing But Numbers."),
    "derik-queen": ("Should the Pelicans start Derik Queen?", "share-derik-queen.jpg", "/players/derik-queen.html",
                    "Derik Queen's stats, ratings and contract. From Nothing But Numbers."),
    # Dec 31: Clutch Player of the Year card; opens the awards page on the clutch race
    "clutch": ("Who's the NBA's most clutch player?", "share-clutch.jpg", "/#clutch",
               "The Clutch Player of the Year race: clutch points, shooting and odds. From Nothing But Numbers."),
    # same page, new address: the 10:46 post went out before clutch.html had deployed, so X cached it with no banner
    "clutch-race": ("Who's the NBA's most clutch player?", "share-clutch.jpg", "/#clutch",
                    "The Clutch Player of the Year race: clutch points, shooting and odds. From Nothing But Numbers."),
}
DESC = "Ask Nothing But Numbers. Answers from the site's models, in plain English."
PAGE_DESC = "Every team's ball-screen coverage, and its bigs. From Nothing But Numbers."


def page(slug, question, card, dest=None, page_desc=PAGE_DESC):
    """dest: a site page to open instead of asking Ask (for numbers Ask doesn't have); page_desc: its preview text."""
    q, url = html.escape(question), f"{BASE}/q/{slug}.html"
    go = dest or "/?ask=" + urllib.parse.quote_plus(question.rstrip("?"))
    desc = page_desc if dest else DESC
    img = f"{BASE}/cards/{card}"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{q} · Nothing But Numbers</title>
<meta name="robots" content="noindex">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta property="og:type" content="website"><meta property="og:site_name" content="Nothing But Numbers">
<meta property="og:title" content="{q}"><meta property="og:description" content="{desc}">
<meta property="og:url" content="{url}"><meta property="og:image" content="{img}">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{q}">
<meta name="twitter:description" content="{desc}"><meta name="twitter:image" content="{img}">
<meta http-equiv="refresh" content="0; url={go}">
<script>location.replace({go!r});</script>
</head><body><p><a href="{go}">{q}</a></p></body></html>
"""


if __name__ == "__main__":
    (SITE / "q").mkdir(exist_ok=True)
    for slug, (question, card, *dest) in SHARES.items():
        assert (SITE / "cards" / card).exists(), card
        (SITE / "q" / f"{slug}.html").write_text(page(slug, question, card, *dest))
        print(f"{BASE}/q/{slug}.html")
