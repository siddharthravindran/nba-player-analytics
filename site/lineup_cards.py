"""The Lineups sections on the team and player pages, drawn from the same table as lineups.html (lineups_page.table)."""
COLS = "minmax(0, 1fr) 40px 52px 70px"


_SHORT = {}


def _last(B, n):
    """His surname, with more when another player in the lineups shares it (as on lineups.html)."""
    s = B.show(n)
    return _SHORT.get(B.ACCENTS.get(s, s)) or B.last_name(B.ACCENTS.get(s, s))


def _learn(B, x):
    if not _SHORT:
        import lineups_page as LU
        names = {B.show(n) for l in x["PLAYERS"] for n in l}
        _SHORT.update(LU.short_names([B.ACCENTS.get(n, n) for n in names], B))


def _rows(B, t, skip=None):
    out = ""
    for r in t.itertuples():
        who = [n for n in r.PLAYERS if n != skip]
        if len(who) <= 2:
            names = " · ".join(B.plink(n) for n in who)
        else:
            names = " · ".join(B.e(_last(B, n)) for n in who)
        out += (f'<div role="row" class="trow body" style="grid-template-columns: {COLS}"><span role="cell" class="who" style="white-space: normal">{names}</span>'
                f'<span role="cell" class="num r" style="color: {B.MUTED}">{r.MIN:.0f}</span><span role="cell" class="num r" style="color: {B.MUTED}">{B.signed(r.NET_RATING)}</span>'
                f'<span role="cell" class="num r" style="font-weight: 600">{B.signed(r.ADJ)}</span></div>')
    return out


def _table(B, title, t, skip=None):
    head = (f'<div role="row" class="trow thead" style="grid-template-columns: {COLS}"><span role="columnheader">{B.e(title)}</span>'
            + "".join(f'<span role="columnheader" class="r">{h}</span>' for h in ("Min", "Net", "Adjusted")) + "</div>")
    return f'<div role="table" class="tbl" style="max-width: 640px" aria-label="{B.e(title)}">{head}{_rows(B, t, skip)}</div>'


NOTE = ("Net: points per 100 possessions the team outscores opponents by with them on the floor. Adjusted: our best guess from here, "
        "since net rating in this few minutes is mostly luck")


def team_card(B, x, t):
    """The team's most-used fives and its best pairs and trios. The bar is the table's own (a third of the Lineups page's), so
    someone who has missed time still shows up; the adjusted rating already discounts the small samples."""
    _learn(B, x)
    x = x[x["TEAM"] == t]
    parts = [("Most-used 5-man lineups", x[x["N"] == 5].sort_values("MIN", ascending=False).head(3)),
             ("Best pairs", x[x["N"] == 2].head(4)), ("Best trios", x[x["N"] == 3].head(3))]
    body = "".join(_table(B, h, g) for h, g in parts if len(g))
    if not body:
        return ""
    return (f'<section class="card" style="gap: 18px">{B.section_head("Lineups", NOTE)}{body}'
            f'<p class="foot"><a href="lineups.html?team={t}" style="text-decoration: underline">Every {B.e(B.team_name(t))} group, best and worst</a>.</p></section>')


def player_card(B, x, name, t):
    """Him with each teammate he's played enough beside, and the fives he's in."""
    _learn(B, x)
    mine = x[(x["TEAM"] == t) & x["PLAYERS"].map(lambda l: name in l)]
    pairs = mine[mine["N"] == 2]
    five = mine[mine["N"] == 5].sort_values("MIN", ascending=False).head(2)
    parts = []
    if len(pairs):
        title = f"{B.last_name(B.show(name))} with" + (", best six" if len(pairs) > 6 else "")
        parts.append(_table(B, title, pairs.head(6), skip=name))
    if len(five):
        parts.append(_table(B, "His most-used 5-man lineups", five))
    if not parts:
        return ""
    return (f'<section class="card" style="gap: 18px">{B.section_head("Lineups", NOTE)}{"".join(parts)}'
            f'<p class="foot"><a href="lineups.html?team={t}" style="text-decoration: underline">Every {B.e(B.team_name(t))} group</a>.</p></section>')
