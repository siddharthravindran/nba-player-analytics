"""Share cards: the 1200x630 picture a link shows when it's posted (og:image), one per page.

A page asks for its card through build_awards.share_meta(..., card=spec); the build renders every card asked for
into cards/ in the site repo. spec: dict(eyebrow, head, tiles=[(label, value, color or None)], colors=(c1, c2)).

To keep the site repo from growing by hundreds of pictures a night, a card is redrawn only when what it says has
changed, and a player's card at most once a week (FRESH_DAYS) unless its headline or a number on it moved a lot (_moved); its date line says which night it counts. The image address carries
a hash of what's drawn, so sites that cache link previews fetch the new one.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).parent / "fonts"
W, H, PAD = 1200, 630, 72
BG, INK, MUTED, DIM, LINE = "#0C0D10", "#EEF0F3", "#A3A8B2", "#969CA7", "#23262D"
FRESH_DAYS = 7


def _font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


LAYOUT = 2       # bump when the drawing changes, so every card is redrawn once


def render(spec, path, site="nothingbutnumbers.net", day=""):
    img = Image.new("RGB", (W, H), BG)
    c1, c2 = spec.get("colors") or ("#6EA8FF", "#6EA8FF")
    # a soft glow in the team's (or race's) colors, as the pages have
    k = 10                                           # drawn small and blurred, then scaled up: fast and smooth
    glow = Image.new("RGB", (W // k, H // k), BG)
    gd = ImageDraw.Draw(glow)
    for (cx, cy, col) in ((330, 250, c1), (840, 210, c2)):
        r, g, b = _rgb(col)
        gd.ellipse([(cx - 380) / k, (cy - 210) / k, (cx + 380) / k, (cy + 210) / k],
                   fill=tuple(int(12 + (v - 12) * 0.22) for v in (r, g, b)))
    img = glow.filter(ImageFilter.GaussianBlur(11)).resize((W, H), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W // 2, 10], fill=c1)
    d.rectangle([W // 2, 0, W, 10], fill=c2)

    d.text((PAD, 56), "Nothing But Numbers", font=_font("Inter-Bold.ttf", 26), fill=INK)
    if spec.get("eyebrow"):
        eb = spec["eyebrow"].upper()
        f = _font("Inter-SemiBold.ttf", 22)
        d.text((W - PAD - d.textlength(eb, font=f), 60), eb, font=f, fill=DIM)

    tiles = spec.get("tiles") or []
    bottom = H - 70 - (150 if tiles else 0)
    for size in (76, 68, 60, 54, 48):                  # the biggest headline that fits in three lines
        f = _font("Inter-Bold.ttf", size)
        lines = _wrap(d, spec["head"], f, W - 2 * PAD)
        if len(lines) <= 3 and 130 + len(lines) * size * 1.12 <= bottom:
            break
    y = 130
    for ln in lines[:3]:
        d.text((PAD, y), ln, font=f, fill=INK)
        y += int(size * 1.12)

    if tiles:
        n = min(len(tiles), 4)
        tw = (W - 2 * PAD - 24 * (n - 1)) / n
        ty = H - 70 - 130
        for i, (label, value, col) in enumerate(tiles[:4]):
            x = PAD + i * (tw + 24)
            d.rounded_rectangle([x, ty, x + tw, ty + 118], radius=12, fill="#15171C", outline=LINE, width=2)
            lf = _font("Inter-Regular.ttf", 22)
            while d.textlength(label, font=lf) > tw - 44 and lf.size > 15:
                lf = _font("Inter-Regular.ttf", lf.size - 1)
            d.text((x + 22, ty + 18), label, font=lf, fill=MUTED)
            vf = _font("JetBrainsMono-Bold.ttf", 44)
            while d.textlength(value, font=vf) > tw - 44 and vf.size > 20:
                vf = _font("JetBrainsMono-Bold.ttf", vf.size - 2)
            d.text((x + 22, ty + 54), value, font=vf, fill=col or INK)

    # bottom-right only: X lays the page title over the card's bottom-left corner
    f = _font("Inter-Regular.ttf", 22)
    x = W - PAD
    if day:
        x -= d.textlength(day, font=f)
        d.text((x, H - 50), day, font=f, fill=DIM)
        x -= d.textlength("  ·  ", font=f)
        d.text((x, H - 50), "  ·  ", font=f, fill=DIM)
    d.text((x - d.textlength(site, font=f), H - 50), site, font=f, fill=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=80, optimize=True, progressive=True)


_NUM = re.compile(r"[-+\u2212]?\$?\d+(?:\.\d+)?")
MOVE_PTS = 5                     # a percentage or other number on the card moved this much: redraw before the week is up
MOVE_MONEY, MOVE_MONEY_REL = 10, 0.15   # dollar values ($M): at least $10M and 15%


def _num(t):
    """[value, is money]"""
    return [float(t.replace("$", "").replace("\u2212", "-")), "$" in t]


def _nums(spec):
    """The numbers a card shows, headline first, then each tile's value."""
    return [_num(m) for m in _NUM.findall(" ".join([spec["head"]] + [str(t[1]) for t in spec.get("tiles", [])]))]


def _due(name, age, today):
    """A player's weekly card is due on its own day of the week (from its name), so ~1/7 redraw each night instead of all
    at once (Dec 28: 379 cards drawn together on Dec 20 all came due the same night). Never older than FRESH_DAYS + 1."""
    slot = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % FRESH_DAYS
    return age > FRESH_DAYS or (age >= 1 and today.toordinal() % FRESH_DAYS == slot)


def _moved(old, spec):
    """A player's card is out of date before its week is up when its headline says something different (not just a
    new number), or a number on it moved a lot: All-NBA 85% -> 79%, or a contract value $40M -> $55M, but not
    4.2 -> 4.9 wins added (Dec 27: Cooper Flagg's card still said Dec 20 during a 41-and-15 week)."""
    gist = lambda head: _NUM.sub("#", head)
    if gist(old.get("head", "")) != gist(spec["head"]):
        return True
    was, now = old.get("nums"), _nums(spec)
    if was is None:                       # cards drawn before Dec 27 saved only the headline
        was, now = [_num(m) for m in _NUM.findall(old.get("head", ""))], [_num(m) for m in _NUM.findall(spec["head"])]
    if len(was) != len(now):
        return True
    for (x, money), (y, _) in zip(was, now):
        if abs(x - y) >= (max(MOVE_MONEY, MOVE_MONEY_REL * abs(x)) if money else MOVE_PTS):
            return True
    return False


class Cards:
    """The cards one build asks for. url() decides each card's address (and whether it's redrawn); write() draws them."""

    def __init__(self, site_dir, today):
        self.dir = Path(site_dir) / "cards"
        self.index_path = self.dir / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}
        self.today = today
        self.todo = {}

    def url(self, name, spec, weekly=False):
        """name: the card's file name without .jpg. weekly: a player's card, redrawn at most every FRESH_DAYS days
        ."""
        h = hashlib.sha1(json.dumps([LAYOUT, spec], sort_keys=True).encode()).hexdigest()[:10]
        old = self.index.get(name)
        keep = old is not None and (old["hash"] == h or (weekly and old.get("layout") == LAYOUT and not _moved(old, spec)
                                                         and not _due(name, (self.today - pd.Timestamp(old["day"])).days, self.today)))
        if keep and (self.dir / f"{name}.jpg").exists():
            return f"cards/{name}.jpg?v={old['hash']}"
        self.todo[name] = (spec, h)
        return f"cards/{name}.jpg?v={h}"

    def write(self, day_label):
        for name, (spec, h) in self.todo.items():
            render(spec, self.dir / f"{name}.jpg", day=day_label)
            self.index[name] = {"hash": h, "head": spec["head"], "day": f"{self.today:%Y-%m-%d}", "layout": LAYOUT, "nums": _nums(spec)}
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(self.index, indent=0, sort_keys=True))
        return len(self.todo)
