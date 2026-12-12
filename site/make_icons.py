"""The placeholder site icon until a designed logo replaces it: "NBN" in the site's font on its dark background.

    /usr/bin/python3 site/make_icons.py      # writes site/icons/; build_awards copies them into the site
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
BG, INK, ACCENT = (12, 13, 16), (238, 240, 243), (110, 168, 255)


def icon(size, rounded=True):
    k = 8                                              # drawn large, scaled down: crisp edges
    S = size * k
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22) if rounded else 0, fill=BG)
    text = "NBN"
    small = size <= 24                                 # at tab size: bigger letters, no underline
    f = ImageFont.truetype(str(HERE / "fonts" / "Inter-Bold.ttf"), int(S * (0.50 if small else 0.40)))
    w = d.textlength(text, font=f)
    while w > S * (0.90 if small else 0.80):
        f = ImageFont.truetype(str(HERE / "fonts" / "Inter-Bold.ttf"), f.size - 4)
        w = d.textlength(text, font=f)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    x, y = (S - (r - l)) / 2 - l, (S - (b - t)) / 2 - t - (0 if small else S * 0.04)
    d.text((x, y), text, font=f, fill=INK)
    if small:
        return img.resize((size, size), Image.LANCZOS)
    bar_w, bar_h = (r - l) * 0.55, max(S * 0.045, k * 1.2)
    by = y + b + S * 0.07
    d.rounded_rectangle([(S - bar_w) / 2, by, (S + bar_w) / 2, by + bar_h], radius=bar_h / 2, fill=ACCENT)
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    out = HERE / "icons"
    out.mkdir(exist_ok=True)
    icon(180, rounded=False).convert("RGB").save(out / "apple-touch-icon.png")    # iOS rounds the corners itself
    icon(192).save(out / "icon-192.png")
    icon(512).save(out / "icon-512.png")
    icon(32).save(out / "favicon-32.png")
    icon(48).save(out / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)], append_images=[icon(16), icon(32)])
    print("wrote", sorted(p.name for p in out.iterdir()))
