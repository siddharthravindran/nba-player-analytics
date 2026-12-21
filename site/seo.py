"""sitemap.xml and robots.txt for search engines. Built by build_awards.main() after every page is written.

sitemap.xml lists every page on the site, so a search engine finds all of them (431 player pages, the team pages, the
skill pages) without having to follow links to each one. robots.txt says the whole site may be crawled and where the
sitemap is. No <lastmod>: the nightly build rewrites every page, so a date would always say "today" and search
engines learn to ignore a sitemap whose dates mean nothing.
"""
from pathlib import Path
from xml.sax.saxutils import escape

SITE_URL = "https://nothingbutnumbers.net"
FILES = ("sitemap.xml", "robots.txt")


def urls(site_dir):
    """Every .html page under the site folder, as a public URL; index.html is the site root."""
    site_dir = Path(site_dir)
    out = []
    for page in sorted(site_dir.rglob("*.html")):
        if 'name="robots" content="noindex' in page.read_text(errors="ignore").split("</head>")[0]:
            continue
        rel = page.relative_to(site_dir)
        if rel.parts[0].startswith("."):                         # .git and the like
            continue
        out.append(f"{SITE_URL}/" if rel.as_posix() == "index.html" else f"{SITE_URL}/{rel.as_posix()}")
    return out


def write(site_dir):
    """Write both files at the site's root; returns how many pages the sitemap lists."""
    site_dir = Path(site_dir)
    pages = urls(site_dir)
    body = "\n".join(f"  <url><loc>{escape(u)}</loc></url>" for u in pages)
    (site_dir / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                          '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                          f"{body}\n</urlset>\n")
    (site_dir / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}/sitemap.xml\n")
    return len(pages)
