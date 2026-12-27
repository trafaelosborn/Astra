"""Capture prospective 'New Music Drops' singles. Never backdate an RSS item."""

import hashlib
import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from urllib.request import Request, urlopen

from lxml import etree, html

from .prerelease import artist_keys, release_id, title_key

BASE = "https://www.shatterthestandards.com"
URL = BASE + "/feed"
BODY = "{http://purl.org/rss/1.0/modules/content/}encoded"
MONTHS = (
    "January February March April May June July August September October November December".split()
)


class PreviewError(RuntimeError):
    """Cannot verify this public preview feed."""


def _date(item):
    title = item.findtext("title", "").strip()
    m = re.fullmatch(r"New Music Drops: ([A-Za-z]+) ([0-9]{1,2}), ([0-9]{4})", title)
    if not m:
        return None
    month, day, year = m.groups()
    target = datetime(int(year), MONTHS.index(month) + 1, int(day), tzinfo=UTC)
    canonical = BASE + f"/p/new-music-drops-{month.lower()}-{target.day}-{year}"
    if item.findtext("link") != canonical or target.weekday() != 4:
        raise PreviewError("Weekly release date and canonical article must agree")
    return target


def _singles(body, target):
    content = html.fragment_fromstring(body, create_parent="div")
    # The weekly issue may include a dated attachment. Reject disagreements.
    for md, dd, yy in re.findall(
        r"NMD\s*\((\d{1,2})[.](\d{1,2})[.](\d{2,4})\)", content.text_content()
    ):
        if (int(md), int(dd), int(yy)) not in [
            (target.month, target.day, target.year),
            (target.month, target.day, target.year % 100),
        ]:
            raise PreviewError("Conflicting attachment date")
    lists = content.xpath(
        "./*[self::h2 or self::h3][normalize-space(.)='Singles / Maxi-Singles']"
        "/following-sibling::*[1][self::ul]"
    )
    if len(lists) != 1:
        raise PreviewError("Unrecognized singles section")
    for item in lists[0].findall("li"):
        line = " ".join(item.text_content().split())
        if line.endswith("*") or " / " in line or "(maxi-single)" in line.lower():
            continue
        if ": " not in line or item.xpath(".//del|.//s|.//br|.//li"):
            continue
        artist, title = line.split(": ", 1)
        if artist_keys(artist) and title_key(title):
            yield artist, title


def parse(body, received_at):
    """Only the bytes actually received before UTC target midnight establish known_at."""
    if received_at.tzinfo is None:
        raise PreviewError("Expected an aware receipt time")
    now = received_at.astimezone(UTC)
    root = etree.fromstring(body, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    items = root.findall("channel/item")
    if root.tag != "rss" or not items or root.getroottree().docinfo.doctype:
        raise PreviewError("Expected a nonempty RSS channel without a DTD")
    source_hash = hashlib.sha256(body).hexdigest()
    rows = {}
    for item in items:
        target = _date(item)
        if target is None or not now < target <= now + timedelta(days=7):
            continue
        pub = parsedate_to_datetime(item.findtext("pubDate", ""))
        if not pub.tzinfo or not target - timedelta(days=7) <= pub <= now:
            raise PreviewError("Invalid preview publication time")
        for artist, title in _singles(item.findtext(BODY, ""), target):
            key = release_id(artist, title)
            row = dict(
                target=target.date().isoformat(),
                candidate_id=key,
                kind="single",
                position=1,
                artist=artist,
                title=title,
                album_artist=None,
                album_id=None,
                known_at=now.isoformat(),
                published_at=pub.astimezone(UTC).isoformat(),
                source_url=item.findtext("link"),
                feed_sha256=source_hash,
            )
            if key in rows and rows[key] != row:
                raise PreviewError("Conflicting preview identities")
            rows[key] = row
    return list(rows.values())


def fetch():
    """Read the public RSS feed. Return [] if no prospective weekly issue is available."""
    req = Request(URL, headers={"User-Agent": "Astra-Paper/1", "Cache-Control": "no-cache"})
    try:
        with urlopen(req, timeout=12) as response:
            body = response.read(3_000_001)
            now = datetime.now(UTC)
            server = parsedate_to_datetime(response.headers["Date"])
            if (
                response.geturl() != URL
                or len(body) > 3_000_000
                or response.status != 200
                or not server.tzinfo
                or abs((now - server).total_seconds()) > 300
            ):
                raise PreviewError("Unexpected or stale RSS response")
        return parse(body, max(now, server))
    except (
        HTTPException,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        etree.LxmlError,
    ) as exc:
        raise PreviewError(f"Cannot verify weekly singles: {exc}") from exc
