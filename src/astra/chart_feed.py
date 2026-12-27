"""Read one public US Spotify daily Top 200 from Kworb with capture provenance."""

import hashlib
import re
from datetime import UTC, date, datetime
from urllib.request import Request, urlopen

import pandas as pd

from .data import normalize_chart

URL = "https://kworb.net/spotify/country/us_daily.html"
MAX_BYTES = 2_000_000


def parse(payload: bytes):
    """Validate identities, ranks and volumes before adopting the archive's composite IDs."""
    from lxml import html

    page = html.fromstring(payload.decode("utf-8"), parser=html.HTMLParser(no_network=True))
    titles = page.xpath('//span[@class="pagetitle"]')
    title = titles[0].text_content().strip() if len(titles) == 1 else ""
    match = re.match(r"Spotify Daily Chart - United States - (\d{4}/\d{2}/\d{2})(?:\s*\||$)", title)
    if not match:
        raise ValueError("Missing or ambiguous US daily chart date")
    day = date.fromisoformat(match[1].replace("/", "-"))
    tables = page.xpath('//table[@id="spotifydaily"]')
    if len(tables) != 1:
        raise ValueError("Expected one Spotify daily chart")
    header = [h.text_content().strip() for h in tables[0].xpath("./thead/tr/th")]
    if len(header) < 7 or (header[0], header[2], header[6]) != (
        "Pos",
        "Artist and Title",
        "Streams",
    ):
        raise ValueError("Unexpected chart columns")
    rows, seen = [], set()
    for rank, tr in enumerate(tables[0].xpath("./tbody/tr"), 1):
        cells = tr.xpath("./td")
        if len(cells) < 7 or cells[0].text_content().strip() != str(rank):
            raise ValueError("Invalid or missing chart rank")
        tracks, artists = [], []
        for link in cells[2].xpath(".//a"):
            item = re.search(r"/(track|artist)/([a-zA-Z0-9]{22})\.html$", link.get("href", ""))
            label = link.text_content().strip()
            if not item or not label:
                raise ValueError("Invalid artist or track link")
            if item[1] == "track":
                tracks.append((item[2], label))
            else:
                artists.append(label)
        if len(tracks) != 1 or not artists or tracks[0][0] in seen:
            raise ValueError("Missing artist or duplicate track")
        seen.add(tracks[0][0])
        stream_text = cells[6].text_content().strip()
        if not re.fullmatch(r"(?:[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)", stream_text):
            raise ValueError("Invalid stream count")
        streams = int(stream_text.replace(",", ""))
        if rows and streams > rows[-1]["streams"]:
            raise ValueError("Stream count inconsistent with rank")
        rows.append(
            dict(
                date=day.isoformat(),
                rank=rank,
                track_name=tracks[0][1],
                artist_names=", ".join(artists),
                streams=streams,
            )
        )
    if len(rows) != 200:
        raise ValueError("Expected all 200 chart positions")
    return normalize_chart(pd.DataFrame(rows))


def fetch(*, timeout=20):
    """Fetch the public page once. Freshness vs. a forecast origin is checked by the caller."""
    request = Request(
        URL, headers={"User-Agent": "Astra/1.0 chart research", "Cache-Control": "no-cache"}
    )
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200 or response.geturl() != URL:
            raise ValueError("Unexpected chart source response")
        payload = response.read(MAX_BYTES + 1)
    captured = datetime.now(UTC)
    if len(payload) > MAX_BYTES:
        raise ValueError("Oversize chart response")
    chart = parse(payload)
    day = chart.date.iat[0].date()
    if day > captured.date():
        raise ValueError("Chart date in future")
    return chart, dict(
        date=day.isoformat(),
        captured_at=captured.isoformat(),
        url=URL,
        sha256=hashlib.sha256(payload).hexdigest(),
    )
