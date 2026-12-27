"""Preview admission relies on retrieval evidence, never an RSS dateline alone."""

import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pandas as pd

from astra import preview_feed as feed
from astra.frozen import _catalog

NOW = datetime(2026, 12, 17, 23, 45, tzinfo=UTC)
RSS = b"""<rss xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel>
<item><title>New Music Drops: December 18, 2026</title>
<link>https://www.shatterthestandards.com/p/new-music-drops-december-18-2026</link>
<pubDate>Thu, 17 Dec 2026 23:00:00 GMT</pubDate><content:encoded><![CDATA[
<div>NMD (12.18.26)</div>
<h2>Albums / Deluxe / EPs</h2><ul><li>A Band: Weekend</li></ul>
<h2>Singles / Maxi-Singles</h2><ul>
<li><p><strong>A Band:</strong> Single</p></li><li>A Band: Single</li>
<li>A Band: Cancelled*</li><li>A Band: Side A / Side B</li><li><del>DJ: Withdrawn</del></li>
</ul>
]]></content:encoded></item></channel></rss>"""


class PreviewFeedTests(unittest.TestCase):
    def test_frozen_catalog_and_receipt_time(self):
        rows = feed.parse(RSS, NOW)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Single")
        self.assertEqual(rows[0]["known_at"], NOW.isoformat())
        self.assertEqual(rows[0]["target"], "2026-12-18")
        self.assertEqual(rows[0]["published_at"], "2026-12-17T23:00:00+00:00")
        day = _catalog(pd.DataFrame(rows), pd.Timestamp("2026-12-17"))
        self.assertEqual(day.kind.item(), "single")
        self.assertEqual(day.artist.item(), "A Band")

    def test_no_backdating_or_speculative_admissions(self):
        self.assertEqual(feed.parse(RSS, NOW + timedelta(minutes=15)), [])
        self.assertEqual(feed.parse(RSS, NOW - timedelta(days=10)), [])
        with self.assertRaises(feed.PreviewError):
            feed.parse(RSS, NOW - timedelta(hours=1))
        with self.assertRaises(feed.PreviewError):
            feed.parse(RSS, NOW.replace(tzinfo=None))

    def test_conflicting_dates_and_unknown_structure_fail_closed(self):
        for old, new in [
            (b"december-18", b"december-25"),
            (b"12.18.26", b"12.17.26"),
            (b"Singles / Maxi-Singles", b"Maybe next week"),
            (b"A Band: Single", b"A Band: Single (feat. Guest)"),
        ]:
            with self.subTest(old=old), self.assertRaises(feed.PreviewError):
                feed.parse(RSS.replace(old, new), NOW)

    @patch("astra.preview_feed.urlopen", side_effect=OSError("offline"))
    def test_fetch_error_is_distinct_from_empty_week(self, get):
        with self.assertRaises(feed.PreviewError):
            feed.fetch()
        self.assertEqual(get.call_args.args[0].get_method(), "GET")
