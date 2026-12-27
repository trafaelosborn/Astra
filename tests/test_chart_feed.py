import hashlib
import json
import unittest
from datetime import datetime
from importlib.util import find_spec
from unittest.mock import patch

from astra import chart_feed


def snapshot():
    start = """<span class="pagetitle">Spotify Daily Chart - United States - 2025/08/17 | Totals</span>
        <table id="spotifydaily"><thead><tr><th>Pos</th><th>P+</th><th>Artist and Title</th>
        <th>Days</th><th>Pk</th><th>(x?)</th><th>Streams</th><th>Streams+</th></tr></thead><tbody>"""
    rows = "".join(
        f"""<tr><td>{i}</td><td>=</td><td>
        <a href="../artist/{3:022}.html">Singer &amp; Co.</a> -
        <a href="../track/{i:022}.html">Café {i}</a>
        <a href="../artist/{4:022}.html">Guest</a>
        </td><td>42</td><td>3</td><td></td><td>{10101 - i:,}</td><td>+8,888</td></tr>"""
        for i in range(1, 201)
    )
    return (start + rows + "</tbody></table>").encode()


@unittest.skipUnless(find_spec("lxml"), "Optional live parser dependency")
class ChartFeedTests(unittest.TestCase):
    @patch("astra.chart_feed.urlopen")
    def test_fetch_validates_and_fingerprints_original_bytes(self, opener):
        payload = snapshot()
        response = opener.return_value.__enter__.return_value
        response.status = 200
        response.geturl.return_value = chart_feed.URL
        response.read.return_value = payload
        raw, meta = chart_feed.fetch()
        self.assertEqual(len(raw), 200)
        self.assertEqual(meta["date"], "2025-08-17")
        self.assertEqual(meta["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(meta["url"], chart_feed.URL)
        self.assertIsNotNone(datetime.fromisoformat(meta["captured_at"]).tzinfo)
        json.dumps(meta)
        first = raw[raw["rank"].eq(1)].iloc[0]
        self.assertEqual(first.streams, 10100)
        self.assertEqual(first.track_id, 'name:["Café 1", "Singer & Co., Guest"]')

    def test_bad_snapshots_rejected(self):
        payload = snapshot()
        for old, new in [
            (b"United States", b"Canada"),
            (b"08/17", b"02/31"),
            (b"<th>Streams</th>", b"<th>7Day</th>"),
            (b"<td>200</td>", b"<td>199</td>"),
            (b"track/0000000000000000000002", b"track/0000000000000000000001"),
            ("Café 2</a>".encode(), "Café 1</a>".encode()),
            (b"10,099", b"10,10"),
            (b"10,099", b"0"),
            (b"10,099", b"20,000"),
        ]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                chart_feed.parse(payload.replace(old, new, 1))
        with self.assertRaisesRegex(ValueError, "all 200"):
            chart_feed.parse(payload.split(b"<tr><td>200</td>")[0])
