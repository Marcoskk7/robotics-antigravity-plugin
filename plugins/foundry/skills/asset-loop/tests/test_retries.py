import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from asset_loop import research


class RetryTests(unittest.TestCase):
    def test_cache_and_backoff(self):
        busy = b'{"error":{"info":"Search is currently too busy"}}'
        with TemporaryDirectory() as d, patch.object(research.time, "sleep") as sleep, \
                patch.object(research, "fetch", side_effect=[busy, busy, b'{"query":{}}']) as fetch:
            for target in ("a", "b"):
                research.collect(["pan"], Path(d) / target)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    def test_rate_limit(self):
        err = HTTPError(research.API, 429, "busy", {}, None)
        with patch.object(research.time, "sleep") as sleep, \
                patch.object(research.urllib.request, "urlopen", side_effect=err):
            with self.assertRaises(HTTPError):
                research.fetch(research.API)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2, 4, 8])
