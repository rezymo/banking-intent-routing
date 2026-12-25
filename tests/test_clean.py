import unittest
import pandas as pd
from src.common import normalise, clean


class TextChecks(unittest.TestCase):
    """Guard against repeated text and contact leakage."""

    def test_links(self):
        """Retain meaningful numbers."""
        self.assertEqual(normalise(" Card 2 a@b.com https://site.org"), "card 2")

    def test_boundary(self):
        """Filter text appearing in an earlier split."""
        frame = pd.DataFrame(
            {"text": ["ONE", "Two", "two", " "], "label": [1, 2, 2, 3]}
        )
        self.assertEqual(clean(frame, ["one"]).text.tolist(), ["two"])
