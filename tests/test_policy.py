import unittest
import numpy as np
from src.policy import sweep, choose


class RoutingChecks(unittest.TestCase):
    """Check cutoff behaviour."""

    def test_ties(self):
        """A tied batch must stay together."""
        x = np.array([0, 1, 1])
        row, met = choose(sweep(x, np.ones(3), np.array([0, 1, 1])))
        self.assertTrue(met)
        self.assertAlmostEqual(row.coverage, 2 / 3)

    def test_fallback(self):
        """Report an unattainable target."""
        self.assertFalse(choose(sweep(np.zeros(3), np.ones(3), np.ones(3)))[1])
