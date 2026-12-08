import unittest

import numpy as np
from analyze import bound, windows


class AnalysisTests(unittest.TestCase):
    def test_direction(self):
        a = np.ones(2000)
        b = np.zeros(2000)
        self.assertEqual(bound(a, b, 200), {"loss_pp": 100.0, "upper95_pp": 100.0})
        self.assertEqual(bound(b, a, 200), {"loss_pp": -100.0, "upper95_pp": -100.0})
        self.assertEqual(bound(a, a, 200), {"loss_pp": 0.0, "upper95_pp": 0.0})

    def test_block_pairing(self):
        a = np.zeros(5000)
        a[:500] = 1
        result = bound(a, np.zeros(5000))
        self.assertEqual(result["loss_pp"], 10.0)
        self.assertGreaterEqual(result["upper95_pp"], 20.0)
        self.assertEqual(result, bound(a, np.zeros(5000)))

    def test_windows(self):
        self.assertEqual(windows(2)["first2000"], slice(60000, 62000))
        self.assertEqual(windows(1)["last5000"], slice(55000, 60000))
        with self.assertRaises(ValueError):
            bound(np.zeros(501), np.zeros(501))


if __name__ == "__main__":
    unittest.main()
