"""Independent checks of comparison direction, block pairing and boundaries."""

import unittest

import numpy as np
from analyze import paired_bound


class AnalysisTests(unittest.TestCase):
    def test_sign_and_equal_predictions(self):
        zero, one = np.zeros(5000), np.ones(5000)
        self.assertEqual(paired_bound(zero, zero), {"loss_pp": 0.0, "upper95_pp": 0.0})
        self.assertEqual(paired_bound(one, zero), {"loss_pp": 100.0, "upper95_pp": 100.0})
        self.assertEqual(paired_bound(zero, one), {"loss_pp": -100.0, "upper95_pp": -100.0})

    def test_block_dependence_and_determinism(self):
        # One whole block differs. Independent-example resampling would give a
        # much narrower bound; retaining the paired block is essential here.
        reference = np.zeros(5000)
        reference[:500] = 1
        value = paired_bound(reference, np.zeros(5000))
        self.assertAlmostEqual(value["loss_pp"], 10.0)
        self.assertGreaterEqual(value["upper95_pp"], 20.0)
        self.assertEqual(value, paired_bound(reference, np.zeros(5000)))

    def test_reject_wrong_window(self):
        with self.assertRaises(ValueError):
            paired_bound(np.zeros(1000), np.zeros(1000))


if __name__ == "__main__":
    unittest.main()
