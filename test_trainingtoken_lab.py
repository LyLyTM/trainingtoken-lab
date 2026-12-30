import unittest
from fractions import Fraction as F

import trainingtoken_lab as L


class TestTrainingToken(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(L.checkpoint_text_pairs(), 162740)

    def test_size_ratio(self):
        self.assertEqual(L.size_ratio(), F(6000, 7))
        self.assertAlmostEqual(float(L.size_ratio()), 857.1429, places=4)

    def test_early_band(self):
        self.assertEqual(L.UNCOND_EARLY_HI - L.UNCOND_EARLY_LO, F(14, 100))
        self.assertAlmostEqual(
            float(L.UNCOND_EARLY_HI / L.UNCOND_EARLY_LO), 1.35, places=4)

    def test_contextual_early(self):
        self.assertEqual(L.contextual_share(L.UNCOND_EARLY_HI), F(46, 100))
        self.assertEqual(L.contextual_share(L.UNCOND_EARLY_LO), F(60, 100))

    def test_late_fraction(self):
        self.assertEqual(F(L.LATE_OK, L.LATE_RUNS), F(13, 15))
        self.assertEqual(L.late_exception_fraction(), F(2, 15))

    def test_drop_factor(self):
        self.assertAlmostEqual(
            float(L.share_drop_factor(L.UNCOND_EARLY_LO)), 13.3333, places=4)
        self.assertEqual(L.share_drop_factor(L.UNCOND_EARLY_HI), 18)

    def test_sign_share_toy(self):
        # Tổng giảm 1, unconditional xấu đi 0,1: tỉ trọng -10% vẫn < 3%.
        share = L.unconditional_share(F(-1, 10), F(1))
        self.assertEqual(share, F(-1, 10))
        self.assertLess(share, L.UNCOND_LATE_MAX)

    def test_sign_test(self):
        self.assertEqual(L.sign_test_all(), F(1, 16))

    def test_denominator_shift(self):
        self.assertEqual(L.LATE_RUNS - L.EARLY_RUNS, 3)

    def test_degrade_ratio(self):
        self.assertAlmostEqual(L.DEGRADE_M[1] / L.DEGRADE_M[0], 2.2857, places=4)

    def test_drift_proportional(self):
        # Tỉ lệ thiếu gấp đôi thì drift gấp đôi, mọi hệ số.
        self.assertEqual(L.drift(F(2, 10), F(3)), 2 * L.drift(F(1, 10), F(3)))


if __name__ == "__main__":
    unittest.main()
