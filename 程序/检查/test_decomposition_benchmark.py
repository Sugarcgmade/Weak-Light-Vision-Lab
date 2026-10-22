"""首轮筛选的数学不变量、求解边界与评价协议测试。"""

import unittest
import numpy as np

from 程序.小波分解.starlet import decompose as starlet
from 程序.低秩与稀疏分解.stable_pcp import decompose as pcp
from 程序.检查.responses import peaks, noise_sigma, log_response
from 程序.检查.detection import evaluate, calibrate


class DecompositionBenchmarkTests(unittest.TestCase):
    def test_starlet_reconstruction_constant_and_transpose(self):
        x = np.random.default_rng(14).normal(size=(23, 27))
        details, smooth = starlet(x)
        np.testing.assert_allclose(sum(details)+smooth, x, atol=1e-14)
        other, _ = starlet(x.T)
        for a, b in zip(details, other):
            np.testing.assert_allclose(a.T, b, atol=1e-14)
        for shape in ((1, 1), (1, 17), (12, 13)):
            details, smooth = starlet(np.full(shape, 65535, dtype=np.uint16))
            np.testing.assert_array_equal(sum(details), np.zeros(shape))
            np.testing.assert_array_equal(smooth, np.full(shape, 65535))
        for invalid in (np.zeros((0, 2)), np.array([[np.nan]]), np.ones(3)):
            with self.assertRaises(ValueError):
                starlet(invalid)

    def test_pcp_exact_sparse_case_scale_and_feasibility(self):
        x = np.ones((16, 16))
        x[4, 8] += 3
        low, sparse, d = pcp(x, 0)
        self.assertTrue(d["converged"])
        self.assertLess(np.linalg.norm(x-low-sparse)/np.linalg.norm(x), 2e-5)
        self.assertAlmostEqual(sparse[4, 8], 3, places=3)
        low2, sparse2, _ = pcp(x*1000, 0)
        np.testing.assert_allclose(low2, 1000*low, atol=1e-8)
        np.testing.assert_allclose(sparse2, 1000*sparse, atol=1e-8)
        low, sparse, d = pcp(x, .2)
        self.assertTrue(d["converged"])
        self.assertLessEqual(np.linalg.norm(x-low-sparse), .2+2e-5*np.linalg.norm(x))

    def test_pcp_zero_large_ball_invalid_and_iteration_limit(self):
        for x, epsilon in ((np.zeros((4, 5)), 0), (np.ones((4, 5)), 5)):
            low, sparse, d = pcp(x, epsilon)
            self.assertTrue(d["converged"])
            self.assertEqual(np.linalg.norm(low)+np.linalg.norm(sparse), 0)
        with self.assertRaises(ValueError):
            pcp(np.ones((4, 5)), -1)
        with self.assertRaises(ValueError):
            pcp(np.array([[np.inf]]), 0)
        _, _, d = pcp(np.random.default_rng(4).normal(size=(8, 9)), .1, max_iter=1)
        self.assertFalse(d["converged"])

    def test_peaks_plateau_border_and_empty(self):
        self.assertEqual(peaks(np.zeros((9, 9))), [])
        x = np.zeros((9, 9))
        x[:2, :2] = 1
        x[8, 8] = 2
        self.assertEqual(peaks(x), [(2.0, 8, 8), (1.0, 0, 0)])
        self.assertLess(noise_sigma(np.indices((8, 9))[0].astype(float)), 1e-10)
        self.assertTrue(np.isfinite(log_response(x)).all())

    def test_detection_duplicate_matching_ties_and_validation(self):
        records = [{"center": [4, 4], "peaks": [(5, 4, 4), (3, 4, 5)]},
                   {"center": None, "peaks": [(4, 1, 1)]}]
        threshold, metric = calibrate(records, 0)
        self.assertEqual(threshold, 5)
        self.assertEqual(metric["tp"], 1)
        self.assertEqual(metric["fp"], 0)
        metric = evaluate(records, 3)
        self.assertEqual(metric["tp"], 1)
        self.assertEqual(metric["fp"], 2)
        tied = [{"center": [4, 4], "peaks": [(5, 4, 4)]},
                {"center": None, "peaks": [(5, 1, 1)]}]
        self.assertIsNone(calibrate(tied, 0)[0])
        # 验证阈值不保证测试虚警；测试评价不能重新校准。
        test = [{"center": None, "peaks": [(7, 2, 2)]}]
        self.assertEqual(evaluate(test, threshold)["fp"], 1)
        self.assertIsNone(evaluate(test, threshold)["recall"])


if __name__ == "__main__":
    unittest.main()
