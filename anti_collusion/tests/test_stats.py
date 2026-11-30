"""统计工具单元测试。"""

import math
import unittest

from exam_guard.stats import (
    bh_fdr,
    binom_sf,
    chi2_sf,
    hypergeom_sf,
    norm_sf,
    quantile,
)


class TestStats(unittest.TestCase):
    def test_norm_sf_known_points(self):
        self.assertAlmostEqual(norm_sf(0.0), 0.5, places=12)
        self.assertAlmostEqual(norm_sf(1.96), 0.025, places=4)
        self.assertAlmostEqual(norm_sf(-3.0), norm_sf(3.0) * -1 + 1.0, places=9)

    def test_hypergeom_symmetry_and_bounds(self):
        self.assertEqual(hypergeom_sf(100, 10, 20, 0), 1.0)
        self.assertEqual(hypergeom_sf(100, 10, 20, 11), 0.0)
        # 全是好球：抽 5 个成功 >=5 的概率为 1
        self.assertAlmostEqual(hypergeom_sf(20, 20, 5, 5), 1.0, places=12)
        # 大总体退化为二项近似，结果应在合理范围
        p = hypergeom_sf(100_000, 50_000, 100, 60)
        self.assertTrue(0.0 < p < 0.05)

    def test_binom_sf(self):
        self.assertAlmostEqual(binom_sf(10, 0.5, 0), 1.0)
        # 10 次全成功（p=0.5）概率 1/1024
        self.assertAlmostEqual(binom_sf(10, 0.5, 10), 1 / 1024, places=12)
        self.assertTrue(binom_sf(100, 0.5, 60) < 0.03)

    def test_chi2_sf_monotone(self):
        self.assertAlmostEqual(chi2_sf(0.0, 4), 1.0)
        p1, p2 = chi2_sf(3.0, 4), chi2_sf(10.0, 4)
        self.assertGreater(p1, p2)
        # df=2 时 Q(2,x)=e^(-x/2)
        self.assertAlmostEqual(chi2_sf(4.0, 2), math.exp(-2.0), places=10)

    def test_bh_fdr(self):
        q = bh_fdr([0.01, 0.02, 0.03, 0.8])
        self.assertEqual(len(q), 4)
        self.assertTrue(all(0 <= x <= 1 for x in q))
        # 单调：排序后 q 值不随 rank 下降而变小（BH 保证）
        ordered = sorted(zip([0.01, 0.02, 0.03, 0.8], q))
        qs = [x[1] for x in ordered]
        self.assertTrue(all(qs[i] <= qs[i + 1] for i in range(3)))
        self.assertEqual(bh_fdr([]), [])

    def test_quantile(self):
        vals = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(quantile(vals, 0.0), 1.0)
        self.assertEqual(quantile(vals, 1.0), 4.0)
        self.assertAlmostEqual(quantile(vals, 0.5), 2.5)


if __name__ == "__main__":
    unittest.main()
