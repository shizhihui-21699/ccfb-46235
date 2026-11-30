"""评卷行为统计与富集检验单元测试。"""

import unittest

from exam_guard.behavior import BehaviorScorer, GradeRecord
from exam_guard.signals import Cluster


def _rec(doc, grader, score, pair=None, school=None):
    return GradeRecord(doc, grader, float(score), pair, school, "Q1")


class TestBehavior(unittest.TestCase):
    def setUp(self):
        self.scorer = BehaviorScorer(high_score_threshold=50, gap_arbitration=0.15)
        records = []
        # 10 名评卷员各 100 条正常评分，均值 36
        for g in range(10):
            for i in range(100):
                records.append(_rec(f"d{g}-{i}", f"G{g}", 30 + (i % 10)))
        # 目标评卷员 G0 对 20 份聚类卷给 55 分，其他卷正常
        cluster = [Cluster("C1", [f"c-{i}" for i in range(20)], [], [], 0, 99, {})]
        for i in range(20):
            records.append(_rec(f"c-{i}", "G0", 56))
        self.records = records
        self.cluster = cluster

    def test_enrichment_detects_target_grader(self):
        alerts = self.scorer.enrichment_test(
            self.records, self.cluster, high_threshold=50)
        hits = [a for a in alerts if a.grader_id == "G0"
                and a.cluster_id == "C1"]
        self.assertEqual(len(hits), 1)
        self.assertLess(hits[0].p_value, 0.01)
        self.assertGreater(hits[0].effect, 0.5)

    def test_leniency_flags_extreme_grader(self):
        # 追加极端宽松评卷员；测试用 z>=2.5 的构造器阈值，
        # 生产默认阈值仍为 3.0（见 BehaviorScorer 参数）
        scorer = BehaviorScorer(high_score_threshold=50,
                                gap_arbitration=0.15, leniency_z_cut=2.5)
        recs = self.records + [_rec(f"lx-{i}", "LX", 60) for i in range(300)]
        stats = scorer.grader_stats(recs, max_score=60)
        alerts = scorer.leniency_alerts(stats)
        self.assertTrue(any(a.grader_id == "LX" for a in alerts))

    def test_gap_one_sided_bias(self):
        recs = []
        # GX 一评系统性高 8~10 分，共 40 个双评
        for i in range(40):
            pid = f"P{i}"
            recs.append(_rec(f"g-{i}", "GX", 50 + (i % 5), pid))
            recs.append(_rec(f"g-{i}", "GN", 40 + (i % 5), pid))
        rows, _ = self.scorer.gap_analysis(recs, max_score=60)
        gx = next(r for r in rows if r.grader_id == "GX")
        self.assertGreater(gx.one_sided_high_rate, 0.9)
        self.assertLess(gx.one_sided_p, 0.01)
        alerts = self.scorer.gap_alerts(rows)
        self.assertTrue(any(a.grader_id == "GX" for a in alerts))

    def test_arbitration_threshold(self):
        recs = []
        for i in range(100):
            pid = f"P{i}"
            recs.append(_rec(f"d{i}", "A", 40, pid))
            recs.append(_rec(f"d{i}", "B", 41, pid))
        # 一份极端分差卷
        recs.append(_rec("wide", "A", 58, "PW"))
        recs.append(_rec("wide", "B", 30, "PW"))
        _, arbitrated = self.scorer.gap_analysis(recs, max_score=60)
        self.assertTrue(any(doc == "wide" for doc, _, _ in arbitrated))

    def test_run_all_qvalues_valid(self):
        alerts, _, _, _ = self.scorer.run_all(
            self.records, self.cluster, max_score=60)
        for a in alerts:
            self.assertGreaterEqual(a.q_value, a.p_value - 1e-12)
            self.assertLessEqual(a.q_value, 1.0)


if __name__ == "__main__":
    unittest.main()
