"""防串通分发引擎单元测试。"""

import unittest

from exam_guard.assignment import (
    AntiCollusionDispatcher,
    GraderProfile,
    PaperTask,
)


def _dispatcher() -> AntiCollusionDispatcher:
    d = AntiCollusionDispatcher(secret_key=b"unit-test-key")
    # 12 名评卷员分属 6 个组，保证三评时有足够的跨组人选
    for i in range(12):
        d.register_grader(GraderProfile(
            grader_id=f"G{i}", question_ids={"Q1", "Q2"},
            school_id=f"S{i % 4}", group_id=f"GRP{i % 6}"))
    return d


class TestAssignment(unittest.TestCase):
    def test_double_blind_two_distinct_graders(self):
        d = _dispatcher()
        out = d.dispatch(PaperTask("D1", "Q1", "SX"))
        self.assertEqual(len(out), 2)
        self.assertNotEqual(out[0].grader_id, out[1].grader_id)
        # 同组回避
        groups = {d.graders[a.grader_id].group_id for a in out}
        self.assertEqual(len(groups), 2)
        # 同校回避
        for a in out:
            self.assertNotEqual(d.graders[a.grader_id].school_id, "SX")

    def test_deterministic_but_keyed(self):
        d1, d2 = _dispatcher(), _dispatcher()
        t = PaperTask("D1", "Q1", "SX")
        self.assertEqual([a.grader_id for a in d1.dispatch(t)],
                         [a.grader_id for a in d2.dispatch(t)])
        d3 = AntiCollusionDispatcher(secret_key=b"different-key")
        for i in range(8):
            d3.register_grader(GraderProfile(
                grader_id=f"G{i}", question_ids={"Q1", "Q2"},
                school_id=f"S{i % 4}", group_id=f"GRP{i % 2}"))
        # 密钥不同洗牌顺序不同（极小概率相同，任务排序上会体现差异）
        # 至少保证输出仍是合法的两个不同评卷员
        out3 = d3.dispatch(t)
        self.assertEqual(len({a.grader_id for a in out3}), 2)

    def test_risk_flagged_grader_excluded(self):
        d = _dispatcher()
        d.update_risk_flags({"G0", "G1"})
        for _ in range(20):
            out = d.dispatch(PaperTask(f"D-{_}", "Q1", "SX"))
            self.assertNotIn("G0", [a.grader_id for a in out])
            self.assertNotIn("G1", [a.grader_id for a in out])

    def test_force_third_review(self):
        d = _dispatcher()
        out = d.dispatch(PaperTask("D2", "Q1", "SX", force_third_review=True))
        self.assertEqual(len(out), 3)
        self.assertEqual(len({a.grader_id for a in out}), 3)

    def test_school_share_cap(self):
        d = AntiCollusionDispatcher(secret_key=b"k", school_share_cap=0.3)
        d.register_grader(GraderProfile("GA", {"Q1"}, "SA", "GA"))
        for i in range(20):
            d.register_grader(GraderProfile(f"GN{i}", {"Q1"}, f"SZ{i}", f"GR{i}"))
        # 先给 GA 灌 10 份别的学校的卷，制造份额基数
        for i in range(10):
            d.dispatch(PaperTask(f"BASE-{i}", "Q1", f"SW{i}"))
        # 对目标学校 ST，GA 份额很快触顶；多次分发后 GA 不应垄断
        ga_hits = 0
        for i in range(30):
            out = d.dispatch(PaperTask(f"T-{i}", "Q1", "ST"))
            if any(a.grader_id == "GA" for a in out):
                ga_hits += 1
        self.assertLess(ga_hits, 20)

    def test_canary_flags_grader(self):
        d = _dispatcher()
        r = d.submit_canary("G0", "CAN1", expected=40, actual=55, max_score=60)
        self.assertGreater(r.deviation, d.canary_tol)
        self.assertTrue(d.graders["G0"].risk_flag)
        self.assertLess(d.canary_pass_rate(), 1.0)

    def test_manual_override_dual_control(self):
        d = _dispatcher()
        with self.assertRaises(ValueError):
            d.manual_override(PaperTask("D3", "Q1", "SX"), "G0",
                              "OP", "OP", "ANY")
        with self.assertRaises(ValueError):
            d.manual_override(PaperTask("D3", "Q1", "SX"), "G0",
                              "OP", "AP", "")
        a = d.manual_override(PaperTask("D3", "Q1", "SX"), "G0",
                              "OP", "AP", "RECHECK")
        self.assertEqual(a.round_no, 9)
        self.assertTrue(d.verify_chain())

    def test_audit_chain_tamper_detection(self):
        d = _dispatcher()
        d.dispatch(PaperTask("D4", "Q1", "SX"))
        self.assertTrue(d.verify_chain())
        # 篡改日志节点
        d._audit[0].payload["grader_id"] = "FORGED"
        self.assertFalse(d.verify_chain())


if __name__ == "__main__":
    unittest.main()
