"""端到端测试：合成数据上的召回、误报与管线完整性。"""

import os
import tempfile
import unittest

from exam_guard.io_utils import read_jsonl, write_jsonl
from exam_guard.pipeline import ScreeningPipeline
from sim.synthetic import build_dataset


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_dataset()
        cls.result = ScreeningPipeline().run(
            cls.data.docs, cls.data.records, cls.data.max_score)

    def test_phrase_ring_recalled(self):
        ids = set(self.data.truth_ring_docs["phrase"])
        flagged = {v.doc_id for v in self.result.paper_verdicts
                   if v.label in ("suspect", "recheck")}
        self.assertGreaterEqual(len(ids & flagged) / len(ids), 0.8)

    def test_typo_ring_recalled(self):
        ids = set(self.data.truth_ring_docs["typo"])
        flagged = {v.doc_id for v in self.result.paper_verdicts
                   if v.label in ("suspect", "recheck")}
        self.assertGreaterEqual(len(ids & flagged) / len(ids), 0.8)

    def test_target_graders_in_cases(self):
        graders = {g for c in self.result.cases for g in c.grader_ids}
        self.assertIn(self.data.truth_ring_grader["phrase"], graders)
        self.assertIn(self.data.truth_ring_grader["typo"], graders)

    def test_lenient_grader_behavior_alert(self):
        graders = {g for c in self.result.cases for g in c.grader_ids}
        self.assertIn(self.data.lenient_grader, graders)

    def test_false_positive_rate_bounded(self):
        ring_docs = {d for ids in self.data.truth_ring_docs.values() for d in ids}
        normal = [d for d, _ in self.data.docs if d not in ring_docs]
        wrongly = [v.doc_id for v in self.result.paper_verdicts
                   if v.label in ("suspect", "recheck") and v.doc_id not in ring_docs]
        self.assertLess(len(wrongly) / len(normal), 0.01,
                        f"正常卷误报 {len(wrongly)} 份: {wrongly[:10]}")

    def test_every_case_has_evidence(self):
        for case in self.result.cases:
            self.assertTrue(case.evidence)
            self.assertTrue(case.suggested_action)
            for alert in case.raw_alerts:
                self.assertIn("p_value", alert)

    def test_file_entrypoint_roundtrip(self):
        from exam_guard.behavior import GradeRecord

        with tempfile.TemporaryDirectory() as tmp:
            docs_path = os.path.join(tmp, "docs.jsonl")
            grades_path = os.path.join(tmp, "grades.jsonl")
            out_path = os.path.join(tmp, "cases.jsonl")
            write_jsonl(docs_path, [
                {"doc_id": d, "text": t} for d, t in self.data.docs[:200]])
            keep = {d for d, _ in self.data.docs[:200]}
            write_jsonl(grades_path, [
                {"doc_id": r.doc_id, "grader_id": r.grader_id,
                 "score": r.score, "pair_id": r.pair_id,
                 "school_id": r.school_id, "question_id": r.question_id}
                for r in self.data.records if r.doc_id in keep])
            pipe = ScreeningPipeline()
            pipe.run_from_files(docs_path, grades_path, 60.0, out_path)
            rows = list(read_jsonl(out_path))
            self.assertTrue(all("case_id" in r and "evidence" in r for r in rows))


if __name__ == "__main__":
    unittest.main()
