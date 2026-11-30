"""草图与稀有索引单元测试。"""

import unittest

from exam_guard.sketches import CountMinSketch, RareIndex


class TestSketch(unittest.TestCase):
    def test_cms_never_underestimates(self):
        cms = CountMinSketch(width=2048, depth=4)
        for _ in range(50):
            cms.add("稀有暗号片段甲")
        for _ in range(5):
            cms.add("另一个片段乙")
        self.assertGreaterEqual(cms.estimate("稀有暗号片段甲"), 50)
        self.assertGreaterEqual(cms.estimate("另一个片段乙"), 5)
        self.assertEqual(cms.estimate("从未出现的片段丙"), 0)

    def test_cms_merge_linear(self):
        a, b = CountMinSketch(1024, 3), CountMinSketch(1024, 3)
        for _ in range(7):
            a.add("x")
        for _ in range(4):
            b.add("x")
        a.merge(b)
        self.assertGreaterEqual(a.estimate("x"), 11)

    def test_cms_merge_dimension_guard(self):
        with self.assertRaises(ValueError):
            CountMinSketch(1024, 3).merge(CountMinSketch(512, 3))

    def test_rare_index_cap_and_eviction(self):
        idx = RareIndex(df_cap=10, max_keys=3, doc_list_cap=2)
        for i, gram in enumerate(["g1", "g2", "g3"]):
            idx.add(gram, f"d{i}")
        idx.add("g4", "d9")  # 超 max_keys，淘汰计数
        self.assertEqual(idx.evicted, 1)
        self.assertIsNone(idx.df("g4"))
        # 文档列表截断
        for d in range(5):
            idx.add("g1", f"dd{d}")
        self.assertEqual(idx.df("g1"), 6)
        self.assertEqual(len(idx.docs("g1")), 2)

    def test_rare_index_merge(self):
        a = RareIndex(df_cap=10, max_keys=100, doc_list_cap=5)
        b = RareIndex(df_cap=10, max_keys=100, doc_list_cap=5)
        a.add("g", "d1")
        b.add("g", "d2")
        b.add("h", "d3")
        a.merge(b)
        self.assertEqual(a.df("g"), 2)
        self.assertEqual(a.df("h"), 1)
        self.assertEqual(set(a.docs("g")), {"d1", "d2"})


if __name__ == "__main__":
    unittest.main()
