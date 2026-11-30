"""信号聚类与分级单元测试。"""

import unittest

from exam_guard.signals import NgramCollector, SignalConfig


def _cfg() -> SignalConfig:
    # 小数据集用紧阈值，保证测试稳定
    return SignalConfig(rare_df=10, cluster_df=10, index_cap=100_000)


class TestSignals(unittest.TestCase):
    def test_shared_rare_phrase_clusters(self):
        coll = NgramCollector(_cfg())
        secret = "槐序十七的晚风记得登云路二十三号台阶"
        for i in range(4):
            coll.add_document(f"ring-{i}",
                              f"普通的开头句子。{secret}。普通的结尾句子。")
        for i in range(60):
            coll.add_document(f"noise-{i}",
                              "每个人都有自己的梦想，追梦路上难免遇到挫折。"
                              "青春是用来奋斗的，奋斗本身就是一种幸福。")
        clusters = coll.build_clusters()
        self.assertEqual(len(clusters), 1)
        members = set(clusters[0].doc_ids)
        self.assertEqual(members, {f"ring-{i}" for i in range(4)})
        flags = coll.build_flags(clusters)
        levels = {f.doc_id: f.level for f in flags if f.doc_id in members}
        self.assertTrue(all(v == "high" for v in levels.values()))

    def test_cliches_not_clustered(self):
        coll = NgramCollector(_cfg())
        for i in range(80):
            coll.add_document(f"d{i}",
                              "在这个日新月异的时代，我们要努力学习科学文化知识。"
                              "少年强则国强，少年进步则国进步。")
        self.assertEqual(coll.build_clusters(), [])
        self.assertEqual(coll.build_flags([]), [])

    def test_singleton_is_observation_only(self):
        coll = NgramCollector(_cfg())
        for i in range(40):
            coll.add_document(f"common-{i}", "诚信是立身之本人无信不立的老话常谈。")
        # 单卷独有的大量稀有片段
        weird = "。".join(["螭吻睚眦狴犴狻猊饕餮椒图赑屃"] * 3)
        coll.add_document("solo-1", weird)
        flags = coll.build_flags(coll.build_clusters())
        solo = [f for f in flags if f.doc_id == "solo-1"]
        self.assertEqual(len(solo), 1)
        self.assertEqual(solo[0].level, "observation")
        self.assertIsNone(solo[0].cluster_id)

    def test_shared_typo_signature(self):
        coll = NgramCollector(_cfg())
        for i in range(3):
            coll.add_document(f"typo-{i}",
                              "同学们应当再接再励地完成每一项训练任务。")
        for i in range(40):
            coll.add_document(f"ok-{i}",
                              "同学们应当再接再厉地完成每一项训练任务。")
        clusters = coll.build_clusters()
        self.assertEqual(len(clusters), 1)
        self.assertIn("idiom:再接再励", clusters[0].shared_typo_signatures)

    def test_shard_merge_equivalence(self):
        """分片合并后的聚类结果应与单机一致。"""
        cfg = _cfg()
        a, b = NgramCollector(cfg), NgramCollector(cfg)
        secret = "青鸾衔来的云笺写着松烟入墨的旧约"
        a.add_document("x1", f"开场白。{secret}。收尾。")
        b.add_document("x2", f"另一段。{secret}。别的话。")
        b.add_document("x3", "完全正常的一篇作文没有任何奇怪的内容。")
        a.cms.merge(b.cms)
        a.index.merge(b.index)
        a.doc_grams.update(b.doc_grams)
        a._rare_gram_count_cache = None
        a.typos.update(b.typos)
        a.n_docs += b.n_docs
        clusters = a.build_clusters()
        self.assertEqual(len(clusters), 1)
        self.assertEqual(set(clusters[0].doc_ids), {"x1", "x2"})

    def test_streaming_mode_equivalence(self):
        """低内存流式模式与全量模式的聚类、分级、单卷观察完全一致。"""
        cfg = _cfg()
        full = NgramCollector(cfg, retain_doc_grams=True)
        stream = NgramCollector(cfg, retain_doc_grams=False)
        secret = "玄圃瑶草的露珠映着昆吾剑上的旧刻痕"
        full.add_document("s1", f"起。{secret}。承。")
        stream.add_document("s1", f"起。{secret}。承。")
        full.add_document("s2", f"转。{secret}。合。")
        stream.add_document("s2", f"转。{secret}。合。")
        for i in range(50):
            txt = "青春是用来奋斗的，奋斗本身就是一种幸福。不经历风雨怎能见彩虹。"
            full.add_document(f"n{i}", txt)
            stream.add_document(f"n{i}", txt)
        # 单卷大量稀有特征的观察线索也要一致
        weird = "。".join(["螭吻睚眦狴犴狻猊饕餮椒图赑屃蒲牢"] * 3)
        full.add_document("solo", weird)
        stream.add_document("solo", weird)

        cf, sf_ = full.build_clusters(), stream.build_clusters()
        self.assertEqual([c.doc_ids for c in cf], [c.doc_ids for c in sf_])
        ff = {(f.doc_id, f.level) for f in full.build_flags(cf)}
        fs = {(f.doc_id, f.level) for f in stream.build_flags(sf_)}
        self.assertEqual(ff, fs)
        # 流式模式只保留非零计数（零计数在规模化下不占内存），非零部分必须一致
        full_pos = {k: v for k, v in full.rare_gram_counts().items() if v > 0}
        self.assertEqual(stream.rare_gram_counts(), full_pos)
        self.assertEqual(stream.doc_grams, {})  # 确认确实没留全量集合


if __name__ == "__main__":
    unittest.main()
