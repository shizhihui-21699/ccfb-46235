"""文本处理单元测试：n-gram 边界、错别字检测、规范化。"""

import unittest

from exam_guard.textproc import (
    detect_typos,
    document_ngrams,
    iter_sentences,
    normalize_text,
    sentence_ngrams,
    typo_context_ngrams,
)


class TestTextProc(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("零宽​字符"), "零宽字符")
        self.assertEqual(normalize_text("  多   空格  "), "多 空格")

    def test_sentence_split(self):
        sents = iter_sentences("第一句。第二句！第三句？")
        self.assertEqual(sents, ["第一句", "第二句", "第三句"])

    def test_ngram_no_cross_sentence(self):
        grams = document_ngrams("甲乙丙丁。甲乙丙丁", n_min=4, n_max=4)
        self.assertEqual(grams, {"甲乙丙丁"})
        # 跨句拼接的 gram 不应出现
        self.assertNotIn("丁甲乙丙", grams)

    def test_ngram_skips_punctuation(self):
        grams = sentence_ngrams("甲乙，丙丁！", n_min=4, n_max=4)
        self.assertEqual(grams, {"甲乙丙丁"})

    def test_ngram_length_range(self):
        grams = sentence_ngrams("甲乙丙丁戊", n_min=4, n_max=5)
        self.assertIn("甲乙丙丁", grams)
        self.assertIn("甲乙丙丁戊", grams)
        self.assertNotIn("甲乙丙", grams)

    def test_detect_typos_basic(self):
        events = detect_typos("他做事总是再接再励，从不松懈")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].wrong, "再接再励")
        self.assertEqual(events[0].correct, "再接再厉")
        self.assertEqual(events[0].signature, "idiom:再接再励")

    def test_correct_form_not_flagged(self):
        # 正确写法绝不能被误报
        self.assertEqual(detect_typos("再接再厉继续努力"), [])

    def test_no_overlapping_hits(self):
        events = detect_typos("再接再励和一诺千斤同时出现")
        wrongs = {e.wrong for e in events}
        self.assertEqual(wrongs, {"再接再励", "一诺千斤"})

    def test_typo_context(self):
        text = "同学们应当再接再励地训练"
        event = detect_typos(text)[0]
        ctx = typo_context_ngrams(text, event, radius=4)
        self.assertTrue(all(len(g) >= 3 for g in ctx))
        self.assertIn("再接再励", "".join(ctx))


if __name__ == "__main__":
    unittest.main()
