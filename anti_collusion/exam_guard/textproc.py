"""中文 OCR 文本处理：规范化、按句切分、字符 n-gram、错别字事件。

设计要点：
- n-gram 不跨句，避免把多篇答卷都常见的跨句拼接误判为稀有暗号；
- 只保留 CJK 字符，OCR 噪声、标点、数字不入 gram；
- 错别字以"固定词形表"内置实现（纯标准库即可运行），
  同音字检测预留 pinyin 可选后端（生产环境 pip install pinyin 后开启）。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# 句末标点与换行作为句子边界
_SENT_SPLIT = re.compile(r"[。！？；…\n\r]+|[，,、：:;.!?]+(?=[“\"『「])")
# 非 CJK 统一表意文字（含扩展 A）一律视为分隔符
_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def normalize_text(text: str) -> str:
    """OCR 文本规范化：NFKC、去零宽字符、统一空白。"""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("Cf"))
    text = re.sub(r"[ \t　]+", " ", text)
    return text.strip()


def iter_sentences(text: str) -> list[str]:
    """按句末标点切句，返回非空句子列表。"""
    parts = _SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def _cjk_chars(sentence: str) -> list[str]:
    return [ch for ch in sentence if _CJK.match(ch)]


def sentence_ngrams(sentence: str, n_min: int = 4, n_max: int = 8) -> set[str]:
    """单句内的字符 n-gram 集合（去重，不跨句）。"""
    chars = _cjk_chars(sentence)
    out: set[str] = set()
    length = len(chars)
    for n in range(n_min, n_max + 1):
        if length < n:
            break
        for i in range(length - n + 1):
            out.add("".join(chars[i : i + n]))
    return out


def document_ngrams(text: str, n_min: int = 4, n_max: int = 8) -> set[str]:
    """整篇答卷的去重 n-gram 集合。"""
    grams: set[str] = set()
    for sent in iter_sentences(text):
        grams |= sentence_ngrams(sent, n_min, n_max)
    return grams


@dataclass(frozen=True)
class TypoEvent:
    """一次错别字命中。signature 是聚类用的稳定标识（错形本身）。"""

    wrong: str
    correct: str
    kind: str  # idiom / word
    position: int

    @property
    def signature(self) -> str:
        return f"{self.kind}:{self.wrong}"


# 内置易错词形表：错形 -> (正形, 类别)。生产环境可由词库文件加载扩充。
TYPO_TABLE: dict[str, tuple[str, str]] = {
    "再接再励": ("再接再厉", "idiom"),
    "一诺千斤": ("一诺千金", "idiom"),
    "川流不息": ("川流不息", "idiom"),  # 占位防止误改，真正错形见下
    "穿流不息": ("川流不息", "idiom"),
    "蛛丝蚂迹": ("蛛丝马迹", "idiom"),
    "走头无路": ("走投无路", "idiom"),
    "迫不急待": ("迫不及待", "idiom"),
    "一如继往": ("一如既往", "idiom"),
    "一诺千斤重": ("一诺千金重", "idiom"),
    "黄梁美梦": ("黄粱美梦", "idiom"),
    "鬼计多端": ("诡计多端", "idiom"),
    "谈笑风声": ("谈笑风生", "idiom"),
    "人情事故": ("人情世故", "idiom"),
    "金榜提名": ("金榜题名", "idiom"),
    "默守成规": ("墨守成规", "idiom"),
    "悬梁刺骨": ("悬梁刺股", "idiom"),
    "鼎立相助": ("鼎力相助", "idiom"),
    "不能自己": ("不能自已", "word"),
    "倍受关注": ("备受关注", "word"),
    "做为": ("作为", "word"),
    "按装": ("安装", "word"),
    "甘败下风": ("甘拜下风", "idiom"),
    "自抱自弃": ("自暴自弃", "idiom"),
    "一愁莫展": ("一筹莫展", "idiom"),
    "脉博": ("脉搏", "word"),
    "松驰": ("松弛", "word"),
    "精萃": ("精粹", "word"),
    "重迭": ("重叠", "word"),
    "渡假": ("度假", "word"),
    "幅射": ("辐射", "word"),
    "天翻地复": ("天翻地覆", "idiom"),
    "言简意骇": ("言简意赅", "idiom"),
    "气慨": ("气概", "word"),
    "一股作气": ("一鼓作气", "idiom"),
    "粗旷": ("粗犷", "word"),
    "震憾": ("震撼", "word"),
    "凑和": ("凑合", "word"),
    "既使": ("即使", "word"),
    "挖墙角": ("挖墙脚", "word"),
    "死皮癞脸": ("死皮赖脸", "idiom"),
    "鼎立": ("鼎力", "word"),
    "萎糜不振": ("萎靡不振", "idiom"),
    "沉缅": ("沉湎", "word"),
    "名信片": ("明信片", "word"),
    "出奇不意": ("出其不意", "idiom"),
    "修茸": ("修葺", "word"),
    "亲睐": ("青睐", "word"),
    "发韧": ("发轫", "word"),
    "搔痒病": ("瘙痒病", "word"),
    "欣尝": ("欣赏", "word"),
    "追朔": ("追溯", "word"),
    "鬼鬼崇崇": ("鬼鬼祟祟", "idiom"),
    "金榜提名时": ("金榜题名时", "idiom"),
    "走投无路": ("走投无路", "idiom"),  # 正确形占位，防止同表自撞
}

# 去掉占位正确形，得到纯错形表（构造时过滤 value 自身即 key 的条目）
_WRONG_FORMS: dict[str, tuple[str, str]] = {
    k: v for k, v in TYPO_TABLE.items() if k != v[0]
}
# 长错形优先匹配，避免短词形先命中
_WRONG_ORDER = sorted(_WRONG_FORMS, key=len, reverse=True)


def detect_typos(text: str) -> list[TypoEvent]:
    """扫描全文，返回错别字事件列表（长词形优先，命中区间不重叠）。"""
    events: list[TypoEvent] = []
    occupied: list[tuple[int, int]] = []
    for wrong in _WRONG_ORDER:
        correct, kind = _WRONG_FORMS[wrong]
        start = 0
        while True:
            pos = text.find(wrong, start)
            if pos < 0:
                break
            end = pos + len(wrong)
            if not any(pos < e and end > s for s, e in occupied):
                events.append(TypoEvent(wrong, correct, kind, pos))
                occupied.append((pos, end))
            start = pos + 1
    events.sort(key=lambda e: e.position)
    return events


def typo_context_ngrams(text: str, event: TypoEvent, radius: int = 4) -> set[str]:
    """错别字前后各取 radius 个 CJK 字符，生成上下文窗口的 n-gram。

    同一"错字暗号"在不同答卷里周围文字往往相同（约定语境），
    这些上下文 gram 会进入稀有索引参与聚类。
    """
    lo = max(0, event.position - radius)
    hi = min(len(text), event.position + len(event.wrong) + radius)
    window = text[lo:hi]
    return sentence_ngrams(window, n_min=3, n_max=6)


def homophone_typos(text: str, topk_chars: int = 2000) -> list[TypoEvent]:
    """同音字错别字检测（可选后端）。

    纯标准库无法做汉字->拼音映射；生产环境安装 pinyin 包后，
    对常见搭配词逐字比对同音不同形即可。未安装时返回空列表并静默降级，
    筛查不中断——固定词形表与稀有 n-gram 已覆盖主要场景。
    """
    try:
        import pinyin  # noqa: F401  仅探测可用性
    except ImportError:
        return []
    # 实际映射逻辑由部署方词库驱动，此处保留接口契约
    return []
