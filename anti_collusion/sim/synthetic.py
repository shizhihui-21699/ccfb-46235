"""合成评卷数据：在可控真值上验证筛查能力。

生成三类"异常"与大量噪声：
- 约定暗号环：多名考生写入同一句稀有长句，目标评卷员给高分；
- 约定错字环：多人共用同一错字签名（含正确写法的噪声对照）；
- 宽松评卷员：整体打分偏高（无文本信号，检验纯行为告警）；
- 噪声：流行套话（高频，必须被稀有度过滤）、随机常见错别字、正常双评分差。
所有随机数由显式种子驱动，结果可复现。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from exam_guard.behavior import GradeRecord

COMMON_CLICHES = [
    "在这个日新月异的时代，我们要努力学习科学文化知识",
    "青春是用来奋斗的，奋斗本身就是一种幸福",
    "只有坚持不懈才能到达成功的彼岸",
    "让我们携手并进共创美好的未来",
    "天行健君子以自强不息，地势坤君子以厚德载物",
    "少年强则国强，少年进步则国进步",
    "不经历风雨怎能见彩虹",
    "感恩是中华民族的传统美德",
]

FILLER = [
    "每个人都有自己的梦想，追梦路上难免遇到挫折",
    "老师经常教导我们要脚踏实地一步一个脚印",
    "生活就像一面镜子，你对它笑它就对你笑",
    "阅读经典著作让我明白了许多做人的道理",
    "团结就是力量，集体的智慧是无穷的",
    "时间对每个人都是公平的，珍惜时间就是珍惜生命",
    "家乡的变化日新月异，处处焕发着勃勃生机",
    "诚信是立身之本，人无信不立",
]

# 约定暗号（真实考情里由案件侦办反推，系统不预置词库，这里只用于造数）
RING1_PHRASE = "槐序十七的晚风记得登云路二十三号台阶"
RING2_TYPO_WRONG = "再接再励"
RING2_TYPO_CORRECT = "再接再厉"


@dataclass
class SyntheticDataset:
    docs: list[tuple[str, str]]
    records: list[GradeRecord]
    truth_ring_docs: dict[str, list[str]]
    truth_ring_grader: dict[str, str]
    lenient_grader: str
    max_score: float


def _essay(rng: random.Random, extra: str | None = None,
           typo_wrong: str | None = None, typo_correct: str | None = None) -> str:
    sents = rng.sample(FILLER, k=rng.randint(4, 6))
    sents += rng.sample(COMMON_CLICHES, k=rng.randint(1, 3))
    if extra:
        sents.insert(rng.randrange(len(sents) + 1), extra)
    if typo_wrong:
        sents.append(f"我们应当{typo_wrong}地完成每一项任务")
    elif typo_correct and rng.random() < 0.3:
        # 噪声对照：正常考生写正确写法，不应触发错字信号
        sents.append(f"我们应当{typo_correct}地完成每一项任务")
    rng.shuffle(sents)
    return "。".join(sents) + "。"


def build_dataset(seed: int = 20261201,
                  n_normal: int = 2800,
                  n_ring1: int = 6,
                  n_ring2: int = 5) -> SyntheticDataset:
    rng = random.Random(seed)
    max_score = 60.0
    docs: list[tuple[str, str]] = []
    truth_ring_docs: dict[str, list[str]] = {"phrase": [], "typo": []}

    for i in range(n_normal):
        docs.append((f"D{i:05d}", _essay(rng)))

    ring1_ids = [f"R1-{i:03d}" for i in range(n_ring1)]
    for did in ring1_ids:
        docs.append((did, _essay(rng, extra=RING1_PHRASE)))
        truth_ring_docs["phrase"].append(did)

    ring2_ids = [f"R2-{i:03d}" for i in range(n_ring2)]
    for did in ring2_ids:
        docs.append((did, _essay(
            rng, typo_wrong=RING2_TYPO_WRONG, typo_correct=RING2_TYPO_CORRECT)))
        truth_ring_docs["typo"].append(did)

    rng.shuffle(docs)

    # 评卷员池：8 所学校 × 每组 2 人，共 16 人
    graders = [f"G{school}-{g}" for school in range(8) for g in range(2)]
    target1 = "G0-0"   # 暗号环 1 的勾结评卷员
    target2 = "G1-0"   # 错字环 2 的勾结评卷员
    lenient = "G7-1"   # 纯宽松评卷员
    doc_ids = [d for d, _ in docs]
    ring1_set, ring2_set = set(ring1_ids), set(ring2_ids)

    records: list[GradeRecord] = []
    pair_seq = 0

    def base_score() -> float:
        return float(min(max_score, max(20, int(rng.gauss(38, 7)))))

    for did in doc_ids:
        pair_seq += 1
        pair_id = f"PAIR{pair_seq:06d}"
        school = f"S{rng.randrange(40)}"
        score_a = base_score()
        # 正常双评分差：小幅噪声
        score_b = min(max_score, max(0.0, score_a + rng.gauss(0, 2.2)))

        if did in ring1_set:
            # 环 1：target1 必分到一评并给高分，二评正常 -> 大分差
            records.append(GradeRecord(did, target1, 57.0 + rng.random() * 2,
                                       pair_id, school, "Q1"))
            records.append(GradeRecord(did, rng.choice(
                [g for g in graders if g != target1]),
                base_score(), pair_id, school, "Q1"))
            continue
        if did in ring2_set:
            records.append(GradeRecord(did, target2, 55.0 + rng.random() * 3,
                                       pair_id, school, "Q1"))
            records.append(GradeRecord(did, rng.choice(
                [g for g in graders if g != target2]),
                base_score(), pair_id, school, "Q1"))
            continue

        g1, g2 = rng.sample(graders, 2)
        for gid, score in ((g1, score_a), (g2, score_b)):
            adjusted = score
            if gid == lenient:
                adjusted = min(max_score, score + rng.uniform(6, 11))
            records.append(GradeRecord(did, gid, round(adjusted, 1),
                                       pair_id, school, "Q1"))

    return SyntheticDataset(
        docs=docs, records=records, truth_ring_docs=truth_ring_docs,
        truth_ring_grader={"phrase": target1, "typo": target2},
        lenient_grader=lenient, max_score=max_score,
    )
