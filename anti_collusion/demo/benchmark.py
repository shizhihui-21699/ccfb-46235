#!/usr/bin/env python3
"""规模化压测：N 份合成答卷的吞吐量、峰值内存、召回与误报。

用法（在 anti_collusion/ 目录下）：
    python3 -I demo/benchmark.py [答卷份数，默认 50000]
注意：macOS 下 resource.ru_maxrss 单位为字节，Linux 下为 KB，脚本已自动换算。
"""

from __future__ import annotations

import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exam_guard.behavior import GradeRecord  # noqa: E402
from exam_guard.pipeline import ScreeningPipeline  # noqa: E402
from exam_guard.signals import SignalConfig  # noqa: E402
from sim.synthetic import (  # noqa: E402
    COMMON_CLICHES,
    FILLER,
    RING1_PHRASE,
    RING2_TYPO_WRONG,
)


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024 * 1024)  # 字节 -> MB
    return raw / 1024                # KB -> MB


def main(n_docs: int = 50_000) -> int:
    rng = random.Random(7)
    docs: list[tuple[str, str]] = []
    for i in range(n_docs):
        sents = rng.sample(FILLER, 5) + rng.sample(COMMON_CLICHES, 2)
        docs.append((f"D{i:06d}", "。".join(sents) + "。"))

    ring: list[str] = []
    for i in range(12):
        did = f"R{i:03d}"
        mark = RING1_PHRASE if i < 6 else f"我们应当{RING2_TYPO_WRONG}地训练"
        docs.append((did, "。".join(rng.sample(FILLER, 5) + [mark]) + "。"))
        ring.append(did)

    graders = [f"G{g // 2}-{g % 2}" for g in range(16)]
    records: list[GradeRecord] = []
    pid = 0
    for did, _ in docs:
        pid += 1
        school = f"S{pid % 40}"
        if did in ring:
            target = "G0-0" if int(did[1:]) < 6 else "G1-0"
            records.append(GradeRecord(did, target, 57.0, f"P{pid}", school, "Q1"))
            records.append(GradeRecord(did, rng.choice(graders[2:]),
                                       36.0, f"P{pid}", school, "Q1"))
        else:
            g1, g2 = rng.sample(graders, 2)
            base = float(min(60, max(20, int(rng.gauss(38, 7)))))
            records.append(GradeRecord(did, g1, base, f"P{pid}", school, "Q1"))
            records.append(GradeRecord(did, g2,
                                       min(60.0, base + rng.gauss(0, 2.2)),
                                       f"P{pid}", school, "Q1"))

    cfg = SignalConfig(index_cap=3_000_000)
    pipe = ScreeningPipeline(signal_config=cfg, retain_doc_grams=False)
    t0 = time.perf_counter()
    result = pipe.run(docs, records, 60.0, workers=min(4, os.cpu_count() or 1))
    elapsed = time.perf_counter() - t0

    hit = {v.doc_id for v in result.paper_verdicts
           if v.label in ("suspect", "recheck")}
    print(f"答卷={len(docs)} 评卷记录={len(records)}")
    print(f"耗时={elapsed:.1f}s 吞吐={len(docs) / elapsed:.0f} 份/秒 "
          f"峰值RSS={_peak_rss_mb():.0f}MB")
    print(f"暗号环召回={len(set(ring) & hit)}/12 正常卷误报="
          f"{len(hit - set(ring))} 案件={len(result.cases)} "
          f"聚类={len(result.clusters)} 仲裁={len(result.arbitrated_pairs)}")
    assert len(set(ring) & hit) == 12
    assert not (hit - set(ring))
    return 0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    raise SystemExit(main(n))
