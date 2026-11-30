#!/usr/bin/env python3
"""端到端演示：合成数据 -> 筛查 -> 分发引擎联动 -> 中文报告。

运行（在 anti_collusion/ 目录下）：
    python3 -I demo/run_demo.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exam_guard.assignment import (  # noqa: E402
    AntiCollusionDispatcher,
    GraderProfile,
    PaperTask,
)
from exam_guard.pipeline import ScreeningPipeline  # noqa: E402
from sim.synthetic import build_dataset  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    data = build_dataset()
    print("=" * 72)
    print("阅卷防串通筛查系统 · 端到端演示")
    print("=" * 72)
    print(f"答卷 {len(data.docs)} 份，评卷记录 {len(data.records)} 条，"
          f"满分 {data.max_score:.0f}")
    print(f"真值（演示可见，生产环境侦查前未知）：")
    print(f"  暗号环1（约定句子）: {len(data.truth_ring_docs['phrase'])} 份 -> "
          f"{data.truth_ring_grader['phrase']}")
    print(f"  暗号环2（约定错字）: {len(data.truth_ring_docs['typo'])} 份 -> "
          f"{data.truth_ring_grader['typo']}")
    print(f"  宽松评卷员（无文本信号）: {data.lenient_grader}")

    pipeline = ScreeningPipeline()
    result = pipeline.run(data.docs, data.records, data.max_score, workers=1)
    elapsed = time.perf_counter() - t0

    print("\n" + "-" * 72)
    print(f"一、文本信号：{len(result.clusters)} 个共享聚类，"
          f"{len(result.text_flags)} 条文本标记（耗时 {elapsed:.1f}s）")
    for cl in result.clusters:
        print(f"  [{cl.cluster_id}] 成员 {len(cl.doc_ids)} 份 {cl.doc_ids}")
        print(f"      共享片段: {[g for g, _ in cl.shared_grams[:4]]}")
        if cl.shared_typo_signatures:
            print(f"      共享错字: {cl.shared_typo_signatures}")

    print("\n二、行为检验告警（BH-FDR 校正后 q<0.05）：")
    for a in result.alerts:
        if a.q_value <= 0.05:
            print(f"  [{a.alert_type}] {a.grader_id} "
                  f"{a.cluster_id or ''} 效应={a.effect:.3f} "
                  f"p={a.p_value:.2e} q={a.q_value:.2e} {a.detail}")

    print("\n三、仲裁双评（分差超阈值）：")
    for doc_id, pair_id, gap in result.arbitrated_pairs[:8]:
        print(f"  {doc_id} {pair_id} 分差={gap:.1f}")
    print(f"  共 {len(result.arbitrated_pairs)} 份触发三评/仲裁")

    print("\n四、融合输出案件：")
    for case in result.cases:
        print(f"  {case.case_id} [{case.severity}] {case.title}")
        for line in case.evidence:
            print(f"      · {line}")
        print(f"      建议: {case.suggested_action}")

    # 命中率自查（仅演示/评估用）
    print("\n五、对照真值的召回情况：")
    suspect_docs = {v.doc_id for v in result.paper_verdicts
                    if v.label in ("suspect", "recheck")}
    for ring, ids in data.truth_ring_docs.items():
        hit = len(set(ids) & suspect_docs)
        print(f"  {ring} 环召回 {hit}/{len(ids)}")
    flagged_graders = {g for c in result.cases for g in c.grader_ids}
    for ring, gid in data.truth_ring_grader.items():
        print(f"  {ring} 环评卷员 {gid} 命中: {gid in flagged_graders}")
    print(f"  宽松评卷员 {data.lenient_grader} 产生行为告警: "
          f"{data.lenient_grader in flagged_graders}")
    clean = [v for v in result.paper_verdicts if v.label == "clean"]
    print(f"  答卷级标签分布: "
          f"{ {lab: sum(1 for v in result.paper_verdicts if v.label == lab) for lab in ('suspect','recheck','monitor','clean')} }")

    # ------------------------------------------------------------------ #
    # 分发引擎联动
    # ------------------------------------------------------------------ #
    print("\n" + "-" * 72)
    print("六、防串通分发引擎联动")
    dispatch = AntiCollusionDispatcher(secret_key=b"demo-key-change-in-prod")
    schools = [f"SC{i}" for i in range(8)]
    for i in range(16):
        dispatch.register_grader(GraderProfile(
            grader_id=f"G{i // 2}-{i % 2}",
            question_ids={"Q1"}, school_id=schools[i // 2],
            group_id=f"GRP{i // 2}"))

    before = dispatch.dispatch(PaperTask("D-TEST-1", "Q1", "SC9"))
    print(f"  常规双评: {[(a.grader_id, a.round_no) for a in before]}")

    flagged = {g for c in result.cases
               if c.severity in ("confirmed_suspect", "recheck")
               for g in c.grader_ids}
    dispatch.update_risk_flags(flagged)
    risky_cluster = next((c.cluster_id for c in result.clusters
                          if set(c.doc_ids) & set(data.truth_ring_docs["phrase"])), None)
    after = dispatch.dispatch(PaperTask(
        "D-TEST-2", "Q1", "SC9", cluster_id=risky_cluster,
        force_third_review=True))
    print(f"  标记评卷员 {sorted(flagged)} 退出随机池")
    print(f"  可疑卷强制三评: {[(a.grader_id, a.round_no) for a in after]}")
    assert all(a.grader_id not in flagged for a in after)

    canary = dispatch.submit_canary(after[0].grader_id, "CANARY-1",
                                    expected=42.0, actual=55.0, max_score=60.0)
    print(f"  金丝雀卷偏差 {canary.deviation:.2%} -> "
          f"{'告警并停用该评卷员' if canary.deviation > dispatch.canary_tol else '通过'}")

    override = dispatch.manual_override(
        PaperTask("D-TEST-3", "Q1", "SC9"), after[0].grader_id,
        operator_id="OP01", approver_id="AP02", reason_code="RECHECK_REQUEST")
    print(f"  双人授权覆写留痕: {override.grader_id}（审计链 "
          f"{'完整' if dispatch.verify_chain() else '异常'}，共 {len(dispatch.audit_log)} 条）")

    print("\n完成。系统输出均为线索，最终定性以仲裁委员会复核为准。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
