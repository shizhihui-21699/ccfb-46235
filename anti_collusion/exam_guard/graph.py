"""证据融合层：把文本信号与评卷行为拼成可复核的"串通线索案件"。

融合规则全部显式编码，不做黑箱打分；每个案件带完整证据链：
共享片段原文、错字签名、富集效应量、p/q 值、涉及答卷与分数。
系统只输出线索与建议动作，定性必须由人工仲裁委员会完成。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .behavior import BehaviorAlert, GapStats, GraderStats


@dataclass
class CollusionCase:
    case_id: str
    severity: str                        # confirmed_suspect / recheck / monitor
    cluster_id: str | None
    doc_ids: list[str]
    grader_ids: list[str]
    title: str
    evidence: list[str]
    raw_alerts: list[dict] = field(default_factory=list)
    suggested_action: str = ""


@dataclass
class PaperVerdict:
    doc_id: str
    label: str                           # suspect / recheck / monitor / clean
    case_ids: list[str]
    reasons: list[str]


class EvidenceFuser:
    def __init__(self,
                 enrich_q_cut: float = 0.05,
                 enrich_effect_cut: float = 0.20,
                 concentration_q_cut: float = 0.05):
        self.enrich_q_cut = enrich_q_cut
        self.enrich_effect_cut = enrich_effect_cut
        self.concentration_q_cut = concentration_q_cut

    def fuse(self, text_flags: list, clusters: list,
             alerts: list[BehaviorAlert],
             grader_stats: list[GraderStats],
             gap_rows: list[GapStats]) -> tuple[list[CollusionCase], list[PaperVerdict]]:
        cluster_by_id = {c.cluster_id: c for c in clusters}
        flags_by_doc = {f.doc_id: f for f in text_flags}
        cases: list[CollusionCase] = []
        seq = 0

        def new_id() -> str:
            nonlocal seq
            seq += 1
            return f"CASE-{seq:04d}"

        # 1) 文本聚类 × 评卷员富集/集中度：串通主案
        for cl in clusters:
            related = [a for a in alerts
                       if a.cluster_id == cl.cluster_id
                       and a.alert_type in ("enrichment", "concentration")]
            if not related:
                continue
            for grader in sorted({a.grader_id for a in related}):
                grader_alerts = [a for a in related if a.grader_id == grader]
                enrich = next((a for a in grader_alerts
                               if a.alert_type == "enrichment"), None)
                conc = next((a for a in grader_alerts
                             if a.alert_type == "concentration"), None)
                text_level = max(
                    (f.level for f in text_flags if f.cluster_id == cl.cluster_id),
                    key=lambda lv: {"high": 3, "medium": 2, "observation": 1}[lv],
                    default="observation",
                )

                strong_enrich = (
                    enrich is not None
                    and enrich.q_value <= self.enrich_q_cut
                    and enrich.effect >= self.enrich_effect_cut
                )
                strong_conc = (
                    conc is not None and conc.q_value <= self.concentration_q_cut
                )
                if strong_enrich and (text_level in ("high", "medium") or strong_conc):
                    severity = "confirmed_suspect"
                    action = "暂停该评卷员与该考点相关答卷的分发；案件与原始答卷送仲裁委员会复核"
                elif strong_enrich or (strong_conc and text_level in ("high", "medium")):
                    severity = "recheck"
                    action = "相关答卷全部三评/仲裁，评卷员纳入重点质检名单"
                else:
                    severity = "monitor"
                    action = "持续监控，不中断评卷流程"

                evidence = [
                    f"文本聚类 {cl.cluster_id}：{len(cl.doc_ids)} 份答卷共享 "
                    f"{len(cl.shared_grams)} 个稀有片段、"
                    f"{len(cl.shared_typo_signatures)} 个共享错字签名",
                    f"共享片段样例：{[g for g, _ in cl.shared_grams[:5]]}",
                ]
                if cl.shared_typo_signatures:
                    evidence.append(f"共享错字：{cl.shared_typo_signatures}")
                for a in grader_alerts:
                    evidence.append(
                        f"{a.alert_type}: {a.grader_id} 效应={a.effect:.3f} "
                        f"p={a.p_value:.2e} q={a.q_value:.2e} 明细={a.detail}"
                    )
                cases.append(CollusionCase(
                    case_id=new_id(), severity=severity,
                    cluster_id=cl.cluster_id, doc_ids=list(cl.doc_ids),
                    grader_ids=[grader],
                    title=f"聚类 {cl.cluster_id} 与评卷员 {grader} 的打分关联线索",
                    evidence=evidence,
                    raw_alerts=[asdict(a) for a in grader_alerts],
                    suggested_action=action,
                ))

        # 2) 无行为印证的强文本聚类：仍需复查（暗号可能尚未兑现高分）
        covered_clusters = {c.cluster_id for c in cases}
        for cl in clusters:
            if cl.cluster_id in covered_clusters:
                continue
            level = max((f.level for f in text_flags if f.cluster_id == cl.cluster_id),
                        default="observation")
            if level in ("high", "medium"):
                cases.append(CollusionCase(
                    case_id=new_id(), severity="recheck",
                    cluster_id=cl.cluster_id, doc_ids=list(cl.doc_ids),
                    grader_ids=[],
                    title=f"聚类 {cl.cluster_id} 文本共振（暂无打分异常印证）",
                    evidence=[
                        f"{len(cl.doc_ids)} 份答卷共享稀有片段："
                        f"{[g for g, _ in cl.shared_grams[:5]]}",
                        f"共享错字：{cl.shared_typo_signatures}",
                        "尚未发现评卷端富集，先冻结相关答卷分数待人工比对原文",
                    ],
                    suggested_action="调阅原卷人工确认是否同出一源（考场邻座/夹带）",
                ))

        # 3) 纯行为线索：宽松度极端 + 分差单边偏高
        for a in alerts:
            if a.alert_type == "leniency" and a.q_value <= 0.05:
                cases.append(CollusionCase(
                    case_id=new_id(), severity="monitor",
                    cluster_id=None, doc_ids=[], grader_ids=[a.grader_id],
                    title=f"评卷员 {a.grader_id} 宽松度极端",
                    evidence=[f"leniency: z={a.effect:.2f} q={a.q_value:.2e} "
                              f"明细={a.detail}"],
                    raw_alerts=[asdict(a)],
                    suggested_action="提高该评卷员质检抽样比例，复核其近期高分卷",
                ))
            if a.alert_type == "gap_bias" and a.q_value <= 0.05:
                cases.append(CollusionCase(
                    case_id=new_id(), severity="recheck",
                    cluster_id=None, doc_ids=[], grader_ids=[a.grader_id],
                    title=f"评卷员 {a.grader_id} 双评系统性高于对侧",
                    evidence=[f"gap_bias: 偏高率={a.effect:.3f} q={a.q_value:.2e} "
                              f"明细={a.detail}"],
                    raw_alerts=[asdict(a)],
                    suggested_action="其参与的高分双评全部回查，必要时三评",
                ))

        # 4) 汇总到答卷级标签
        rank = {"confirmed_suspect": 3, "recheck": 2, "monitor": 1}
        paper_map: dict[str, PaperVerdict] = {}
        for case in cases:
            label = {"confirmed_suspect": "suspect", "recheck": "recheck",
                     "monitor": "monitor"}[case.severity]
            for doc in case.doc_ids:
                verdict = paper_map.setdefault(
                    doc, PaperVerdict(doc, "clean", [], []))
                verdict.case_ids.append(case.case_id)
                verdict.reasons.append(case.title)
                if rank[case.severity] > rank.get(
                        {"suspect": "confirmed_suspect", "recheck": "recheck",
                         "monitor": "monitor", "clean": "monitor"}[verdict.label],
                        0):
                    verdict.label = label
        # 观察级（单卷稀有特征）单独落 monitor
        for flag in text_flags:
            if flag.level == "observation" and flag.doc_id not in paper_map:
                paper_map[flag.doc_id] = PaperVerdict(
                    flag.doc_id, "monitor", [], flag.reasons)
        return cases, sorted(paper_map.values(), key=lambda v: v.doc_id)
