"""评卷行为层：宽松度、双评分差、聚类高分富集、分发集中度。

所有检验只输出 p 值与效应量，是否成案由 graph 层按显式规则融合，
保证每条线索都能回溯到原始分数与计算过程。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .stats import bh_fdr, binom_sf, chi2_sf, hypergeom_sf, norm_sf, quantile


@dataclass
class GradeRecord:
    """单条评卷记录。pair_id 相同的两条记录构成一次双评。"""

    doc_id: str
    grader_id: str
    score: float
    pair_id: str | None = None
    school_id: str | None = None
    question_id: str | None = None


@dataclass
class GraderStats:
    grader_id: str
    n: int
    mean_score: float
    high_rate: float                 # EB 收缩后的高分级比率
    leniency_z: float
    leniency_p: float
    school_share_max: tuple[str, float] | None  # (school_id, 占比)


@dataclass
class GapStats:
    grader_id: str
    n_pairs: int
    mean_gap: float
    high_gap_rate: float             # 该评卷员参与的双评中触发仲裁的比例
    one_sided_high_rate: float       # 其分数高于对侧的比例
    one_sided_p: float


@dataclass
class BehaviorAlert:
    alert_type: str                  # enrichment / concentration / gap_bias / leniency
    grader_id: str
    cluster_id: str | None
    effect: float
    p_value: float
    q_value: float = 1.0
    detail: dict = field(default_factory=dict)


class BehaviorScorer:
    def __init__(self, high_score_threshold: float | None = None,
                 gap_arbitration: float = 0.15,
                 leniency_z_cut: float = 3.0,
                 high_rate_floor_n: int = 30):
        """
        high_score_threshold: 高分线（None 时按全局 80 分位自动取）。
        gap_arbitration: 双评分差占满分比例超过该值即进仲裁（叠加 p99 兜底）。
        """
        self.high_score_threshold = high_score_threshold
        self.gap_arbitration = gap_arbitration
        self.leniency_z_cut = leniency_z_cut
        self.high_rate_floor_n = high_rate_floor_n

    # ------------------------------------------------------------------ #
    # 宽松度：EB 收缩的高分级比率 + 全局 z 分
    # ------------------------------------------------------------------ #

    def grader_stats(self, records: list[GradeRecord],
                     max_score: float) -> list[GraderStats]:
        threshold = (self.high_score_threshold
                     if self.high_score_threshold is not None
                     else quantile(sorted(r.score for r in records), 0.8))
        by_grader: dict[str, list[GradeRecord]] = {}
        for rec in records:
            by_grader.setdefault(rec.grader_id, []).append(rec)

        global_high = sum(1 for r in records if r.score >= threshold) / max(1, len(records))
        # 贝叶斯先验强度：评卷量中位数（收缩到全局比率的权重）
        prior_n = sorted(len(v) for v in by_grader.values())[len(by_grader) // 2] \
            if by_grader else 1.0

        rows: list[GraderStats] = []
        rates: list[float] = []
        for grader, recs in by_grader.items():
            highs = sum(1 for r in recs if r.score >= threshold)
            shrunk = (highs + prior_n * global_high) / (len(recs) + prior_n)
            rates.append(shrunk)
        mean_rate = sum(rates) / len(rates)
        sd_rate = math.sqrt(sum((x - mean_rate) ** 2 for x in rates) / max(1, len(rates) - 1)) \
            if len(rates) > 1 else 1e-9

        for (grader, recs), shrunk in zip(by_grader.items(), rates):
            z = (shrunk - mean_rate) / max(sd_rate, 1e-9)
            school_counts: dict[str, int] = {}
            for r in recs:
                if r.school_id:
                    school_counts[r.school_id] = school_counts.get(r.school_id, 0) + 1
            top_school = max(school_counts.items(), key=lambda kv: kv[1]) \
                if school_counts else None
            rows.append(GraderStats(
                grader_id=grader, n=len(recs),
                mean_score=sum(r.score for r in recs) / len(recs),
                high_rate=shrunk, leniency_z=z, leniency_p=norm_sf(z),
                school_share_max=(top_school[0], top_school[1] / len(recs))
                if top_school else None,
            ))
        rows.sort(key=lambda s: -s.leniency_z)
        return rows

    def leniency_alerts(self, stats: list[GraderStats]) -> list[BehaviorAlert]:
        return [
            BehaviorAlert(
                alert_type="leniency", grader_id=s.grader_id, cluster_id=None,
                effect=s.leniency_z, p_value=s.leniency_p,
                detail={"n": s.n, "shrunk_high_rate": round(s.high_rate, 4),
                        "mean_score": round(s.mean_score, 2)},
            )
            for s in stats
            if s.n >= self.high_rate_floor_n and s.leniency_z >= self.leniency_z_cut
        ]

    # ------------------------------------------------------------------ #
    # 双评分差：仲裁阈值、p99 兜底、单边偏高
    # ------------------------------------------------------------------ #

    def gap_analysis(self, records: list[GradeRecord],
                     max_score: float) -> tuple[list[GapStats], list[tuple[str, str, float]]]:
        pairs: dict[str, list[GradeRecord]] = {}
        for rec in records:
            if rec.pair_id is not None:
                pairs.setdefault(rec.pair_id, []).append(rec)
        double = [v for v in pairs.values() if len(v) == 2]

        abs_gaps = [abs(a.score - b.score) for a, b in
                    (v[:2] for v in double)]
        p99 = quantile(sorted(abs_gaps), 0.99)
        tol = max(self.gap_arbitration * max_score, 1.0)
        arbitration_cut = max(tol, p99)
        arbitrated = [(a.doc_id, a.pair_id, abs(a.score - b.score))
                      for a, b in (v[:2] for v in double)
                      if abs(a.score - b.score) >= arbitration_cut]

        per_grader: dict[str, dict[str, float]] = {}
        for recs in double:
            a, b = recs[0], recs[1]
            gap = abs(a.score - b.score)
            flag = gap >= arbitration_cut
            for rec, other in ((a, b), (b, a)):
                bucket = per_grader.setdefault(
                    rec.grader_id,
                    {"n": 0, "gap_sum": 0.0, "high_gap": 0, "up": 0})
                bucket["n"] += 1
                bucket["gap_sum"] += gap
                bucket["high_gap"] += int(flag)
                bucket["up"] += int(rec.score > other.score)

        rows: list[GapStats] = []
        for grader, bk in per_grader.items():
            n = int(bk["n"])
            up_rate = bk["up"] / n
            # 备择假设：该评卷员系统性高于对侧（P=0.5 的二项检验）
            p_one = binom_sf(n, 0.5, bk["up"]) if n >= 20 else 1.0
            rows.append(GapStats(
                grader_id=grader, n_pairs=n,
                mean_gap=bk["gap_sum"] / n,
                high_gap_rate=bk["high_gap"] / n,
                one_sided_high_rate=up_rate, one_sided_p=p_one,
            ))
        rows.sort(key=lambda g: -g.one_sided_high_rate)
        return rows, arbitrated

    def gap_alerts(self, gap_rows: list[GapStats]) -> list[BehaviorAlert]:
        out = []
        for g in gap_rows:
            if g.one_sided_p < 0.01 and g.one_sided_high_rate >= 0.65:
                out.append(BehaviorAlert(
                    alert_type="gap_bias", grader_id=g.grader_id, cluster_id=None,
                    effect=g.one_sided_high_rate, p_value=g.one_sided_p,
                    detail={"n_pairs": g.n_pairs,
                            "high_gap_rate": round(g.high_gap_rate, 4),
                            "mean_gap": round(g.mean_gap, 3)},
                ))
        return out

    # ------------------------------------------------------------------ #
    # 聚类答卷在评卷员名下的高分富集（核心串通检验）
    # ------------------------------------------------------------------ #

    def enrichment_test(self, records: list[GradeRecord],
                        clusters: list,
                        high_threshold: float) -> list[BehaviorAlert]:
        """超几何检验：某评卷员名下"聚类答卷且高分"是否异常多。"""
        alerts: list[BehaviorAlert] = []
        doc_to_cluster = {doc: cl.cluster_id
                          for cl in clusters for doc in cl.doc_ids}
        by_grader: dict[str, list[GradeRecord]] = {}
        for rec in records:
            by_grader.setdefault(rec.grader_id, []).append(rec)

        for grader, recs in by_grader.items():
            n = len(recs)
            if n < self.high_rate_floor_n:
                continue
            for cl in clusters:
                member_set = set(cl.doc_ids)
                in_cluster = [r for r in recs if r.doc_id in member_set]
                k = len(in_cluster)
                if k < 3:  # 小样本不检验，防止偶然共现刷屏
                    continue
                k_high = sum(1 for r in in_cluster if r.score >= high_threshold)
                # N=全部记录数, K=聚类答卷总数, n=该评卷员评阅数, k=其中聚类数
                n_pop = len(records)
                n_good = sum(1 for r in records if r.doc_id in member_set)
                p_enrich = hypergeom_sf(n_pop, n_good, n, k)
                other = [r for r in recs if r.doc_id not in member_set]
                base = (sum(1 for r in other if r.score >= high_threshold)
                        / max(1, len(other)))
                cluster_rate = k_high / k
                alerts.append(BehaviorAlert(
                    alert_type="enrichment", grader_id=grader,
                    cluster_id=cl.cluster_id, effect=cluster_rate - base,
                    p_value=p_enrich,
                    detail={"cluster_papers_at_grader": k,
                            "cluster_high_rate": round(cluster_rate, 3),
                            "baseline_high_rate": round(base, 3),
                            "n_grader": n},
                ))
        return alerts

    # ------------------------------------------------------------------ #
    # 分发集中度：评卷员-学校（或评卷员-聚类）卡方检验
    # ------------------------------------------------------------------ #

    def concentration_test(self, records: list[GradeRecord],
                           clusters: list) -> list[BehaviorAlert]:
        doc_to_cluster = {doc: cl.cluster_id
                          for cl in clusters for doc in cl.doc_ids}
        by_grader: dict[str, list[GradeRecord]] = {}
        for rec in records:
            by_grader.setdefault(rec.grader_id, []).append(rec)

        cluster_sizes = {cl.cluster_id: len(cl.doc_ids) for cl in clusters}
        total = len(records)
        alerts: list[BehaviorAlert] = []
        for grader, recs in by_grader.items():
            n = len(recs)
            if n < self.high_rate_floor_n or not clusters:
                continue
            counts: dict[str, int] = {}
            for r in recs:
                cid = doc_to_cluster.get(r.doc_id)
                if cid:
                    counts[cid] = counts.get(cid, 0) + 1
            if not counts:
                continue
            stat = 0.0
            for cid, cnt in counts.items():
                expected = n * cluster_sizes[cid] / total
                if expected >= 1.0:
                    stat += (cnt - expected) ** 2 / expected
            # 自由度不足时卡方近似不可靠，跳过（富集检验已覆盖主要场景）
            if stat <= 0 or len(counts) < 2:
                continue
            p_val = chi2_sf(stat, df=len(counts) - 1)
            top_cid, top_cnt = max(counts.items(), key=lambda kv: kv[1])
            alerts.append(BehaviorAlert(
                alert_type="concentration", grader_id=grader,
                cluster_id=top_cid, effect=top_cnt / n, p_value=p_val,
                detail={"chi2": round(stat, 2), "df": len(counts) - 1,
                        "cluster_counts": counts},
            ))
        return alerts

    def run_all(self, records: list[GradeRecord], clusters: list,
                max_score: float) -> tuple[list[BehaviorAlert], list[GraderStats],
                                            list[GapStats], list]:
        stats = self.grader_stats(records, max_score)
        gap_rows, arbitrated = self.gap_analysis(records, max_score)
        threshold = (self.high_score_threshold
                     if self.high_score_threshold is not None
                     else quantile(sorted(r.score for r in records), 0.8))
        alerts = (self.leniency_alerts(stats)
                  + self.gap_alerts(gap_rows)
                  + self.enrichment_test(records, clusters, threshold)
                  + self.concentration_test(records, clusters))
        # 分族 BH 校正：同族检验共享备择假设，校正后才有横向可比性
        for family in ("enrichment", "concentration", "gap_bias", "leniency"):
            idxs = [i for i, a in enumerate(alerts) if a.alert_type == family]
            if not idxs:
                continue
            qvals = bh_fdr([alerts[i].p_value for i in idxs])
            for i, q in zip(idxs, qvals):
                alerts[i].q_value = q
        return alerts, stats, gap_rows, arbitrated
