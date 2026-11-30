"""两遍流式筛查管线与多进程分片。

两遍法：
  Pass 1（O(总字符数)）：逐卷抽 n-gram -> CMS 估频 + 稀有索引 + 错别字台账；
  Pass 2（O(稀有 gram 数)）：并查集聚类、文本分级，再与评卷记录做行为检验融合。
分片：按 doc_id 哈希把答卷分到 worker，各 worker 独立建 CMS/索引，
     主进程合并（CMS 逐格相加、稀有索引 DF 相加，均为线性操作）。
内存有界：CMS 固定 ~4MB（默认宽度），稀有索引有 max_keys 上限，
         几十万份答卷在普通多核机上可于评卷窗口内完成。
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from .behavior import BehaviorAlert, BehaviorScorer, GradeRecord, GraderStats, GapStats
from .graph import CollusionCase, EvidenceFuser, PaperVerdict
from .signals import NgramCollector, SignalConfig, TextFlag


@dataclass
class ScreeningResult:
    clusters: list
    text_flags: list[TextFlag]
    alerts: list[BehaviorAlert]
    grader_stats: list[GraderStats]
    gap_rows: list[GapStats]
    arbitrated_pairs: list
    cases: list[CollusionCase]
    paper_verdicts: list[PaperVerdict]
    n_docs: int = 0
    cms_total_docs: int = 0


def _shard_of(doc_id: str, n_shards: int) -> int:
    h = hashlib.blake2b(doc_id.encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") % n_shards


def _process_shard(batch: list[tuple[str, str]], cfg_kwargs: dict,
                   retain_doc_grams: bool) -> NgramCollector:
    collector = NgramCollector(SignalConfig(**cfg_kwargs),
                               retain_doc_grams=retain_doc_grams)
    for doc_id, text in batch:
        collector.add_document(doc_id, text)
    return collector


class ScreeningPipeline:
    def __init__(self, signal_config: SignalConfig | None = None,
                 behavior_scorer: BehaviorScorer | None = None,
                 fuser: EvidenceFuser | None = None,
                 retain_doc_grams: bool = True):
        """retain_doc_grams=False 启用大规模流式模式（低内存）。"""
        self.signal_config = signal_config or SignalConfig()
        self.scorer = behavior_scorer or BehaviorScorer()
        self.fuser = fuser or EvidenceFuser()
        self.retain_doc_grams = retain_doc_grams

    # ------------------------------------------------------------------ #
    # Pass 1：采集（单机或多进程）
    # ------------------------------------------------------------------ #

    def collect(self, docs: list[tuple[str, str]],
                workers: int = 1) -> NgramCollector:
        if workers <= 1 or len(docs) < 5000:
            collector = NgramCollector(self.signal_config,
                                       self.retain_doc_grams)
            for doc_id, text in docs:
                collector.add_document(doc_id, text)
            return collector

        n_shards = min(workers, 8)
        shards: list[list[tuple[str, str]]] = [[] for _ in range(n_shards)]
        for doc_id, text in docs:
            shards[_shard_of(doc_id, n_shards)].append((doc_id, text))
        cfg_kwargs = dict(self.signal_config.__dict__)
        merged = NgramCollector(self.signal_config, self.retain_doc_grams)
        with ProcessPoolExecutor(max_workers=n_shards) as pool:
            for part in pool.map(_process_shard, shards,
                                 [cfg_kwargs] * n_shards,
                                 [self.retain_doc_grams] * n_shards):
                merged.cms.merge(part.cms)
                merged.index.merge(part.index)
                if self.retain_doc_grams:
                    merged.doc_grams.update(part.doc_grams)
                merged._rare_gram_count_cache = None  # 合并后缓存失效，惰性重算
                merged.typos.update(part.typos)
                merged.n_docs += part.n_docs
        return merged

    # ------------------------------------------------------------------ #
    # Pass 2 + 行为层 + 融合
    # ------------------------------------------------------------------ #

    def run(self, docs: list[tuple[str, str]],
            grade_records: list[GradeRecord], max_score: float,
            workers: int = 1) -> ScreeningResult:
        collector = self.collect(docs, workers=workers)
        clusters = collector.build_clusters()
        flags = collector.build_flags(clusters)
        alerts, gstats, gap_rows, arbitrated = self.scorer.run_all(
            grade_records, clusters, max_score)
        cases, verdicts = self.fuser.fuse(
            flags, clusters, alerts, gstats, gap_rows)
        return ScreeningResult(
            clusters=clusters, text_flags=flags, alerts=alerts,
            grader_stats=gstats, gap_rows=gap_rows,
            arbitrated_pairs=arbitrated, cases=cases,
            paper_verdicts=verdicts, n_docs=collector.n_docs,
            cms_total_docs=collector.cms.total_docs,
        )

    def run_from_files(self, docs_path: str, grades_path: str,
                       max_score: float, out_path: str,
                       workers: int = 1) -> ScreeningResult:
        """jsonl 文件入口：docs 每行 {doc_id, text}，grades 每行 GradeRecord 字段。"""
        from .io_utils import read_jsonl, write_jsonl

        docs = [(r["doc_id"], r["text"]) for r in read_jsonl(docs_path)]
        records = [
            GradeRecord(doc_id=r["doc_id"], grader_id=r["grader_id"],
                        score=float(r["score"]), pair_id=r.get("pair_id"),
                        school_id=r.get("school_id"),
                        question_id=r.get("question_id"))
            for r in read_jsonl(grades_path)
        ]
        result = self.run(docs, records, max_score, workers=workers)
        write_jsonl(out_path, [
            {"case_id": c.case_id, "severity": c.severity,
             "cluster_id": c.cluster_id, "doc_ids": c.doc_ids,
             "grader_ids": c.grader_ids, "title": c.title,
             "evidence": c.evidence, "suggested_action": c.suggested_action}
            for c in result.cases
        ])
        return result
