"""文本信号层：第一遍采集 + 稀有片段聚类 + 文本侧风险分级。

分级原则（判据透明、可向纪检/仲裁委员会解释）：
- high   ：>=3 份答卷共享"极稀有长片段"组合，或共享同一约定错字；
- medium ：2 份答卷共享极稀有长片段，或多人共享错字事件；
- observation：单卷含多个极稀有片段但无他人共振——只存线索不定性，
  单人无法构成"串通"，必须等行为侧或后续新答卷印证。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .sketches import CountMinSketch, RareIndex
from .textproc import (
    TypoEvent,
    detect_typos,
    document_ngrams,
    normalize_text,
    typo_context_ngrams,
)


@dataclass
class SignalConfig:
    n_min: int = 4
    n_max: int = 8
    rare_df: int = 20              # CMS 口径的稀有阈值
    cluster_df: int = 20           # 进入并查集聚类的 DF 上限
    high_long_len: int = 5         # 高风险长片段最小长度
    high_long_df: int = 10
    very_rare_len: int = 6
    very_rare_df: int = 5
    singleton_rare_df: int = 2
    singleton_min_hits: int = 5
    cms_width: int = 2 << 19
    cms_depth: int = 4
    index_cap: int = 2_000_000
    doc_typo_cap: int = 40


@dataclass
class Cluster:
    cluster_id: str
    doc_ids: list[str]
    shared_grams: list[tuple[str, int]]     # (gram, df)
    shared_typo_signatures: list[str]
    max_df: int
    min_gram_len: int
    per_doc_rare_counts: dict[str, int]


@dataclass
class TextFlag:
    doc_id: str
    level: str                               # high / medium / observation
    cluster_id: str | None
    reasons: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class NgramCollector:
    """第一遍流式采集器：CMS 估频 + 稀有索引 + 错别字台账。

    retain_doc_grams=False 时进入大规模流式模式：不留存每卷全量 gram 集合，
    每卷稀有计数改由稀有索引反演（索引已保存每个稀有 gram 的答卷列表，
    且 doc_list_cap 覆盖全部稀有阈值，信息无损），内存只随稀有 gram 数增长。
    """

    def __init__(self, config: SignalConfig | None = None,
                 retain_doc_grams: bool = True):
        self.cfg = config or SignalConfig()
        self.retain_doc_grams = retain_doc_grams
        list_cap = max(self.cfg.cluster_df, self.cfg.rare_df,
                       self.cfg.singleton_rare_df) + 10
        self.cms = CountMinSketch(self.cfg.cms_width, self.cfg.cms_depth)
        self.index = RareIndex(df_cap=self.cfg.cluster_df,
                               max_keys=self.cfg.index_cap,
                               doc_list_cap=list_cap)
        self.doc_grams: dict[str, set[str]] = {}
        self._rare_gram_count_cache: dict[str, int] | None = None
        self.typos: dict[str, list[TypoEvent]] = {}
        self.n_docs = 0

    def add_document(self, doc_id: str, raw_text: str) -> None:
        cfg = self.cfg
        text = normalize_text(raw_text)
        grams = document_ngrams(text, cfg.n_min, cfg.n_max)

        # 错别字事件：签名与上下文窗口同样进入频率统计
        events = detect_typos(text)[: cfg.doc_typo_cap]
        self.typos[doc_id] = events
        for ev in events:
            grams.add(ev.signature)
            grams |= typo_context_ngrams(text, ev)

        if self.retain_doc_grams:
            self.doc_grams[doc_id] = grams
        for gram in grams:
            self.cms.add(gram)
            # 全量入精确索引：真实 df 在查询期按阈值过滤，
            # 避免插入期频率冻结导致流行片段被误判为稀有
            self.index.add(gram, doc_id)
        self.cms.total_docs += 1
        self.n_docs += 1

    def rare_gram_counts(self) -> dict[str, int]:
        """按最终真实 df 统计每卷的稀有 gram 数（惰性计算并缓存）。"""
        if self._rare_gram_count_cache is not None:
            return self._rare_gram_count_cache
        cfg = self.cfg
        if self.retain_doc_grams:
            rare_set = {g for g, df, _ in self.index.rare_grams(cfg.rare_df)}
            counts = {doc: len(grams & rare_set)
                      for doc, grams in self.doc_grams.items()}
        else:
            # 流式模式：由稀有索引反演（doc_list_cap >= rare_df，答卷无截断）
            counts: dict[str, int] = {}
            for _, df, docs in self.index.rare_grams(cfg.rare_df):
                for doc in docs:
                    counts[doc] = counts.get(doc, 0) + 1
        self._rare_gram_count_cache = counts
        return counts

    @property
    def rare_gram_count(self) -> dict[str, int]:
        return self.rare_gram_counts()

    # ------------------------------------------------------------------ #
    # 第二遍：聚类与分级
    # ------------------------------------------------------------------ #

    def build_clusters(self) -> list[Cluster]:
        cfg = self.cfg
        uf = _UnionFind()
        gram_docs: dict[str, list[str]] = {}
        gram_df: dict[str, int] = {}

        for gram, df, docs in self.index.rare_grams(cfg.cluster_df):
            if len(docs) < 2:
                continue
            gram_docs[gram] = docs
            gram_df[gram] = df
            first = docs[0]
            for other in docs[1:]:
                uf.union(first, other)

        groups: dict[str, list[str]] = {}
        for doc in uf.parent:
            groups.setdefault(uf.find(doc), []).append(doc)

        clusters: list[Cluster] = []
        for idx, (_, members) in enumerate(sorted(groups.items(),
                                                  key=lambda kv: -len(kv[1]))):
            members.sort()
            member_set = set(members)
            shared: list[tuple[str, int]] = []
            for gram, docs in gram_docs.items():
                if member_set.issuperset(docs) or (
                    len(set(docs) & member_set) >= 2 and gram_df[gram] <= cfg.cluster_df
                ):
                    shared.append((gram, gram_df[gram]))
            shared.sort(key=lambda kv: (kv[1], -len(kv[0])))

            typo_sigs: set[str] = set()
            per_doc_rare: dict[str, int] = {}
            rare_counts = self.rare_gram_counts()
            for doc in members:
                per_doc_rare[doc] = rare_counts.get(doc, 0)
                for ev in self.typos.get(doc, []):
                    # 至少两名成员共用同一错字签名才算共享
                    users = [d for d in members
                             if any(e.signature == ev.signature
                                    for e in self.typos.get(d, []))]
                    if len(users) >= 2:
                        typo_sigs.add(ev.signature)

            if not shared and not typo_sigs:
                continue
            clusters.append(Cluster(
                cluster_id=f"C{idx:04d}",
                doc_ids=members,
                shared_grams=shared[:30],
                shared_typo_signatures=sorted(typo_sigs),
                max_df=max((df for _, df in shared), default=0),
                min_gram_len=min((len(g) for g, _ in shared), default=99),
                per_doc_rare_counts=per_doc_rare,
            ))
        return clusters

    def build_flags(self, clusters: list[Cluster]) -> list[TextFlag]:
        cfg = self.cfg
        flags: list[TextFlag] = []
        clustered: set[str] = set()

        for cl in clusters:
            long_very_rare = [g for g, df in cl.shared_grams
                              if len(g) >= cfg.high_long_len and df <= cfg.high_long_df]
            extreme = [g for g, df in cl.shared_grams
                       if len(g) >= cfg.very_rare_len and df <= cfg.very_rare_df]
            level, reasons = None, []

            if len(cl.doc_ids) >= 3 and (len(long_very_rare) >= 2
                                         or cl.shared_typo_signatures):
                level = "high"
                reasons.append("3份以上答卷共享多个极稀有长片段"
                               if len(long_very_rare) >= 2
                               else "多份答卷共享同一约定错字")
            elif len(cl.doc_ids) >= 2 and (extreme or cl.shared_typo_signatures):
                level = "medium"
                reasons.append("2份答卷共享极稀有长片段" if extreme
                               else "多名考生出现同一错字事件")
            else:
                level = "observation"
                reasons.append("共享稀有片段但强度未达中风险阈值")

            for doc in cl.doc_ids:
                clustered.add(doc)
                flags.append(TextFlag(
                    doc_id=doc, level=level, cluster_id=cl.cluster_id,
                    reasons=reasons,
                    evidence={
                        "cluster_size": len(cl.doc_ids),
                        "shared_grams": cl.shared_grams[:8],
                        "shared_typos": cl.shared_typo_signatures,
                        "per_doc_rare_counts": cl.per_doc_rare_counts,
                    },
                ))

        # 单卷观察线索：无共振不定性
        rare_counts = self.rare_gram_counts()
        if self.retain_doc_grams:
            def _singleton_grams(doc: str) -> list[str]:
                own = self.doc_grams.get(doc, set())
                return [g for g in own
                        if self.cms.estimate(g) <= cfg.singleton_rare_df]
        else:
            # 流式模式：直接从索引取该卷涉及的极稀有 gram
            inverted: dict[str, list[str]] = {}
            for gram, df, docs in self.index.rare_grams(cfg.singleton_rare_df):
                for doc in docs:
                    inverted.setdefault(doc, []).append(gram)

            def _singleton_grams(doc: str) -> list[str]:
                return inverted.get(doc, [])

        for doc, hits in rare_counts.items():
            if doc in clustered:
                continue
            singleton_grams = _singleton_grams(doc)
            if hits >= cfg.singleton_min_hits and len(singleton_grams) >= cfg.singleton_min_hits:
                flags.append(TextFlag(
                    doc_id=doc, level="observation", cluster_id=None,
                    reasons=["单卷含多个极稀有片段，暂无他人共振，留观待印证"],
                    evidence={"rare_gram_count": hits,
                              "sample_grams": sorted(singleton_grams)[:8]},
                ))
        return flags
