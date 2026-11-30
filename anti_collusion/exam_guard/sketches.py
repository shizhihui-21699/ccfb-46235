"""有界内存的语料频率数据结构。

- CountMinSketch：所有 n-gram 的近似文档频率，内存固定、可分片相加；
  CMS 只会高估不会低估，对"稀有"判定是保守方向（宁可漏掉边界 gram，
  不把常见 gram 误判为稀有），符合证据严谨性。
- RareIndex：只精确留存 DF <= df_cap 的 gram，超出容量即淘汰，
  保证几十万份答卷下内存有上界；生产可换 Redis/LMDB 实现同一接口。
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

# 固定盐值，保证多进程/多次运行哈希一致（绝不能用随机盐，否则分片无法合并）
_HASH_SALTS = (b"examguard-a", b"examguard-b", b"examguard-c", b"examguard-d")


class CountMinSketch:
    """d 行 w 列的 Count-Min Sketch。"""

    def __init__(self, width: int = 2 << 19, depth: int = 4):
        self.width = width
        self.depth = depth
        self.cells = [[0] * width for _ in range(depth)]
        self.total_docs = 0

    def _hashes(self, item: str) -> list[int]:
        key = item.encode("utf-8")
        out = []
        for salt in _HASH_SALTS[: self.depth]:
            h = hashlib.blake2b(key, digest_size=8, salt=salt).digest()
            (val,) = struct.unpack(">Q", h)
            out.append(val % self.width)
        return out

    def add(self, item: str) -> None:
        for row, col in enumerate(self._hashes(item)):
            self.cells[row][col] += 1

    def estimate(self, item: str) -> int:
        return min(self.cells[row][col] for row, col in enumerate(self._hashes(item)))

    def merge(self, other: "CountMinSketch") -> None:
        """分片合并：逐格相加（CMS 的线性性质）。"""
        if self.width != other.width or self.depth != other.depth:
            raise ValueError("草图尺寸不一致，无法合并")
        for r in range(self.depth):
            row_a, row_b = self.cells[r], other.cells[r]
            for c in range(self.width):
                row_a[c] += row_b[c]
        self.total_docs += other.total_docs


@dataclass
class _RareEntry:
    df: int
    docs: list[str] = field(default_factory=list)


class RareIndex:
    """精确稀有 gram 索引，容量有界。

    每条 gram 至多留存 df_cap 个答卷 ID；总条数超过 max_keys 时，
    新 gram 直接拒绝并入并计入 evicted（已在表内的高频 gram 超 df_cap
    则删除其答卷列表，仅保留计数）。
    """

    def __init__(self, df_cap: int = 50, max_keys: int = 2_000_000,
                 doc_list_cap: int = 20):
        self.df_cap = df_cap
        self.max_keys = max_keys
        self.doc_list_cap = doc_list_cap
        self._table: dict[str, _RareEntry] = {}
        self.evicted = 0

    def _sweep_common(self) -> int:
        """容量触顶时清扫 df 已超过 df_cap 的条目（它们永远不会被稀有查询命中）。"""
        doomed = [g for g, e in self._table.items() if e.df > self.df_cap]
        for g in doomed:
            del self._table[g]
        return len(doomed)

    def add(self, gram: str, doc_id: str) -> None:
        entry = self._table.get(gram)
        if entry is None:
            if len(self._table) >= self.max_keys:
                # 先清扫高频条目回收空间，仍不足才淘汰新 gram
                self._sweep_common()
            if len(self._table) >= self.max_keys:
                self.evicted += 1
                return
            self._table[gram] = _RareEntry(1, [doc_id])
            return
        # 已在表内则持续累计真实 df，查询期再按阈值过滤；
        # 否则流行 gram 会在阈值处冻结 df，伪装成稀有片段
        entry.df += 1
        if len(entry.docs) < self.doc_list_cap:
            entry.docs.append(doc_id)

    def df(self, gram: str) -> int | None:
        """返回精确 DF；未留存（已淘汰或从未出现）返回 None。"""
        entry = self._table.get(gram)
        return None if entry is None else entry.df

    def docs(self, gram: str) -> list[str]:
        entry = self._table.get(gram)
        return list(entry.docs) if entry else []

    def rare_grams(self, df_threshold: int) -> list[tuple[str, int, list[str]]]:
        """枚举 DF <= 阈值的全部 (gram, df, doc_ids)。"""
        return [
            (g, e.df, list(e.docs))
            for g, e in self._table.items()
            if e.df <= df_threshold
        ]

    def merge(self, other: "RareIndex") -> None:
        """分片合并：DF 相加、答卷列表拼接后截断。"""
        for gram, o_entry in other._table.items():
            entry = self._table.get(gram)
            if entry is None:
                if len(self._table) >= self.max_keys:
                    self.evicted += 1
                    continue
                self._table[gram] = _RareEntry(
                    o_entry.df, o_entry.docs[: self.doc_list_cap]
                )
                continue
            entry.df += o_entry.df
            room = self.doc_list_cap - len(entry.docs)
            if room > 0:
                entry.docs.extend(o_entry.docs[:room])
        self.evicted += other.evicted
