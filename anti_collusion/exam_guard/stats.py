"""统计工具：正态生存函数、超几何/二项精确检验、卡方生存函数、BH-FDR。

全部基于 math 标准库实现，避免 scipy/numpy 依赖，便于内网部署。
所有检验均为单侧（富集方向），符合舞弊筛查的备择假设方向。
"""

from __future__ import annotations

import math
from typing import Sequence


def norm_sf(z: float) -> float:
    """标准正态上侧概率 P(Z >= z)。"""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _logcomb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_sf(n_pop: int, n_good: int, n_draw: int, k_obs: int) -> float:
    """超几何分布上侧概率 P(X >= k_obs)。

    n_pop  总体 N，n_good 总体中"成功"数 K，
    n_draw 抽样数 n，k_obs 观测成功数 k。
    大总体时自动退化为二项近似（n/N 很小时误差可忽略）。
    """
    if k_obs <= 0:
        return 1.0
    hi = min(n_draw, n_good)
    if k_obs > hi:
        return 0.0
    # 大总体走二项近似，避免超大组合数迭代
    if n_pop > 50_000:
        return binom_sf(n_draw, n_good / n_pop, k_obs)
    logs = []
    for i in range(k_obs, hi + 1):
        logs.append(
            _logcomb(n_good, i)
            + _logcomb(n_pop - n_good, n_draw - i)
            - _logcomb(n_pop, n_draw)
        )
    log_max = max(logs)
    return min(1.0, math.exp(log_max) * sum(math.exp(x - log_max) for x in logs))


def binom_sf(n: int, p: float, k: int) -> float:
    """二项分布上侧概率 P(X >= k)，对数空间稳定求和。"""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = []
    for i in range(k, n + 1):
        logs.append(_logcomb(n, i) + i * math.log(p) + (n - i) * math.log1p(-p))
    log_max = max(logs)
    return min(1.0, math.exp(log_max) * sum(math.exp(x - log_max) for x in logs))


def _gammaincc(a: float, x: float) -> float:
    """正则化上侧不完全伽马函数 Q(a,x)（Numerical Recipes 标准实现）。"""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        # 级数法求 P，再返回 1-P
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_val = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, 1.0 - p_val)
    # 连分式法直接求 Q
    b = x + 1.0 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 501):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """卡方分布上侧概率。"""
    if x <= 0.0 or df <= 0:
        return 1.0
    return _gammaincc(df / 2.0, x / 2.0)


def bh_fdr(pvals: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR 校正，返回与输入等长的 q 值。"""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [min(1.0, x) for x in q]


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """线性插值分位数，输入需已排序。"""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
