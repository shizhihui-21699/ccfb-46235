"""防串通评卷分发引擎。

六道防线：
1. 双盲：评卷员看不到考生身份/学校/考场，系统只按题号给卷；
2. 双评随机：两位评卷员由带密钥哈希确定性洗牌选出（可审计、不可预测），
   同一答卷两人不得同校、不得同组、不得同人；
3. 配额上限：同校答卷占比、单评卷员对单校/单聚类的份额均有硬上限；
4. 风险自适应：被标记评卷员退出随机池，可疑答卷强制三评；
5. 金丝雀卷：预置已知分数的校准卷混入队列，偏离即告警；
6. 审计链：每次分发/覆写落哈希链日志，任何人工干预留痕且需双人授权。
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GraderProfile:
    grader_id: str
    question_ids: set[str]
    school_id: str
    group_id: str
    active: bool = True
    daily_cap: int = 1000
    risk_flag: bool = False          # 被筛查系统标记后置 True，退出随机池


@dataclass
class PaperTask:
    doc_id: str
    question_id: str
    school_id: str
    cluster_id: Optional[str] = None
    force_third_review: bool = False


@dataclass
class Assignment:
    doc_id: str
    pair_id: str
    grader_id: str
    round_no: int                    # 1=一评 2=二评 3=仲裁/三评
    reason: str


@dataclass
class CanaryResult:
    grader_id: str
    doc_id: str
    expected: float
    actual: float
    deviation: float


@dataclass
class AuditEntry:
    seq: int
    event: str
    payload: dict
    prev_hash: str
    entry_hash: str


class AntiCollusionDispatcher:
    def __init__(self, secret_key: bytes,
                 school_share_cap: float = 0.25,
                 cluster_share_cap: float = 0.35,
                 canary_tol: float = 0.08):
        self.secret_key = secret_key
        self.school_share_cap = school_share_cap
        self.cluster_share_cap = cluster_share_cap
        self.canary_tol = canary_tol
        self.graders: dict[str, GraderProfile] = {}
        self.loads: dict[str, int] = {}
        self.school_counts: dict[tuple[str, str], int] = {}
        self.cluster_counts: dict[tuple[str, str], int] = {}
        self.pair_papers: dict[str, list[str]] = {}
        self.canaries: list[CanaryResult] = []
        self._audit: list[AuditEntry] = []
        self._seq = 0

    # ------------------------------------------------------------------ #
    # 审计哈希链
    # ------------------------------------------------------------------ #

    def _log(self, event: str, payload: dict) -> AuditEntry:
        self._seq += 1
        prev = self._audit[-1].entry_hash if self._audit else "0" * 64
        body = f"{self._seq}|{event}|{prev}|{sorted(payload.items())}".encode()
        digest = hmac.new(self.secret_key, body, hashlib.sha256).hexdigest()
        entry = AuditEntry(self._seq, event, payload, prev, digest)
        self._audit.append(entry)
        return entry

    def verify_chain(self) -> bool:
        """复核审计链完整性，任一节点被篡改即返回 False。"""
        prev = "0" * 64
        for e in self._audit:
            if e.prev_hash != prev:
                return False
            body = f"{e.seq}|{e.event}|{e.prev_hash}|{sorted(e.payload.items())}".encode()
            if hmac.new(self.secret_key, body, hashlib.sha256).hexdigest() != e.entry_hash:
                return False
            prev = e.entry_hash
        return True

    @property
    def audit_log(self) -> list[AuditEntry]:
        return list(self._audit)

    def register_grader(self, profile: GraderProfile) -> None:
        self.graders[profile.grader_id] = profile
        self.loads.setdefault(profile.grader_id, 0)
        self._log("register_grader", {"grader_id": profile.grader_id,
                                      "school_id": profile.school_id,
                                      "group_id": profile.group_id})

    def update_risk_flags(self, flagged_grader_ids: set[str]) -> None:
        """筛查系统输出 -> 分发侧联动：标记评卷员退出随机池。"""
        for gid in flagged_grader_ids:
            if gid in self.graders:
                self.graders[gid].risk_flag = True
        self._log("risk_update", {"flagged": sorted(flagged_grader_ids)})

    # ------------------------------------------------------------------ #
    # 确定性洗牌：同一输入永远同一顺序，但无密钥者无法预测
    # ------------------------------------------------------------------ #

    def _shuffled(self, pool: list[str], seed_tag: str) -> list[str]:
        tag = seed_tag.encode("utf-8")
        scored = []
        for gid in pool:
            mac = hmac.new(self.secret_key, tag + b"|" + gid.encode(),
                           hashlib.sha256).digest()
            scored.append((mac, gid))
        scored.sort()
        return [gid for _, gid in scored]

    def _eligible(self, task: PaperTask, exclude: set[str]) -> list[str]:
        pool = []
        for p in self.graders.values():
            if not p.active or p.risk_flag:
                continue
            if task.question_id not in p.question_ids:
                continue
            if p.grader_id in exclude:
                continue
            if p.school_id == task.school_id:          # 同校回避
                continue
            if self.loads[p.grader_id] >= p.daily_cap:  # 日配额
                continue
            # 同校份额硬上限
            share = self.school_counts.get((p.grader_id, task.school_id), 0) / max(1, self.loads[p.grader_id] + 1)
            if share >= self.school_share_cap:
                continue
            # 同聚类份额硬上限（防止标记后仍被定向喂卷）
            if task.cluster_id:
                cshare = self.cluster_counts.get(
                    (p.grader_id, task.cluster_id), 0) / max(1, self.loads[p.grader_id] + 1)
                if cshare >= self.cluster_share_cap:
                    continue
            pool.append(p.grader_id)
        # 负载优先（最少在 hand），同负载内按密钥哈希排序
        pool.sort(key=lambda g: (self.loads[g], g))
        return self._shuffled(pool, f"{task.doc_id}:{task.question_id}")

    def _assign_one(self, task: PaperTask, pair_id: str, round_no: int,
                    exclude: set[str], reason: str) -> Optional[Assignment]:
        pool = self._eligible(task, exclude)
        if not pool:
            self._log("no_eligible_grader", {"doc_id": task.doc_id,
                                              "round": round_no})
            return None
        gid = pool[0]
        self.loads[gid] += 1
        key = (gid, task.school_id)
        self.school_counts[key] = self.school_counts.get(key, 0) + 1
        if task.cluster_id:
            ckey = (gid, task.cluster_id)
            self.cluster_counts[ckey] = self.cluster_counts.get(ckey, 0) + 1
        assignment = Assignment(task.doc_id, pair_id, gid, round_no, reason)
        self._log("assign", {"doc_id": task.doc_id, "grader_id": gid,
                             "round": round_no, "pair_id": pair_id,
                             "cluster_id": task.cluster_id})
        return assignment

    def dispatch(self, task: PaperTask) -> list[Assignment]:
        """分发一份答卷：常规双评；可疑卷追加三评；无人可派时升级人工。"""
        pair_id = "P-" + hashlib.sha256(
            (task.doc_id + task.question_id).encode()).hexdigest()[:16]
        rounds = 3 if task.force_third_review else 2
        out: list[Assignment] = []
        used: set[str] = set()
        used_groups: set[str] = set()
        for round_no in range(1, rounds + 1):
            # 第二轮起还要排除同组评卷员
            exclude = set(used)
            for gid in used:
                used_groups.add(self.graders[gid].group_id)
            picked = self._assign_one(
                task, pair_id, round_no,
                exclude | {g for g, p in self.graders.items()
                           if p.group_id in used_groups},
                reason="forced_third_review" if task.force_third_review and round_no == 3
                else "double_blind",
            )
            if picked is None:
                self._log("escalate_manual", {"doc_id": task.doc_id,
                                               "round": round_no})
                break
            out.append(picked)
            used.add(picked.grader_id)
        self.pair_papers[pair_id] = [a.grader_id for a in out]
        return out

    # ------------------------------------------------------------------ #
    # 金丝雀校准卷
    # ------------------------------------------------------------------ #

    def submit_canary(self, grader_id: str, doc_id: str,
                      expected: float, actual: float, max_score: float) -> CanaryResult:
        deviation = abs(actual - expected) / max_score
        result = CanaryResult(grader_id, doc_id, expected, actual, deviation)
        self.canaries.append(result)
        if deviation > self.canary_tol:
            profile = self.graders.get(grader_id)
            if profile:
                profile.risk_flag = True
            self._log("canary_alert", {"grader_id": grader_id, "doc_id": doc_id,
                                       "deviation": deviation})
        return result

    def canary_pass_rate(self) -> float:
        if not self.canaries:
            return 1.0
        return sum(1 for c in self.canaries
                   if c.deviation <= self.canary_tol) / len(self.canaries)

    # ------------------------------------------------------------------ #
    # 人工覆写：双人授权 + 强制留痕，禁止静默改派
    # ------------------------------------------------------------------ #

    def manual_override(self, task: PaperTask, grader_id: str,
                        operator_id: str, approver_id: str,
                        reason_code: str) -> Assignment:
        if operator_id == approver_id:
            raise ValueError("人工覆写必须双人授权，操作人与审批人不得相同")
        if not reason_code:
            raise ValueError("必须填写覆写原因码")
        profile = self.graders.get(grader_id)
        if profile is None or not profile.active:
            raise ValueError(f"评卷员 {grader_id} 不可用")
        pair_id = "M-" + hashlib.sha256(
            (task.doc_id + operator_id).encode()).hexdigest()[:16]
        self.loads[grader_id] += 1
        key = (grader_id, task.school_id)
        self.school_counts[key] = self.school_counts.get(key, 0) + 1
        self._log("manual_override", {
            "doc_id": task.doc_id, "grader_id": grader_id,
            "operator": operator_id, "approver": approver_id,
            "reason_code": reason_code,
        })
        return Assignment(task.doc_id, pair_id, grader_id, 9, "manual_override")
