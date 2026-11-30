"""jsonl / jsonl.gz 读写工具。"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from typing import Any


def _open(path: str, mode: str):
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path: str) -> Iterator[dict[str, Any]]:
    """逐行读取 jsonl，跳过空行。"""
    with _open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, records: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> int:
    """写入 jsonl，返回记录条数。"""
    n = 0
    with _open(path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False))
            fh.write("\n")
            n += 1
    return n
