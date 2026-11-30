"""阅卷防串通筛查系统（纯标准库实现）。

模块划分：
- stats:      统计分布与多重检验校正
- textproc:   中文文本切分、n-gram、错别字检测
- sketches:   Count-Min Sketch 与有界稀有索引
- signals:    文本信号聚类与分级
- behavior:   评卷员行为统计与富集检验
- graph:      文本-行为证据融合，输出串通线索案件
- assignment: 防串通评卷分发引擎（双盲、配额、审计链、金丝雀）
- pipeline:   两遍流式筛查管线（支持多进程分片）
- io_utils:   jsonl/gz 读写
"""

__version__ = "1.0.0"
