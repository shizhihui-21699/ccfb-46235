#!/usr/bin/env python3
"""测试启动器：在 -I 隔离模式下显式注入可信项目根目录后运行全部单元测试。

用法：python3 -I run_tests.py
（-I 会屏蔽 PYTHONPATH/cwd 隐式注入，防止被测环境中被植入 json.py 等劫持；
项目根目录由本文件自身位置确定，是显式可信路径。）
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT, "tests"), top_level_dir=ROOT)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
