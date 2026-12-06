"""生成 lessons/*.ipynb。

    cd _build && python gen.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nbcommon
import l01_03
import l04_06
import l07

ALL = {}
ALL.update(l01_03.LESSONS)
ALL.update(l04_06.LESSONS)
ALL.update(l07.LESSONS)

ORDER = [
    "L01_环境与冒烟测试",
    "L02_Sequence与调度器",
    "L03_KV_Cache与BlockManager",
    "L04_Attention与分页KV_Cache",
    "L05_模型结构与权重加载",
    "L06_采样器",
    "L07_性能剖析与优化项",
]

if __name__ == "__main__":
    for name in ORDER:
        nbcommon.build(name, ALL[name])
    print(f"\n共 {len(ORDER)} 个 notebook -> {nbcommon.OUT_DIR}")
