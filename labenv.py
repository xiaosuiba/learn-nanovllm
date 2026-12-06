"""Notebook 里反复要用的小工具，避免每节课重复写样板代码。

典型用法（每个 lesson 的第一格）：
    import labenv
    labenv.boot()          # 把 nano-vllm 加进 sys.path，设置环境变量，打印显卡信息
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get("LAB_WORKDIR", "/content"))
NANO_DIR = Path(os.environ.get("NANOVLLM_DIR", WORK_DIR / "nano-vllm"))
MODEL_PATH = Path(os.environ.get("NANOVLLM_MODEL", WORK_DIR / "models" / "Qwen3-0.6B"))

_booted = False


# --------------------------------------------------------------------------- #
def boot(verbose: bool = True) -> dict:
    """初始化路径与环境变量。幂等，随便调用几次都行。"""
    global _booted
    os.environ.setdefault("NANOVLLM_DIR", str(NANO_DIR))
    os.environ.setdefault("NANOVLLM_LAB", str(LAB_DIR))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    for p in (str(NANO_DIR), str(LAB_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    if not (NANO_DIR / "nanovllm").is_dir():
        raise RuntimeError(
            f"找不到 nano-vllm 源码：{NANO_DIR}\n"
            f"先执行：!python {LAB_DIR}/colab_setup.py"
        )

    if verbose and not _booted:
        gpu_info()
    _booted = True
    return {"nano_dir": NANO_DIR, "model_path": MODEL_PATH, "lab_dir": LAB_DIR}


def gpu_info():
    import torch
    if not torch.cuda.is_available():
        print("GPU: 不可用（当前只能用不涉及前向的章节）")
        return
    major, minor = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}  sm{major}{minor}  "
          f"bf16={torch.cuda.is_bf16_supported()}  "
          f"显存 {free / 2**30:.1f}/{total / 2**30:.1f} GiB")


def reset_dist():
    """nano-vllm 在 ModelRunner.__init__ 里 init_process_group，
    同一个 kernel 里建两次 LLM 会报 "trying to initialize the default process group twice"。
    重复实验前调一下这个，就不用反复重启运行时。"""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
        print("已销毁 process group")


# --------------------------------------------------------------------------- #
def src_path(rel: str) -> Path:
    """rel 形如 'layers/attention.py'，相对于 nanovllm/ 包目录。"""
    rel = rel.replace("\\", "/").lstrip("/")
    if rel.startswith("nanovllm/"):
        rel = rel[len("nanovllm/"):]
    return NANO_DIR / "nanovllm" / rel


def read_source(rel: str, start: int | None = None, end: int | None = None) -> str:
    lines = src_path(rel).read_text(encoding="utf-8").splitlines()
    start = 1 if start is None else start
    end = len(lines) if end is None else end
    return "\n".join(lines[start - 1:end])


def show_source(rel: str, start: int | None = None, end: int | None = None, title: str | None = None):
    """在 notebook 里带行号高亮打印 nano-vllm 源码，讲解时按行指认特别方便。"""
    from IPython.display import Markdown, display
    lines = src_path(rel).read_text(encoding="utf-8").splitlines()
    start = 1 if start is None else start
    end = len(lines) if end is None else end
    body = "\n".join(f"{i:>4}  {lines[i - 1]}" for i in range(start, end + 1))
    head = f"**`nanovllm/{rel}`  L{start}–L{end}**" if title is None else f"**{title}**"
    display(Markdown(f"{head}\n\n```python\n{body}\n```"))


def grep_source(pattern: str, rel: str | None = None) -> list[str]:
    """在 nano-vllm 源码里找符号，返回 'path:line: text' 列表。"""
    import re
    root = NANO_DIR / "nanovllm"
    files = [root / rel] if rel else sorted(root.rglob("*.py"))
    hits = []
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(pattern, line):
                hits.append(f"{f.relative_to(root.parent)}:{i}: {line.strip()}")
    return hits


def tree():
    root = NANO_DIR / "nanovllm"
    print(f"{NANO_DIR}/")
    for f in sorted(root.rglob("*.py")):
        n = len(f.read_text(encoding="utf-8").splitlines())
        print(f"  {str(f.relative_to(NANO_DIR)):<42} {n:>4} 行")


# --------------------------------------------------------------------------- #
class timer:
    """with labenv.timer('prefill'): ...  ->  打印耗时"""

    def __init__(self, name: str = ""):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        print(f"[{self.name}] {time.perf_counter() - self.t:.3f}s")
        return False


def make_llm(**kwargs):
    """带 T4 友好默认值的 LLM 构造器。

    T4 上的默认参数和 bench.py 不一样，原因是纯 PyTorch 版注意力很吃显存：
    max_num_batched_tokens 从 16384 降到 4096，warmup 显存和耗时都能降一个量级。
    """
    from nanovllm import LLM
    defaults = dict(
        enforce_eager=True,        # 先关 CUDA Graph，行为更好观察
        tensor_parallel_size=1,    # T4 只有一张卡
        max_num_batched_tokens=4096,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
    )
    defaults.update(kwargs)
    return LLM(str(MODEL_PATH), **defaults)
