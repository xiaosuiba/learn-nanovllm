"""给 nano-vllm 源码打 T4 兼容补丁。

nano-vllm 假定你在 Ampere 及以上的卡上跑，T4 会撞两堵墙：

  1) layers/attention.py  `from flash_attn import ...`
     flash-attn v2 只编译了 sm80+，T4 是 sm75 -> ImportError
  2) engine/model_runner.py  `torch.set_default_dtype(hf_config.dtype)`
     Qwen3 权重是 bf16，Turing 不支持 bf16 -> RuntimeError

本脚本做五处**最小侵入**的改动，全部带 `# [T4-PATCH]` 标记，随时可 git checkout 还原：

  patch 1  attention.py      flash-attn 导入失败时退回 t4shim 的纯 PyTorch 实现
  patch 2  model_runner.py   bf16 -> fp16（仅在不支持 bf16 的卡上生效）
  patch 3  __init__.py       支持 NANOVLLM_NO_COMPILE=1 全局关闭 torch.compile

用法：
    python t4shim/patch.py --status      # 看打了哪些
    python t4shim/patch.py               # 打补丁（幂等）
    python t4shim/patch.py --revert      # 还原（依赖 git）
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
MARK = "[T4-PATCH]"

ATTENTION_FILE = "nanovllm/layers/attention.py"
RUNNER_FILE = "nanovllm/engine/model_runner.py"
INIT_FILE = "nanovllm/__init__.py"


# --------------------------------------------------------------------------- #
# 补丁定义：(标题, 文件, 锚点原文, 替换后代码, 已打补丁的特征串)
# --------------------------------------------------------------------------- #
def build_patches() -> list[tuple[str, str, str, str, str]]:
    attention_new = f'''# {MARK} flash-attn v2 只支持 sm80+，T4(sm75) 上退回纯 PyTorch 参考实现
try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except Exception:
    import os as _os
    import sys as _sys
    _lab = _os.environ.get("NANOVLLM_LAB") or {str(LAB_DIR)!r}
    if _lab not in _sys.path:
        _sys.path.insert(0, _lab)
    from t4shim.attention_ref import flash_attn_varlen_func, flash_attn_with_kvcache'''

    helper_new = f'''

# {MARK} T4(sm75) 不支持 bf16，权重与 KV Cache 统一降级成 fp16
def _resolve_dtype(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype


class ModelRunner:'''

    init_new = f'''# {MARK} NANOVLLM_NO_COMPILE=1 时全局关闭 torch.compile
import os as _os

if _os.environ.get("NANOVLLM_NO_COMPILE"):
    import torch as _torch

    _torch.compile = lambda fn=None, **kw: (fn if callable(fn) else (lambda f: f))

from nanovllm.llm import LLM'''

    return [
        (
            "attention 导入回退",
            ATTENTION_FILE,
            "from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache",
            attention_new,
            "from t4shim.attention_ref import",
        ),
        (
            "model_runner dtype helper",
            RUNNER_FILE,
            "\n\nclass ModelRunner:",
            helper_new,
            "def _resolve_dtype(dtype):",
        ),
        (
            "model_runner set_default_dtype",
            RUNNER_FILE,
            """        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)""",
            f"""        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(_resolve_dtype(hf_config.dtype))  # {MARK}""",
            "torch.set_default_dtype(_resolve_dtype(hf_config.dtype))",
        ),
        (
            "model_runner block_bytes",
            RUNNER_FILE,
            "* head_dim * hf_config.dtype.itemsize",
            f"* head_dim * _resolve_dtype(hf_config.dtype).itemsize  # {MARK}",
            "_resolve_dtype(hf_config.dtype).itemsize",
        ),
        (
            "__init__ 可选关编译",
            INIT_FILE,
            "from nanovllm.llm import LLM",
            init_new,
            "_torch.compile = lambda fn=None, **kw:",
        ),
    ]


# --------------------------------------------------------------------------- #
def nano_dir() -> Path:
    d = Path(os.environ.get("NANOVLLM_DIR", "/content/nano-vllm"))
    if not (d / "nanovllm").is_dir():
        sys.exit(f"[x] 找不到 nano-vllm 源码：{d}\n    先跑 colab_setup.py，或设置 NANOVLLM_DIR")
    return d


def apply_patch(root: Path, title: str, rel: str, old: str, new: str, sentinel: str) -> bool:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    if sentinel in text:
        print(f"  [skip] {title:<32} 已打过")
        return False
    if old not in text:
        sys.exit(f"  [x] {title}: 在 {rel} 里找不到锚点，上游代码可能变了\n     锚点: {old[:60]!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"  [ok]   {title:<32} -> {rel}")
    return True


def status(root: Path):
    for rel in (ATTENTION_FILE, RUNNER_FILE, INIT_FILE):
        n = (root / rel).read_text(encoding="utf-8").count(MARK)
        print(f"  {rel:<36} {n} 处 {MARK}")


def revert(root: Path):
    r = subprocess.run(["git", "-C", str(root), "checkout", "--", "nanovllm"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"  [x] git 还原失败：{r.stderr.strip()}")
    print("  [ok] 已用 git checkout 还原 nanovllm/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="只查看补丁状态")
    ap.add_argument("--revert", action="store_true", help="还原到上游原始代码")
    args = ap.parse_args()

    root = nano_dir()
    print(f"nano-vllm 源码: {root}")

    if args.status:
        status(root)
        return
    if args.revert:
        revert(root)
        return

    changed = 0
    for title, rel, old, new, sentinel in build_patches():
        changed += apply_patch(root, title, rel, old, new, sentinel)
    print(f"\n完成：本次改动 {changed} 处。用 --status 复查，--revert 还原。")


if __name__ == "__main__":
    main()
