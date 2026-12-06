#!/usr/bin/env python3
"""Colab T4 一键准备 nano-vllm 学习环境。

做的事情（幂等，可以反复跑）：
    1. 体检：确认是 T4（sm75）、确认不支持 bf16 —— 这正是需要 T4 补丁的原因
    2. 克隆 nano-vllm 到 /content/nano-vllm（钉在固定 commit，保证教程与代码一致）
    3. 装依赖，但**故意不装 flash-attn**（T4 装不上，由 t4shim 顶替）
    4. 打 T4 兼容补丁
    5. 下载 Qwen3-0.6B 到 /content/models/Qwen3-0.6B
    6. 打印环境摘要

用法（在 Colab 里）：
    !python /content/nano-vllm-lab/colab_setup.py
    !python /content/nano-vllm-lab/colab_setup.py --skip-model   # 模型已下过
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# 配置：只需要改这里
# --------------------------------------------------------------------------- #
NANO_REPO = "https://github.com/GeeeekExplorer/nano-vllm.git"
NANO_COMMIT = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"   # 2026-04-26
MODEL_ID = "Qwen/Qwen3-0.6B"

WORK_DIR = Path(os.environ.get("LAB_WORKDIR", "/content"))
NANO_DIR = WORK_DIR / "nano-vllm"
MODEL_DIR = WORK_DIR / "models" / "Qwen3-0.6B"
LAB_DIR = Path(__file__).resolve().parent


def sh(cmd: list[str] | str, check: bool = True) -> int:
    printable = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"  $ {printable}")
    r = subprocess.run(cmd, shell=isinstance(cmd, str), text=True)
    if check and r.returncode != 0:
        sys.exit(f"  [x] 命令失败，退出码 {r.returncode}")
    return r.returncode


def step(title: str):
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


# --------------------------------------------------------------------------- #
def check_gpu() -> bool:
    step("1/6 显卡体检")
    try:
        import torch
    except ImportError:
        sys.exit("  [x] 没有 torch。Colab 请先「代码执行程序 -> 更改运行时类型 -> T4 GPU」")

    if not torch.cuda.is_available():
        print("  [!] 没有可用 GPU。请把运行时改成 T4 GPU 后重跑。")
        print("      纯 CPU 也能学 L02/L03/L06（不涉及模型前向），其余几节需要 GPU。")
        return False

    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    bf16 = torch.cuda.is_bf16_supported()
    print(f"  GPU      : {name}")
    print(f"  算力      : sm{major}{minor}   (flash-attn v2 要求 sm80+)")
    print(f"  显存      : {total:.1f} GiB")
    print(f"  torch    : {torch.__version__}  /  cuda {torch.version.cuda}")
    print(f"  原生 bf16 : {bf16}")
    if major < 8:
        print("  -> 这台机器跑不了 flash-attn v2，也不支持 bf16，接下来会打 T4 补丁。")
    return True


def clone_nano():
    step("2/6 获取 nano-vllm 源码")
    if (NANO_DIR / "nanovllm").is_dir():
        print(f"  [skip] 已存在 {NANO_DIR}")
        head = subprocess.run(["git", "-C", str(NANO_DIR), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        print(f"         当前 commit: {head}")
        return

    NANO_DIR.parent.mkdir(parents=True, exist_ok=True)
    sh(["git", "clone", NANO_REPO, str(NANO_DIR)])
    sh(["git", "-C", str(NANO_DIR), "checkout", NANO_COMMIT])
    print(f"  [ok] 已钉在 {NANO_COMMIT[:7]}")


def install_deps():
    step("3/6 安装依赖（跳过 flash-attn）")
    print("  说明：pyproject 里写了 flash-attn，但它在 sm75 上装不上/编不过，")
    print("        所以用 --no-deps 安装本体，再手工补其余依赖。")
    sh([sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.51.0", "xxhash", "safetensors", "numpy", "tqdm", "huggingface_hub"])

    # editable 安装只是为了让任意目录下都能 import nanovllm；
    # 万一 pyproject 的 requires-python(<3.13) 拦住了，也不影响使用，
    # 因为 labenv.boot() 会把源码目录直接塞进 sys.path。
    rc = sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(NANO_DIR), "--no-deps"],
            check=False)
    if rc != 0:
        print("  [!] editable 安装没成功（多半是 Python 版本超出 requires-python 的限制）")
        print("      不影响使用：labenv.boot() 会直接把源码目录加进 sys.path")

    import torch
    if torch.__version__ < "2.4":
        print(f"  [!] torch {torch.__version__} 偏旧，nano-vllm 要求 >=2.4，建议在 Colab 里升级")
    print("  [ok] 依赖就绪")


def apply_patches():
    step("4/6 打 T4 兼容补丁")
    env = dict(os.environ, NANOVLLM_DIR=str(NANO_DIR))
    r = subprocess.run([sys.executable, str(LAB_DIR / "t4shim" / "patch.py")], env=env, text=True)
    if r.returncode != 0:
        sys.exit("  [x] 打补丁失败")
    subprocess.run([sys.executable, str(LAB_DIR / "t4shim" / "patch.py"), "--status"], env=env)


def download_model():
    step("5/6 下载模型 Qwen3-0.6B（约 1.5 GB）")
    if (MODEL_DIR / "config.json").is_file() and list(MODEL_DIR.glob("*.safetensors")):
        print(f"  [skip] 已存在 {MODEL_DIR}")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    t = time.time()
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        ignore_patterns=["*.pth", "*.bin", "original/*"],
    )
    size = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 2**30
    print(f"  [ok] {size:.2f} GiB，耗时 {time.time() - t:.0f}s")


def summary():
    step("6/6 环境摘要")
    import torch
    print(f"  nano-vllm : {NANO_DIR}")
    print(f"  模型       : {MODEL_DIR}")
    print(f"  补丁目录   : {LAB_DIR / 't4shim'}")
    print(f"  torch      : {torch.__version__}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"  显存空闲   : {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    print("\n  下一步：")
    print("    import labenv; labenv.boot()        # 把 nano-vllm 加进 sys.path")
    print("    !python verify_env.py               # 自检：补丁 + 数值 + 端到端")
    print("    然后从 lessons/L01 开始")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-model", action="store_true", help="跳过模型下载")
    args = ap.parse_args()

    has_gpu = check_gpu()
    clone_nano()
    install_deps()
    apply_patches()
    if args.skip_model:
        step("5/6 下载模型（已跳过）")
    else:
        download_model()
    summary()

    if not has_gpu:
        print("\n  [!] 当前没有 GPU，L01/L04/L05/L07 会在创建 LLM 时失败。")


if __name__ == "__main__":
    main()
