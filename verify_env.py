#!/usr/bin/env python3
"""环境自检：在 Colab 里跑这一个脚本，就知道整套东西是否可用。

    !python verify_env.py                 # 全部检查
    !python verify_env.py --skip-e2e      # 跳过端到端生成（省 1~2 分钟）
    !python verify_env.py --with-compile  # 打开 torch.compile 再测（更慢，但更接近 bench 配置）

检查项：
    [1] 运行环境      torch / cuda / 算力 / bf16 / triton
    [2] nano-vllm     源码是否就位、commit 是否与教程一致
    [3] T4 补丁       三处补丁是否都打上了
    [4] 注意力数值    t4shim 的纯 PyTorch 实现 vs torch SDPA 对拍（最关键的一项）
    [5] 模型权重      文件是否完整
    [6] 端到端        真的建一个 LLM 并生成几个 token
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

EXPECTED_COMMIT = "bb823b3"

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, note: str = ""):
    results.append((name, ok, note))
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name}" + (f"   {note}" if note else ""))


def section(title: str):
    print(f"\n{'-' * 66}\n{title}\n{'-' * 66}")


# --------------------------------------------------------------------------- #
def check_env() -> bool:
    section("[1] 运行环境")
    import torch
    ok = True
    print(f"  torch      : {torch.__version__}  cuda={torch.version.cuda}")
    try:
        import triton
        print(f"  triton     : {triton.__version__}")
    except Exception as e:
        print(f"  triton     : 不可用 ({e})")
        ok = False

    if not torch.cuda.is_available():
        print("  GPU        : 不可用")
        record("CUDA 可用", False, "请把运行时改成 T4 GPU")
        return False

    major, minor = torch.cuda.get_device_capability(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    bf16 = torch.cuda.is_bf16_supported()
    print(f"  GPU        : {torch.cuda.get_device_name(0)}  sm{major}{minor}  {total:.1f} GiB")
    print(f"  原生 bf16  : {bf16}")
    record("CUDA 可用", True)
    record("算力 < sm80（T4 预期）", major < 8, f"sm{major}{minor}")
    if major >= 8:
        print("  [!] 这张卡支持 flash-attn，可以考虑 pip install flash-attn 走原生路径")
    return ok


def check_source() -> bool:
    section("[2] nano-vllm 源码")
    import subprocess
    from labenv import NANO_DIR
    if not (NANO_DIR / "nanovllm").is_dir():
        record("源码就位", False, f"缺少 {NANO_DIR}，先跑 colab_setup.py")
        return False
    head = subprocess.run(["git", "-C", str(NANO_DIR), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    n_py = len(list((NANO_DIR / "nanovllm").rglob("*.py")))
    print(f"  路径       : {NANO_DIR}")
    print(f"  commit     : {head}")
    print(f"  python 文件: {n_py} 个")
    record("源码就位", True)
    record("commit 与教程一致", head.startswith(EXPECTED_COMMIT), f"{head} vs {EXPECTED_COMMIT}")
    return True


def check_patch() -> bool:
    section("[3] T4 补丁")
    from labenv import NANO_DIR
    markers = {
        "attention 导入回退": ("nanovllm/layers/attention.py", "from t4shim.attention_ref import"),
        "dtype 降级": ("nanovllm/engine/model_runner.py", "def _resolve_dtype(dtype):"),
        "block_bytes": ("nanovllm/engine/model_runner.py", "_resolve_dtype(hf_config.dtype).itemsize"),
        "可选关编译": ("nanovllm/__init__.py", "_torch.compile = lambda"),
    }
    all_ok = True
    for name, (rel, sentinel) in markers.items():
        text = (NANO_DIR / rel).read_text(encoding="utf-8")
        ok = sentinel in text
        all_ok &= ok
        print(f"  [{'x' if ok else ' '}] {name:<18} {rel}")
    record("三处补丁齐备", all_ok, "" if all_ok else "跑 python t4shim/patch.py")
    return all_ok


def check_shim_math() -> bool:
    section("[4] 注意力数值对拍（t4shim vs torch SDPA）")
    try:
        from t4shim.test_attention_ref import run_all
    except Exception as e:
        record("导入 t4shim", False, repr(e))
        return False
    try:
        ok = run_all()
    except Exception as e:
        record("对拍执行", False, repr(e))
        return False
    record("数值一致", ok)
    return ok


def check_model() -> bool:
    section("[5] 模型权重")
    from labenv import MODEL_PATH
    if not MODEL_PATH.is_dir():
        record("模型就位", False, f"缺少 {MODEL_PATH}")
        return False
    files = {f.name: f.stat().st_size for f in MODEL_PATH.iterdir() if f.is_file()}
    total = sum(files.values()) / 2**30
    has_cfg = "config.json" in files
    has_w = any(n.endswith(".safetensors") for n in files)
    print(f"  路径       : {MODEL_PATH}")
    print(f"  体积       : {total:.2f} GiB   文件数 {len(files)}")
    record("config.json", has_cfg)
    record("safetensors", has_w)
    return has_cfg and has_w


def check_end_to_end() -> bool:
    section("[6] 端到端生成")
    import torch
    import labenv
    from nanovllm import SamplingParams

    labenv.reset_dist()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        llm = labenv.make_llm(max_num_batched_tokens=2048)
    except Exception as e:
        record("构建 LLM", False, f"{type(e).__name__}: {e}")
        return False

    dtype = llm.model_runner.model.model.embed_tokens.weight.dtype
    print(f"  权重 dtype : {dtype}   (T4 上应为 torch.float16)")
    print(f"  KV blocks  : {llm.model_runner.config.num_kvcache_blocks} 个 × "
          f"{llm.model_runner.block_size} token")
    record("权重 dtype 为 fp16", dtype == torch.float16, str(dtype))

    try:
        out = llm.generate(
            ["Hello, Nano-vLLM. 用一句话介绍你自己。"],
            SamplingParams(temperature=0.7, max_tokens=24),
            use_tqdm=False,
        )
    except Exception as e:
        record("生成", False, f"{type(e).__name__}: {e}")
        return False

    n = len(out[0]["token_ids"])
    print(f"  生成       : {n} tokens")
    print(f"  文本       : {out[0]['text']!r}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"  峰值显存   : {peak:.2f} GiB")
    record("生成非空", n > 0, f"{n} tokens")
    return n > 0


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-e2e", action="store_true", help="跳过端到端生成")
    ap.add_argument("--with-compile", action="store_true", help="允许 torch.compile")
    args = ap.parse_args()

    if not args.with_compile:
        os.environ.setdefault("NANOVLLM_NO_COMPILE", "1")

    print("=" * 66)
    print("nano-vllm on T4 环境自检")
    print("=" * 66)

    check_env()
    check_source()
    check_patch()
    check_shim_math()
    check_model()
    if not args.skip_e2e:
        check_end_to_end()

    print(f"\n{'=' * 66}\n汇总\n{'=' * 66}")
    for name, ok, note in results:
        print(f"  {'✓' if ok else '✗'} {name}" + (f"  ({note})" if note and not ok else ""))
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print(f"\n{len(failed)} 项未通过：{', '.join(failed)}")
        print("多数情况按提示重跑 colab_setup.py / t4shim/patch.py 即可。")
        return 1
    print("\n全部通过，可以开始 lessons/L01 了。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
