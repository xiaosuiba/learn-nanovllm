#!/usr/bin/env python3
"""单次基准测试。L07 用它跑一组对照实验，每次一个子进程。

为什么要子进程？因为 nano-vllm 的 `ModelRunner.__init__` 会
`dist.init_process_group`，同一个进程里建第二个 LLM 会直接报错；
而 `NANOVLLM_NO_COMPILE` 是 import 时读的环境变量，也必须换进程才能生效。

输出：最后一行是一个 JSON，L07 解析它拼表格。

    python tools/bench_quick.py --mode eager --compile 0 --prefix 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eager", "cudagraph"], default="eager")
    ap.add_argument("--compile", type=int, default=0, help="1=允许 torch.compile")
    ap.add_argument("--prefix", type=int, default=0, help="1=所有请求共享 512 token 前缀")
    ap.add_argument("--num-seqs", type=int, default=8)
    ap.add_argument("--in-len", type=int, default=512)
    ap.add_argument("--out-len", type=int, default=64)
    ap.add_argument("--max-batched", type=int, default=4096)
    args = ap.parse_args()

    # 必须在 import nanovllm 之前设置
    if not args.compile:
        os.environ["NANOVLLM_NO_COMPILE"] = "1"

    import torch
    import labenv
    from nanovllm import SamplingParams

    labenv.reset_dist()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    llm = labenv.make_llm(
        enforce_eager=(args.mode == "eager"),
        max_num_batched_tokens=args.max_batched,
        gpu_memory_utilization=0.85,
    )

    # 构造 prompt token ids（直接给 id，长度完全可控）
    torch.manual_seed(0)
    base = torch.randint(100, 10000, (args.num_seqs, args.in_len)).tolist()
    if args.prefix:
        shared = base[0][:512]
        prompts = [shared + base[i][512:] for i in range(args.num_seqs)]
    else:
        prompts = base

    sp = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.out_len)
          for _ in range(args.num_seqs)]

    # 前缀缓存只在"第二次遇到相同前缀"时才生效，所以先空跑一遍把缓存焐热
    if args.prefix:
        llm.generate(prompts, [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=1)
                               for _ in range(args.num_seqs)], use_tqdm=False)

    # ---- prefill 阶段：max_tokens=1，时间基本全是 prefill ----
    t0 = time.perf_counter()
    llm.generate(prompts, [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=1)
                           for _ in range(args.num_seqs)], use_tqdm=False)
    prefill_t = time.perf_counter() - t0
    prefill_tokens = args.num_seqs * args.in_len

    # ---- 完整生成 ----
    t0 = time.perf_counter()
    llm.generate(prompts, sp, use_tqdm=False)
    total_t = time.perf_counter() - t0

    decode_t = max(total_t - prefill_t, 1e-6)
    decode_tokens = args.num_seqs * (args.out_len - 1)

    result = {
        "mode": args.mode,
        "compile": args.compile,
        "prefix": args.prefix,
        "num_seqs": args.num_seqs,
        "in_len": args.in_len,
        "out_len": args.out_len,
        "prefill_tok_s": prefill_tokens / prefill_t,
        "decode_tok_s": decode_tokens / decode_t,
        "total_time_s": total_t,
        "kv_blocks": llm.model_runner.config.num_kvcache_blocks,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
