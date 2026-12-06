"""在 CPU 上校验 t4shim.attention_ref 的数值正确性。

思路：用 `torch.nn.functional.scaled_dot_product_attention` 当"独立第三方"，
把 t4shim 的三种调用场景逐个对齐：

    A. prefill 无前缀缓存（block_table=None，cu_seqlens_k == cu_seqlens_q）
    B. prefill 带前缀缓存（block_table 非空，cu_seqlens_k > cu_seqlens_q）
    C. decode 单 token（flash_attn_with_kvcache）

跑法：python t4shim/test_attention_ref.py
不依赖 GPU，也不依赖 nano-vllm。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t4shim.attention_ref import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: E402

torch.manual_seed(0)
DEV = "cpu"
DTYPE = torch.float16
H, HKV, D = 8, 2, 64          # 8 个 Q 头、2 个 KV 头（GQA）、头维度 64
SCALE = D ** -0.5


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """独立参考：q (lq,H,D) / k,v (lk,Hkv,D) -> (lq,H,D)，全序列因果。"""
    k = k.float().repeat_interleave(H // HKV, dim=1).transpose(0, 1)   # (H, lk, D)
    v = v.float().repeat_interleave(H // HKV, dim=1).transpose(0, 1)
    q = q.float().transpose(0, 1)                                      # (H, lq, D)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=SCALE)
    return o.transpose(0, 1).to(q.dtype)


def build_paged(k: torch.Tensor, v: torch.Tensor, block_size: int, num_blocks: int, block_table: list[int]):
    """把连续 K/V 按 block_table 写进分页缓存。"""
    k_cache = torch.zeros(num_blocks, block_size, HKV, D, dtype=DTYPE)
    v_cache = torch.zeros(num_blocks, block_size, HKV, D, dtype=DTYPE)
    for i, blk in enumerate(block_table):
        chunk_k = k[i * block_size:(i + 1) * block_size]
        chunk_v = v[i * block_size:(i + 1) * block_size]
        n = chunk_k.size(0)
        k_cache[blk, :n] = chunk_k
        v_cache[blk, :n] = chunk_v
    return k_cache, v_cache


def check(name: str, got: torch.Tensor, want: torch.Tensor):
    diff = (got.float() - want.float()).abs().max().item()
    ok = diff < 5e-3
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} max|Δ| = {diff:.3e}")
    return ok


def case_a():
    """A. 三条变长请求打包成一条，无前缀缓存。"""
    lens = [37, 5, 128]
    qs, ks, vs = [], [], []
    for n in lens:
        qs.append(torch.randn(n, H, D, dtype=DTYPE))
        ks.append(torch.randn(n, HKV, D, dtype=DTYPE))
        vs.append(torch.randn(n, HKV, D, dtype=DTYPE))
    q, k, v = torch.cat(qs), torch.cat(ks), torch.cat(vs)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0)), dtype=torch.int32)

    got = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=max(lens), max_seqlen_k=max(lens),
        softmax_scale=SCALE, causal=True,
    )
    want = torch.cat([sdpa(qs[i], ks[i], vs[i]) for i in range(len(lens))])
    return check("A. varlen prefill, 无前缀缓存 (3 seqs)", got, want)


def case_b():
    """B. 一条 300 token 的请求，前 256 个 token 命中前缀缓存，只算后 44 个。"""
    L, cached, block_size = 300, 256, 256
    num_blocks = 4
    block_table = [2, 0, 1]          # 故意乱序，验证 block_table 真的被用上了
    q_all = torch.randn(L, H, D, dtype=DTYPE)
    k_all = torch.randn(L, HKV, D, dtype=DTYPE)
    v_all = torch.randn(L, HKV, D, dtype=DTYPE)

    k_cache, v_cache = build_paged(k_all, v_all, block_size, num_blocks, block_table)
    q_new = q_all[cached:]           # 只把新 token 的 query 送进去
    cu_q = torch.tensor([0, L - cached], dtype=torch.int32)
    cu_k = torch.tensor([0, L], dtype=torch.int32)
    bt = torch.tensor([block_table + [-1]], dtype=torch.int32)

    got = flash_attn_varlen_func(
        q_new, k_cache, v_cache,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=L - cached, max_seqlen_k=L,
        softmax_scale=SCALE, causal=True, block_table=bt,
    )
    want = sdpa(q_all, k_all, v_all)[cached:]      # 全序列因果，取最后 44 行
    return check("B. varlen prefill, 带前缀缓存 + 乱序 block_table", got, want)


def case_c():
    """C. decode：3 条长度不同的序列，各送 1 个 token。"""
    lens = [1, 256, 300]
    block_size, num_blocks = 256, 8
    tables = [[0], [1, 3], [2, 5, 7]]
    q_list, k_list, v_list = [], [], []
    k_cache = torch.zeros(num_blocks, block_size, HKV, D, dtype=DTYPE)
    v_cache = torch.zeros(num_blocks, block_size, HKV, D, dtype=DTYPE)

    for i, n in enumerate(lens):
        k = torch.randn(n, HKV, D, dtype=DTYPE)
        v = torch.randn(n, HKV, D, dtype=DTYPE)
        q = torch.randn(1, H, D, dtype=DTYPE)
        q_list.append(q); k_list.append(k); v_list.append(v)
        kk, vv = build_paged(k, v, block_size, num_blocks, tables[i])
        k_cache[tables[i]] = kk[tables[i]]
        v_cache[tables[i]] = vv[tables[i]]

    max_blocks = max(len(t) for t in tables)
    bt = torch.tensor([t + [-1] * (max_blocks - len(t)) for t in tables], dtype=torch.int32)
    q = torch.stack([x[0] for x in q_list])[:, None]          # (B, 1, H, D)
    cache_lens = torch.tensor(lens, dtype=torch.int32)

    got = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=cache_lens, block_table=bt,
        softmax_scale=SCALE, causal=True,
    )
    want = torch.stack([sdpa(q_list[i], k_list[i], v_list[i])[0] for i in range(len(lens))])[:, None]
    return check("C. decode, 分页 cache + 不等长序列", got, want)


def run_all() -> bool:
    """给 verify_env.py 复用的入口。"""
    print(f"torch {torch.__version__} / device={DEV} / dtype={DTYPE}")
    results = [case_a(), case_b(), case_c()]
    print(f"\n{sum(results)}/{len(results)} passed")
    return all(results)


def main():
    return 0 if run_all() else 1


if __name__ == "__main__":
    sys.exit(main())
