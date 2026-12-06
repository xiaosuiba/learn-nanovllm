"""T4（sm75）可用的 flash-attn 替代实现。

nano-vllm 的 `nanovllm/layers/attention.py` 直接调用 flash-attn v2 的两个接口：

    flash_attn_varlen_func   —— prefill（变长打包，可选分页 KV Cache）
    flash_attn_with_kvcache  —— decode（分页 KV Cache 单 token 解码）

flash-attn v2 的 CUDA kernel 只编译了 sm80+（Ampere/Ada/Hopper），
T4 是 sm75，pip 装不了预编译 wheel，源码编译也会失败。
所以这里用纯 PyTorch 重新实现这两个接口的**语义**（不是性能），
让 nano-vllm 在 T4 上能跑通、能被读懂、能被逐行对照。

注意：这是"参考实现"，慢 10~100 倍是正常的。它的价值在于
把 flash-attn 里看不见的 tiling / mask / softmax 摊开给你看。
"""

from __future__ import annotations

import torch

__all__ = ["flash_attn_varlen_func", "flash_attn_with_kvcache"]

# query 方向的分块大小。参考实现不 tiling 的话，长序列的
# (heads, lq, lk) 分数矩阵会直接把 T4 的 15GB 显存吃光。
_Q_CHUNK = 256


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _expand_gqa(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """GQA/MQA 的 KV 头广播：把 Hkv 个头复制成 H 个头。

    x: (..., Hkv, D) -> (..., H, D)
    要求 H % Hkv == 0，复制方式是 repeat_interleave（每个 KV 头连续服务 H//Hkv 个 Q 头），
    这正是 vLLM/flash-attn 的约定，不是 repeat。
    """
    if x.size(-2) == num_heads:
        return x
    rep = num_heads // x.size(-2)
    return x.repeat_interleave(rep, dim=-2)


def _gather_paged(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 block_table 把分页 KV Cache 拼回一条连续的 K/V。

    k_cache / v_cache: (num_blocks, block_size, Hkv, D)
    block_table:       (max_num_blocks,) int32，尾部用 -1 填充
    返回:              (seqlen, Hkv, D)
    """
    table = block_table[block_table >= 0].long()
    if table.numel() == 0:
        shape = (0,) + tuple(k_cache.shape[2:])
        return k_cache.new_zeros(shape), v_cache.new_zeros(shape)
    block_size = k_cache.size(1)
    n_blocks = (seqlen + block_size - 1) // block_size
    table = table[:n_blocks]
    k = k_cache.index_select(0, table).reshape(-1, *k_cache.shape[2:])[:seqlen]
    v = v_cache.index_select(0, table).reshape(-1, *v_cache.shape[2:])[:seqlen]
    return k, v


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    q_offset: int,
) -> torch.Tensor:
    """因果注意力内核（已展开 GQA 头）。

    q: (lq, H, D)   当前要算的 query
    k: (lk, H, D)   该序列全部历史的 key
    v: (lk, H, D)
    q_offset: 第一个 query 在整条序列里的绝对位置。

    因果掩码：第 i 个 query（绝对位置 q_offset+i）只能看到 key 位置 <= q_offset+i。
    当 prefill 带前缀缓存时 lq < lk，q_offset = lk - lq > 0，掩码必须平移，
    这是这段代码最容易写错的地方。
    """
    lq, heads, dim = q.shape
    lk = k.size(0)
    out = torch.empty((lq, heads, dim), dtype=q.dtype, device=q.device)

    for start in range(0, lq, _Q_CHUNK):
        end = min(start + _Q_CHUNK, lq)
        q_chunk = q[start:end].float()                        # (c, H, D)
        scores = torch.einsum("qhd,khd->hqk", q_chunk, k.float()) * scale   # (H, c, lk)
        # 因果掩码必须无条件加：第 i 个 query（绝对位置 q_offset+i）只能看到 key <= q_offset+i。
        # prefill 带前缀缓存时 lq < lk，q_offset = lk - lq > 0，掩码要平移 ——
        # 这是这段代码最容易写错的地方（漏掉平移，或者干脆漏掉掩码）。
        qi = torch.arange(start, end, device=q.device)[:, None]              # (c, 1)
        kj = torch.arange(lk, device=q.device)[None, :]                      # (1, lk)
        mask = kj > (q_offset + qi)                                          # 未来位置
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)                 # 在 fp32 里做 softmax
        out[start:end] = torch.einsum("hqk,khd->qhd", probs, v.float()).to(q.dtype)

    return out


# --------------------------------------------------------------------------- #
# 与 flash-attn 同名的两个接口
# --------------------------------------------------------------------------- #
def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    block_table: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """变长打包的 prefill 注意力。

    q: (total_q, H, D)  多条请求首尾相接拼成一维
    k/v: 两种形态
        block_table is None -> (total_k, Hkv, D)，就是本次新算出来的 K/V
        block_table 非 None -> (num_blocks, block_size, Hkv, D)，分页 KV Cache，
                               此时 K/V 全部从 cache 里按 block_table 取（含前缀缓存部分）
    返回: (total_q, H, D)
    """
    if not causal:
        raise NotImplementedError("T4 参考实现只覆盖 nano-vllm 用到的 causal 分支")

    scale = softmax_scale if softmax_scale is not None else q.size(-1) ** -0.5
    cu_q = cu_seqlens_q.tolist()
    cu_k = (cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q).tolist()

    outputs = []
    for b in range(len(cu_q) - 1):
        q_start, q_end = cu_q[b], cu_q[b + 1]
        k_start, k_end = cu_k[b], cu_k[b + 1]
        lq = q_end - q_start

        if block_table is not None:
            k_b, v_b = _gather_paged(k, v, block_table[b], k_end)
        else:
            k_b, v_b = k[k_start:k_end], v[k_start:k_end]

        k_b = _expand_gqa(k_b, q.size(1))
        v_b = _expand_gqa(v_b, q.size(1))
        # 本段 query 在整条序列中的起点 = 该序列 K 长度 - 本段 Q 长度
        outputs.append(_attention(q[q_start:q_end], k_b, v_b, scale, q_offset=k_end - lq))

    if not outputs:
        return q
    return torch.cat(outputs, dim=0)


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """decode 阶段的注意力：每个序列只有 1 个新 query。

    q: (B, 1, H, D)                        nano-vllm 里传的是 q.unsqueeze(1)
    k_cache/v_cache: (num_blocks, block_size, Hkv, D)
    cache_seqlens: (B,) 每条序列当前的总长度（含刚写进 cache 的那一个 token）
    block_table: (B, max_num_blocks)
    返回: (B, 1, H, D)
    """
    if q.size(1) != 1:
        raise NotImplementedError("T4 参考实现只覆盖 nano-vllm 的单 token decode")

    batch, _, heads, dim = q.shape
    scale = softmax_scale if softmax_scale is not None else dim ** -0.5
    lens = cache_seqlens.tolist()

    outputs = []
    for b in range(batch):
        seqlen = lens[b]
        k_b, v_b = _gather_paged(k_cache, v_cache, block_table[b], seqlen)
        k_b = _expand_gqa(k_b, heads)
        v_b = _expand_gqa(v_b, heads)
        # 唯一的 query 位于最后一个位置，因果掩码退化成"全部可见"
        outputs.append(_attention(q[b:b + 1, 0], k_b, v_b, scale, q_offset=seqlen - 1))

    return torch.stack(outputs, dim=0)
