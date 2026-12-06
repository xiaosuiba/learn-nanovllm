"""L04–L06 课程内容。"""

from nbcommon import md, code

# =========================================================================== #
L04 = [
    md("""
## 本节目标

`layers/attention.py` 是整个项目最核心的 76 行。看完这一节你应该能回答：

1. 一个 token 的 K/V 是怎么被**写进**分页缓存的？（`slot_mapping`）
2. prefill 和 decode 两种模式的注意力计算差在哪？
3. 前缀缓存命中时，为什么可以直接拿 `k_cache` 当 K 用？
4. 因果掩码在"只算后半段"时为什么要平移？（**最容易写错的地方**）

好消息：T4 上我们用的就是 `t4shim/attention_ref.py` 这份**纯 PyTorch 参考实现**，它和 flash-attn 语义完全一致，但每一行都能读懂。
"""),
    md("""
## 一、张量的形状约定

nano-vllm 全程用**变长打包**（varlen），没有 batch 维：

| 张量 | 形状 | 说明 |
|---|---|---|
| `q` | `(total_q, num_heads, head_dim)` | 所有请求的 query 首尾相接 |
| `k` / `v` | `(total_k, num_kv_heads, head_dim)` | GQA 下 `num_kv_heads < num_heads` |
| `k_cache` / `v_cache` | `(num_blocks, block_size, num_kv_heads, head_dim)` | 分页缓存 |
| `cu_seqlens_q` | `(batch+1,)` int32 | 累积长度，`[0, l0, l0+l1, ...]` |
| `slot_mapping` | `(total_q,)` int32 | 每个 token 写进 cache 的**线性槽位号** |
| `block_table` | `(batch, max_blocks)` int32 | 每条请求的物理块号，尾部 `-1` 填充 |

为什么不用 batch 维？因为一个 batch 里各条请求长度差很多，padding 会浪费大量算力。varlen 把 padding 彻底消掉了——代价是索引全靠 `cu_seqlens` 算。
"""),
    md("""
## 二、写入缓存：`store_kvcache` 与 slot_mapping

```python
slot = tl.load(slot_mapping_ptr + idx)     # 第 idx 个 token 该写到哪
if slot == -1: return                      # -1 表示跳过（warmup 时用）
key_offsets = idx * key_stride + tl.arange(0, D)
cache_offsets = slot * D + tl.arange(0, D)
tl.store(k_cache_ptr + cache_offsets, key)
```

`k_cache` 在显存里其实是**一维**的 `(num_blocks * block_size, num_kv_heads * head_dim)`。所谓"分页"，只是逻辑上用 `block_table` 把它切成块。

`slot` 是**线性槽位号**，不是块号：

```
slot = block_id * block_size + offset_in_block
```

`prepare_prefill` 里那段双层循环就是在算这个：

```python
for i in range(start_block, end_block):
    slot_start = seq.block_table[i] * self.block_size
    if i == start_block:
        slot_start += start % self.block_size
    ...
```

**一个 token 的物理地址 = block_table[逻辑块号] * block_size + 块内偏移**。这就是 PagedAttention 的全部秘密。
"""),
    code("labenv.show_source('layers/attention.py', 10, 41, 'store_kvcache：Triton 写的散点写入')"),
    md("""
## 三、读缓存：两种模式

```python
if context.is_prefill:
    if context.block_tables is not None:    # 前缀缓存命中
        k, v = k_cache, v_cache             # 直接读整个缓存
    o = flash_attn_varlen_func(q, k, v, ..., block_table=context.block_tables)
else:
    o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                cache_seqlens=..., block_table=...)
```

| | prefill | decode |
|---|---|---|
| 每步 query 数 | 一整段 prompt | 1 个 token |
| K/V 来源 | 本次新算的（或缓存） | 全部来自 `k_cache` |
| `cu_seqlens_k` | 等于 `cu_seqlens_q` | 不需要，用 `cache_seqlens` |
| 计算形态 | 大矩阵乘 | 逐 token 的点积（访存密集） |

**为什么前缀命中时能直接 `k, v = k_cache, v_cache`？**
因为 `store_kvcache` 刚刚已经把新算的 K/V 写进缓存了，所以缓存里就是完整的 K/V，不需要再拼。
"""),
    code("labenv.show_source('layers/attention.py', 59, 76, 'Attention.forward：两个分支')"),
    md("""
## 四、动手验证：写进缓存 → 从缓存读 → 和直接算对拍

下面用一个 6 token 的小例子，走完整条链路：

1. 造 q/k/v（模拟模型刚算出来的）
2. `store_kvcache` 写进 2 个物理块
3. 用 `block_table` 从缓存读回来算注意力
4. 和"直接用 k/v 算"对比

如果两边一致，说明分页读写的地址计算是对的。
"""),
    code("""
import torch
from nanovllm.layers.attention import store_kvcache, flash_attn_varlen_func

torch.manual_seed(0)
dev = "cuda"
H, HKV, D, BS, NB = 4, 2, 8, 4, 2      # 4 个 Q 头、2 个 KV 头、头维度 8、块大小 4、2 个块
L = 6                                   # 6 个 token，正好填满 1.5 个块
scale = D ** -0.5

q = torch.randn(L, H, D, dtype=torch.float16, device=dev)
k = torch.randn(L, HKV, D, dtype=torch.float16, device=dev)
v = torch.randn(L, HKV, D, dtype=torch.float16, device=dev)

k_cache = torch.zeros(NB, BS, HKV, D, dtype=torch.float16, device=dev)
v_cache = torch.zeros(NB, BS, HKV, D, dtype=torch.float16, device=dev)

slot_mapping = torch.arange(L, dtype=torch.int32, device=dev)   # 连续写进前 6 个槽
store_kvcache(k, v, k_cache, v_cache, slot_mapping)

flat = k_cache.reshape(-1, HKV, D)[:L]
print("缓存里的 K 与原始 K 完全一致:", torch.equal(flat, k))
"""),
    code("""
cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)      # 逻辑块 0->物理 0，1->物理 1

o_paged = flash_attn_varlen_func(
    q, k_cache, v_cache,
    cu_seqlens_q=cu, cu_seqlens_k=cu,
    max_seqlen_q=L, max_seqlen_k=L,
    softmax_scale=scale, causal=True, block_table=bt,
)
o_direct = flash_attn_varlen_func(
    q, k, v,
    cu_seqlens_q=cu, cu_seqlens_k=cu,
    max_seqlen_q=L, max_seqlen_k=L,
    softmax_scale=scale, causal=True,
)
print("从分页缓存读 vs 直接算，最大误差 =", (o_paged.float() - o_direct.float()).abs().max().item())
"""),
    md("""
## 五、最容易写错的地方：因果掩码要平移

前缀缓存命中时，`cu_seqlens_k` 比 `cu_seqlens_q` 大：

```
序列总长 12： [ 0  1  2  3  4  5  6  7 | 8  9 10 11 ]
                └──── 已缓存 8 个 ────┘  └─ 本次只算 4 个 ─┘
```

此时 `q` 只有 4 行，但它要看到前 12 个位置。第 0 行 query（绝对位置 8）能看到 key 0..8。

如果照着"普通 causal"写成 `kj > qi`，第 0 行就只能看到 key 0，全错。正确写法是：

```python
mask = kj > (q_offset + qi)      # q_offset = lk - lq = 8
```

下面把 `q_offset` 强行改成 0，看看错得多离谱：
"""),
    code("""
import torch.nn.functional as F
from t4shim import attention_ref as A

torch.manual_seed(1)
L_full, cached, BS = 12, 8, 4
NB = 3
q_all = torch.randn(L_full, H, D, dtype=torch.float16, device=dev)
k_all = torch.randn(L_full, HKV, D, dtype=torch.float16, device=dev)
v_all = torch.randn(L_full, HKV, D, dtype=torch.float16, device=dev)

k_cache = torch.zeros(NB, BS, HKV, D, dtype=torch.float16, device=dev)
v_cache = torch.zeros(NB, BS, HKV, D, dtype=torch.float16, device=dev)
k_cache[:] = k_all.reshape(NB, BS, HKV, D)
v_cache[:] = v_all.reshape(NB, BS, HKV, D)

q_new = q_all[cached:]
cu_q = torch.tensor([0, L_full - cached], dtype=torch.int32, device=dev)
cu_k = torch.tensor([0, L_full], dtype=torch.int32, device=dev)
bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)

kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=L_full - cached,
          max_seqlen_k=L_full, softmax_scale=scale, causal=True, block_table=bt)

correct = flash_attn_varlen_func(q_new, k_cache, v_cache, **kw)

_orig = A._attention
A._attention = lambda q, k, v, s, q_offset: _orig(q, k, v, s, 0)   # 把偏移强行清零
buggy = flash_attn_varlen_func(q_new, k_cache, v_cache, **kw)
A._attention = _orig

# 第三方参考：全序列因果，取最后 4 行
kk = k_all.float().repeat_interleave(H // HKV, 1).transpose(0, 1)
vv = v_all.float().repeat_interleave(H // HKV, 1).transpose(0, 1)
qq = q_all.float().transpose(0, 1)
ref = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True, scale=scale).transpose(0, 1)[cached:]

print("正确实现 vs 参考  :", (correct.float() - ref).abs().max().item())
print("偏移置零 vs 参考  :", (buggy.float() - ref).abs().max().item(), " <- 错得离谱")
"""),
    md("""
## 小结与思考

| 机制 | 实现方式 |
|---|---|
| 写入 | `slot_mapping` 给出每个 token 的线性槽位，Triton 核散点写入 |
| 读取 | `block_table` 把逻辑块号映射成物理块号，按需 gather |
| prefill | 变长打包 + 因果掩码，`q_offset` 处理"只算后半段" |
| decode | 每条请求 1 个 query，`cache_seqlens` 决定看多长 |

**思考题**

1. `store_kvcache` 里 `if slot == -1: return` 是干什么用的？（提示：看 `prepare_prefill` 里 warmup 那段 `if not seq.block_table: continue`）
2. decode 时 `slot_mapping = block_table[-1] * block_size + last_block_num_tokens - 1`，为什么是 `-1`？
3. 如果 `block_size` 不是 256 而是 4，`slot_mapping` 会有什么变化？为什么 nano-vllm 强制要求 `block_size % 256 == 0`？（提示：flash-attn 的 page 对齐要求）

下一节 **L05** 往上看一层：这些 q/k/v 是从哪来的，模型结构和 HF 权重怎么对上。
"""),
]


# =========================================================================== #
L05 = [
    md("""
## 本节目标

1. 看懂 `models/qwen3.py` 的模块树，以及它和 HF 权重名的映射关系
2. 理解 `packed_modules_mapping` 为什么存在
3. **动手验证**：nano-vllm 和 transformers 对同一段输入算出的 logits 是否一致
4. 理解 TP（张量并行）的切分方式，以及单卡时为什么退化

第 3 点是最有说服力的验证——如果 logits 对得上，说明 RoPE、RMSNorm、GQA、残差连接**全部**实现正确。
"""),
    md("""
## 一、模块树

```
Qwen3ForCausalLM
├── model: Qwen3Model
│   ├── embed_tokens : VocabParallelEmbedding
│   ├── layers[0..27] : Qwen3DecoderLayer
│   │   ├── input_layernorm            : RMSNorm
│   │   ├── self_attn : Qwen3Attention
│   │   │   ├── qkv_proj : QKVParallelLinear   (q/k/v 合成一个)
│   │   │   ├── q_norm / k_norm : RMSNorm      (Qwen3 特有！)
│   │   │   ├── rotary_emb : RotaryEmbedding
│   │   │   ├── attn : Attention               (L04 讲的)
│   │   │   └── o_proj : RowParallelLinear
│   │   ├── post_attention_layernorm   : RMSNorm
│   │   └── mlp : Qwen3MLP
│   │       ├── gate_up_proj : MergedColumnParallelLinear  (gate/up 合成一个)
│   │       ├── act_fn : SiluAndMul
│   │       └── down_proj : RowParallelLinear
│   └── norm : RMSNorm
└── lm_head : ParallelLMHead
```

两处"合并"是 HF 权重名和 nano-vllm 参数名对不上的根源：

| HF 权重名 | nano-vllm 参数名 | 怎么合 |
|---|---|---|
| `q_proj.weight` | `qkv_proj.weight[0:q_size]` | 按输出维拼接 |
| `k_proj.weight` | `qkv_proj.weight[q_size:q_size+kv]` | |
| `v_proj.weight` | `qkv_proj.weight[q_size+kv:]` | |
| `gate_proj.weight` | `gate_up_proj.weight[0:inter]` | 按输出维拼接 |
| `up_proj.weight` | `gate_up_proj.weight[inter:]` | |

合并的目的是**一次矩阵乘代替三次**——GPU 上少一次 kernel 启动就少一次开销。
"""),
    code("labenv.show_source('models/qwen3.py', 186, 204, 'packed_modules_mapping：权重名翻译表')"),
    md("""
## 二、权重加载：`loader.py` 的 20 行

```python
for k in packed_modules_mapping:          # 遍历翻译表
    if k in weight_name:                  # 'q_proj' in 'model.layers.0.self_attn.q_proj.weight'
        v, shard_id = packed_modules_mapping[k]
        param_name = weight_name.replace(k, v)     # -> 'qkv_proj'
        weight_loader(param, tensor, shard_id)     # 带 shard_id 的加载器知道写哪一段
```

妙处在于：每个 `nn.Parameter` 上挂了一个 `weight_loader` 方法（`self.weight.weight_loader = self.weight_loader`）。加载器只负责"这个参数该怎么切、切完写哪"，`load_model` 只负责遍历文件。

TP > 1 时，`weight_loader` 同时承担**切分**职责：`ColumnParallelLinear` 按输出维切，`RowParallelLinear` 按输入维切。单卡（tp=1）时 `chunk(1)` 不切，退化成普通 `F.linear`。
"""),
    md("""
## 三、动手：和 transformers 对拍 logits

这里不用 `LLM`（那会顺带建 KV Cache、跑 warmup），而是直接复现 `ModelRunner.__init__` 干的事：

```python
dist.init_process_group(...)          # LinearBase 要读 rank / world_size
torch.set_default_dtype(fp16)
torch.set_default_device("cuda")
model = Qwen3ForCausalLM(hf_config)
load_model(model, path)
```

看清了吧——**模型构建就这 5 行**，剩下的都是显存管理和调度。
"""),
    code("""
import torch, torch.distributed as dist
from transformers import AutoConfig

if not dist.is_initialized():
    dist.init_process_group("nccl", init_method="tcp://localhost:2345", world_size=1, rank=0)
torch.cuda.set_device(0)

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model

hf_config = AutoConfig.from_pretrained(str(labenv.MODEL_PATH))
torch.set_default_dtype(torch.float16)
torch.set_default_device("cuda")

model = Qwen3ForCausalLM(hf_config)
load_model(model, str(labenv.MODEL_PATH))
torch.set_default_device("cpu")
torch.set_default_dtype(torch.float32)

n_param = sum(p.numel() for p in model.parameters())
print(f"参数量 {n_param/1e6:.1f}M   权重 dtype {model.model.embed_tokens.weight.dtype}")
"""),
    code("""
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(str(labenv.MODEL_PATH))
text = "The capital of France is"
ids = tok(text, return_tensors="pt").input_ids[0].to("cuda")
pos = torch.arange(len(ids), device="cuda")

with torch.inference_mode():
    hidden = model(ids, pos)                    # (seq, hidden)
    logits_nano = model.compute_logits(hidden)  # (seq, vocab)

hf_model = AutoModelForCausalLM.from_pretrained(
    str(labenv.MODEL_PATH), torch_dtype=torch.float16, device_map="cuda")
with torch.inference_mode():
    logits_hf = hf_model(ids[None]).logits[0]

diff = (logits_nano.float() - logits_hf.float()).abs()
print(f"token 数 {len(ids)}")
print(f"logits 最大绝对误差 = {diff.max().item():.4f}")
print(f"logits 平均绝对误差 = {diff.mean().item():.6f}")
print(f"最后一个位置 argmax 一致: {logits_nano[-1].argmax().item()} vs {logits_hf[-1].argmax().item()}")
print(f"最后一个位置 top-5: {tok.decode(logits_nano[-1].topk(5).indices)}")
"""),
    md("""
误差应该在 1e-2 量级（fp16 累加的正常误差），argmax 完全一致。如果误差到 1e-1 以上，说明某个实现细节错了。

**这一步为什么重要**：nano-vllm 用自己的 RoPE（`apply_rotary_emb` 手动写 cos/sin 乘法）、自己的 RMSNorm（先转 fp32 再算）、自己的 GQA 广播。任何一处写错，logits 都会明显偏离。对拍通过 = 这些算子都对了。
"""),
    code("""
del hf_model
torch.cuda.empty_cache()
print(f"显存已释放，当前 {torch.cuda.memory_allocated()/2**30:.2f} GiB")
"""),
    md("""
## 四、张量并行（单卡只能读代码）

T4 只有一张卡，跑不了 `tensor_parallel_size=2`，但切分逻辑值得看懂——它是 vLLM 的招牌能力之一。

**列并行**（`ColumnParallelLinear`）：按**输出维**切，每个 rank 拿 `output_size / tp` 行。

```
W (6, 4)  ->  rank0: W[0:3]   rank1: W[3:6]
输入 x 每个 rank 都要完整一份，输出各自一半
```

**行并行**（`RowParallelLinear`）：按**输入维**切，最后 `all_reduce` 求和。

```
W (6, 4)  ->  rank0: W[:, 0:2]   rank1: W[:, 2:4]
输出各自部分和，all_reduce 才是完整结果
```

一个 MLP 里 `gate_up_proj`（列并行）→ 激活 → `down_proj`（行并行），中间**不需要通信**，只在最后 all_reduce 一次。这就是 Megatron 的经典切法。
"""),
    code("""
# 纯 CPU 演示切分方式（不需要多卡）
W = torch.arange(24, dtype=torch.float32).reshape(6, 4)
print("原始 gate_proj.weight (6, 4):\\n", W)
print("\\n列并行 tp=2 -> rank0 拿前 3 行:\\n", W.chunk(2, dim=0)[0])
print("\\n行并行 tp=2 -> rank0 拿前 2 列:\\n", W.chunk(2, dim=1)[0])
"""),
    md("""
## 小结与思考

| 问题 | 答案 |
|---|---|
| q/k/v 三个权重怎么变成一个 `qkv_proj`？ | `packed_modules_mapping` + 带 `shard_id` 的 `weight_loader` |
| 单卡时 TP 代码会拖慢吗？ | 不会，`chunk(1)` 退化成恒等，`all_reduce` 被 `tp_size > 1` 跳过 |
| Qwen3 和 Qwen2 在结构上差什么？ | 多了 `q_norm` / `k_norm`（对 head_dim 做 RMSNorm），见 `if not self.qkv_bias` 分支 |

**思考题**

1. 为什么 `Qwen3Attention.__init__` 里用 `if not self.qkv_bias` 来判断要不要加 q_norm/k_norm？这个条件和"是否有 bias"有什么内在联系？
2. `RowParallelLinear.forward` 里 `bias if self.tp_rank == 0 else None`——为什么只在 rank0 加 bias？
3. 试着把 `torch.set_default_dtype(torch.float32)` 后重建模型再对拍一次，误差会变小吗？为什么生产环境不用 fp32？

下一节 **L06** 看最后一步：logits 怎么变成 token。
"""),
]


# =========================================================================== #
L06 = [
    md("""
## 本节目标

`layers/sampler.py` 只有 5 行，但藏着两个值得琢磨的点：

1. 为什么用 `probs / Exp(1)` 再 `argmax`，而不是 `torch.multinomial`？
2. 为什么 `temperature` 不允许是 0（连 greedy 都不行）？
"""),
    code("labenv.show_source('layers/sampler.py', 5, 12, 'Sampler：5 行完成采样')"),
    md("""
## 一、Gumbel-max 技巧

按概率 `p` 采样，最直观的做法是算累积分布再查表（`torch.multinomial` 内部就是这么做的），需要排序或二分。

Gumbel-max 换了个思路：

> 给每个 logit 加一个 Gumbel 噪声，然后取 argmax，结果就服从 softmax 分布。

Gumbel 噪声可以用 `-log(-log(U))` 生成，而 `U ~ Uniform(0,1)` 又可以写成 `Exp(1)` 的变换。nano-vllm 用的是等价的简化形式：

```python
probs / Exponential(1)   # 然后 argmax
```

**为什么这个式子和 Gumbel-max 等价？**

```
argmax_i  p_i / E_i          （E_i ~ Exp(1)）
= argmax_i  log p_i - log E_i
= argmax_i  log p_i + G_i     （G_i = -log E_i 服从标准 Gumbel）
```

最后一行正是 Gumbel-max。数学上等价，实现上少了一次 log 和一次除法。

**好处**：整个操作是"逐元素运算 + 一次 argmax"，**完全并行、不需要排序**，在 GPU 上比 multinomial 快，而且对 `torch.compile` 友好（无动态控制流）。
"""),
    code("""
import torch
from nanovllm.layers.sampler import Sampler

sampler = Sampler()
logits = torch.tensor([[2.0, 1.0, 0.5, -1.0, 0.0]], device="cuda")
temp = torch.tensor([1.0], device="cuda")

# 采 20000 次，统计各 token 的出现频率
N = 20000
out = sampler(logits.expand(N, -1), temp.expand(N))
freq = torch.bincount(out, minlength=5).float() / N

theory = torch.softmax(logits[0], dim=-1)
print(f"{'token':>6} {'实测频率':>10} {'理论概率':>10}")
for i in range(5):
    print(f"{i:>6} {freq[i].item():>10.4f} {theory[i].item():>10.4f}")
"""),
    md("""
实测频率和理论 softmax 概率应该基本吻合（误差在 1/sqrt(N) 量级，约 0.007）。

**注意这里有个坑**：`Sampler.forward` 被 `@torch.compile` 包着，第一次调用会触发编译，可能要等十几秒。如果你在 `NANOVLLM_NO_COMPILE=1` 下跑，就是普通的 eager 执行。
"""),
    md("""
## 二、temperature 在做什么

```python
logits = logits.float().div_(temperatures.unsqueeze(dim=1))
```

温度就是**给 logits 除一个数**：

- `T < 1` → logits 差距被放大 → 分布更尖 → 更确定
- `T > 1` → 差距被压平 → 分布更平 → 更随机

下面看同一个 logits 在不同温度下的熵：
"""),
    code("""
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.5, -1.0, 0.0], device="cuda")
print(f"{'T':>6} {'熵(nats)':>10} {'top1 概率':>10}  分布")
for T in [0.1, 0.5, 1.0, 2.0, 10.0]:
    p = torch.softmax(logits / T, dim=-1)
    ent = -(p * p.log()).sum().item()
    bar = "".join("█" * int(x * 40) + " " for x in p.tolist())
    print(f"{T:>6} {ent:>10.3f} {p.max().item():>10.3f}  {bar}")
"""),
    md("""
## 三、为什么 temperature 不能是 0

```python
def __post_init__(self):
    assert self.temperature > 1e-10, "greedy sampling is not permitted"
```

因为 `logits / 0` 会得到 `inf`，然后 `softmax` 得到 `nan`。而 greedy（直接 argmax）在这个实现里**没有单独分支**——作者选择直接禁止，把 greedy 的活交给 `T=1e-5` 这种极小值近似。

这也是一个设计取向：**代码里不留特例分支**。vLLM 有 `greedy` 的快速路径，nano-vllm 为了 1200 行能读完，砍掉了。

> 顺带一提：Qwen3 是 thinking 模型，`temperature=0.6` 是官方推荐值。设成 1.0 会明显发散。
"""),
    md("""
## 小结与思考

| 问题 | 答案 |
|---|---|
| 为什么不排序/累积分布？ | Gumbel-max 把采样变成"逐元素 + argmax"，完全并行 |
| `probs / Exp(1)` 是什么？ | Gumbel-max 的等价简化形式 |
| temperature 的物理意义 | logits 缩放因子，控制分布熵 |
| 为什么禁 greedy | 无特例分支，`logits/0` 会 nan |

**思考题**

1. `logits.float()` 这一步不能省吗？直接在 fp16 上算 softmax 会怎样？（提示：`exp` 溢出）
2. 如果要在 nano-vllm 里加 top-k 采样，改哪一行？会不会破坏 `torch.compile`？
3. `probs.div_(...)` 用了 in-place 的 `div_`，为什么可以？如果 `probs` 后面还要用会出什么问题？

下一节 **L07** 把整条链路跑起来做性能剖析，并逐个开关优化项，看它们在 T4 上到底值不值。
"""),
]

LESSONS = {
    "L04_Attention与分页KV_Cache": L04,
    "L05_模型结构与权重加载": L05,
    "L06_采样器": L06,
}
