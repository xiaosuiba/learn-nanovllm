"""L01–L03 课程内容。"""

from nbcommon import md, code

# =========================================================================== #
L01 = [
    md("""
## 本节目标

1. 搞清楚**为什么 T4 需要打补丁**（这是你在这张卡上跑 nano-vllm 的第一道墙）
2. 认识项目的目录结构，知道 1200 行代码分别管什么
3. 端到端跑通一次 `generate`，建立"它能跑"的信心

前置：这个 notebook 之前，请先在 Colab 里执行过一次

```
!python /content/nano-vllm-lab/colab_setup.py
```

它负责克隆 nano-vllm、装依赖、打补丁、下载 Qwen3-0.6B。
"""),
    md("""
## 一、T4 撞的两堵墙

nano-vllm 的 README 拿 RTX 4070 做基准，默认你在 Ampere 及以上的卡上跑。T4 是 2018 年的 Turing 架构，差了两代：

| 项目 | RTX 4070 / A100 | **T4（你手上这台）** | 后果 |
|---|---|---|---|
| 算力等级 | sm89 / sm80 | **sm75** | `flash-attn` v2 的 CUDA kernel 只编译了 sm80+，`pip install` 找不到 wheel，源码编译也会失败 |
| bf16 支持 | 原生 | **不支持** | Qwen3 权重是 bf16，`torch.set_default_dtype(bf16)` 之后一算矩阵乘就报错 |

所以直接 `pip install git+https://github.com/GeeeekExplorer/nano-vllm.git` 一定失败。`colab_setup.py` 的做法是：

- 装依赖时用 `--no-deps`，**故意跳过 flash-attn**
- 用一个纯 PyTorch 写的注意力实现顶替它
- 把 bf16 降级成 fp16
"""),
    md("""
## 二、补丁改了什么（只有 3 处）

**① `layers/attention.py`** —— 导入失败就退回本地实现：

```python
try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except Exception:
    ...
    from t4shim.attention_ref import flash_attn_varlen_func, flash_attn_with_kvcache
```

**② `engine/model_runner.py`** —— dtype 降级（只在不支持 bf16 的卡上生效）：

```python
def _resolve_dtype(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype
```

**③ `__init__.py`** —— 允许用环境变量全局关掉 `torch.compile`（T4 上编译一次要几十秒，调试时很碍事）。

三处改动都带 `# [T4-PATCH]` 标记，`python t4shim/patch.py --revert` 可随时还原成上游原样。

> 注意：这不是"绕过问题"，而是把不可用的算子换成**看得懂的等价实现**。
> L04 会把这份替代实现逐行拆开讲 —— 它其实是理解 paged attention 最好的教材。
"""),
    code("""
import torch
from labenv import NANO_DIR

cap = torch.cuda.get_device_capability(0)
print(f"算力 sm{cap[0]}{cap[1]}   原生 bf16 = {torch.cuda.is_bf16_supported()}")
print()
for rel in ["layers/attention.py", "engine/model_runner.py", "__init__.py"]:
    txt = (NANO_DIR / "nanovllm" / rel).read_text(encoding="utf-8")
    print(f"{rel:<28} T4-PATCH × {txt.count('[T4-PATCH]')}")
"""),
    md("""
## 三、项目结构：1200 行拆成四层

跑一下下面的 `tree()`，先有个整体印象。读法建议：**从 `llm.py` 往下追调用链**，而不是按目录顺序读。
"""),
    code("labenv.tree()"),
    md("""
| 目录 | 文件 | 职责 | 关键概念 |
|---|---|---|---|
| `engine/` | `llm_engine.py` | 对外门面：`add_request` / `step` / `generate` | 主循环 |
| | `scheduler.py` | 决定每一步跑哪些请求、prefill 还是 decode | waiting / running 两个队列 |
| | `block_manager.py` | KV Cache 的分配、回收、前缀复用 | 分页、hash 链、ref_count |
| | `model_runner.py` | 把 Sequence 摊平成 tensor，跑模型，采样 | slot_mapping、cu_seqlens |
| | `sequence.py` | 一条请求的全部状态 | 四个计数器 |
| `layers/` | `attention.py` | paged attention 的读写 | **本项目的核心** |
| | `linear.py` | TP 切分的各种 Linear | Column/Row Parallel |
| | `layernorm.py` `activation.py` `rotary_embedding.py` `sampler.py` | 算子级实现 | 都用 `torch.compile` 包了 |
| `models/` | `qwen3.py` | Qwen3 的模型结构 | 与 HF 权重名的映射 |
| `utils/` | `context.py` | 用全局变量传"这一步的元信息" | 为什么要用全局变量 |
| | `loader.py` | 读 safetensors 填参数 | packed modules |

一个关键设计：`utils/context.py` 用**模块级全局变量**传 `slot_mapping` / `cu_seqlens` 这些每步都变的元信息。原因是 `nn.Module.forward` 的签名被 HF 权重加载和 `torch.compile` 绑死了，塞不进额外参数，作者选了最省事的做法。
"""),
    md("""
## 四、端到端跑一次

注意下面用 `labenv.make_llm()`，它和你可能见过的 `example.py` 有两处不同，都是为 T4 调的：

| 参数 | example.py | 这里 | 原因 |
|---|---|---|---|
| `enforce_eager` | `True` | `True` | 先关 CUDA Graph，行为好观察（L07 再打开对比） |
| `max_num_batched_tokens` | 16384 | **4096** | 纯 PyTorch 注意力很吃显存，warmup 一次 16384 token 会直接 OOM |
"""),
    code("""
import labenv, torch
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(str(labenv.MODEL_PATH))
llm = labenv.make_llm()

questions = ["用一句话解释什么是 KV Cache。", "1+1 等于几？只回答数字。"]
prompts = [
    tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    for q in questions
]
outs = llm.generate(prompts, SamplingParams(temperature=0.6, max_tokens=64))
"""),
    md("""
跑的过程中会看到一个 tqdm 进度条，后缀长这样：

```
Generating: 100%|██████| 2/2 [00:12<00:00, Prefill: 1200tok/s, Decode: 45tok/s]
```

- **Prefill**：一次把整段 prompt 喂进去的那一步的吞吐。这一步是**矩阵乘密集**，GPU 打满，吞吐高
- **Decode**：每步只生成 1 个 token 的那一段的吞吐。这一步是**访存密集**，GPU 利用率极低

这两个数字差 20~50 倍，是整个推理引擎所有优化的出发点。后面 L07 会专门量化。
"""),
    code("""
for q, o in zip(questions, outs):
    print("=" * 64)
    print("Q:", q)
    print("A:", o["text"])
    print("   ", len(o["token_ids"]), "tokens")
"""),
    md("""
## 小结与思考

T4 上这套环境能跑，靠的是三处补丁。代价是注意力走纯 PyTorch，**比 flash-attn 慢一个数量级**——但这恰好是本教程的机会：flash-attn 里的 tiling、mask、softmax 全是黑盒，而 `t4shim/attention_ref.py` 是摊开的。

**思考题**

1. 为什么 `colab_setup.py` 要用 `pip install -e . --no-deps`，而不是直接 `pip install -e .`？
2. 如果这台机器是 A100（sm80），补丁里哪几处会"自动失效"？为什么这么设计？
3. 观察上面输出的 Decode 吞吐。如果 batch 里只有 1 条请求，这个数字主要由什么决定？

下一节 **L02** 我们不碰 GPU，纯 CPU 把 `Sequence` 和 `Scheduler` 跑一遍，看清楚一次 `generate` 的调度骨架。
"""),
]


# =========================================================================== #
L02 = [
    md("""
## 本节目标

不加载模型、不碰 GPU，只用 CPU 把**调度层**跑一遍：

1. `Sequence` 里的四个计数器分别是什么，谁在改它们
2. `Scheduler.schedule()` 凭什么决定这一步是 prefill 还是 decode
3. chunked prefill 是怎么切分的
4. 显存不够时 `preempt` 怎么抢占

> 这一节的所有代码都能在没有 GPU 的机器上跑，因为调度层是纯 Python 数据结构。
"""),
    md("""
## 一、Sequence：一条请求的全部状态

`Sequence` 是引擎里的"唯一真相"。模型层只读它，调度层改它。最容易被绕晕的是四个计数器：

| 字段 | 含义 | 谁改 |
|---|---|---|
| `num_tokens` | 当前序列总长度（prompt + 已生成） | `append_token` |
| `num_prompt_tokens` | prompt 长度，固定不变 | 构造时 |
| `num_cached_tokens` | **已经写进 KV Cache 的 token 数** | `postprocess` |
| `num_scheduled_tokens` | 本步要算几个 token | `schedule` |
| `num_completion_tokens` | 已生成数 = `num_tokens - num_prompt_tokens` | 只读属性 |

关键区分：`num_tokens` 是"逻辑上有多长"，`num_cached_tokens` 是"物理上算到哪了"。两者只在**一步中间**不相等——chunked prefill 正在切的时候。
"""),
    code("""
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

Sequence.block_size = 256

s = Sequence(list(range(600)), SamplingParams(max_tokens=8))
print("num_tokens          =", s.num_tokens)
print("num_prompt_tokens   =", s.num_prompt_tokens)
print("num_cached_tokens   =", s.num_cached_tokens)
print("num_scheduled_tokens=", s.num_scheduled_tokens)
print("num_blocks          =", s.num_blocks, "  (600 / 256 向上取整)")
print("block_table         =", s.block_table, "  (还没分配)")
print("last_block_num_tokens=", s.last_block_num_tokens)
"""),
    md("""
## 二、Scheduler 的两条队列

`Scheduler` 只有两个队列：

```
waiting: [还没算完 prefill 的请求]   running: [已经在逐 token 生成的请求]
```

`schedule()` 的优先级是 **prefill 绝对优先**：只要 waiting 里还有能塞下的请求，就返回 `is_prefill=True`；waiting 空了才走 decode。

下面构造一个 Scheduler。注意 `Config` 只读模型的 `config.json`，不需要 GPU：

```python
cfg = Config(model_path)          # 只解析 config.json
cfg.num_kvcache_blocks = 16       # 真实值要等 GPU 上量出来，这里先给个小的便于观察
```
"""),
    code("""
import labenv
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler

cfg = Config(str(labenv.MODEL_PATH))
cfg.num_kvcache_blocks = 16
cfg.eos = 151645                 # Qwen3 的 <|im_end|>
print("block_size =", cfg.kvcache_block_size)
print("max_num_batched_tokens =", cfg.max_num_batched_tokens)
print("max_num_seqs =", cfg.max_num_seqs)
print("KV blocks =", cfg.num_kvcache_blocks, "-> 最多缓存", cfg.num_kvcache_blocks * cfg.kvcache_block_size, "token")

sch = Scheduler(cfg)
"""),
    md("""
## 三、第一步：三条请求一起 prefill

塞三条长度 600 / 300 / 1200 的请求。总和 2100 < 16384，所以能一次全塞进去。
"""),
    code("""
for n in (600, 300, 1200):
    sch.add(Sequence(list(range(n)), SamplingParams(max_tokens=4)))

seqs, is_prefill = sch.schedule()
print("is_prefill =", is_prefill)
print(f"{'seq_id':>6} {'num_tokens':>10} {'scheduled':>9} {'blocks':>6} {'block_table'}")
for s in seqs:
    print(f"{s.seq_id:>6} {s.num_tokens:>10} {s.num_scheduled_tokens:>9} {len(s.block_table):>6} {s.block_table}")
print("\\nwaiting =", [s.seq_id for s in sch.waiting], "  running =", [s.seq_id for s in sch.running])
"""),
    md("""
观察三件事：

1. `block_table` 长度 = `ceil(num_tokens / 256)`，这是 KV Cache 的分页表
2. 三条请求的 `num_scheduled_tokens` 就是它们各自的全长——prefill 一次算完
3. 三条都从 waiting 挪到了 running（因为 prefill 一次就做完了）

接下来 `postprocess` 会把这一步的结果"记账"：`num_cached_tokens += num_scheduled_tokens`，然后追加一个新 token。
"""),
    code("""
# 模拟模型输出：随便给个 token id
fake_tokens = [1234] * len(seqs)
sch.postprocess(seqs, fake_tokens, is_prefill=True)

for s in seqs:
    print(f"seq {s.seq_id}: num_tokens={s.num_tokens}  cached={s.num_cached_tokens}  "
          f"completion={s.num_completion_tokens}  status={s.status.name}")
"""),
    md("""
现在 waiting 空了，下一次 `schedule()` 必然走 decode 分支：每条 running 的请求各算 1 个 token。
"""),
    code("""
seqs, is_prefill = sch.schedule()
print("is_prefill =", is_prefill, "  (False 就是 decode)")
print("本步每条的 num_scheduled_tokens =", [s.num_scheduled_tokens for s in seqs])
print("slot_mapping 会是:  seq.block_table[-1] * 256 + last_block_num_tokens - 1")
for s in seqs:
    print(f"  seq {s.seq_id}: {s.block_table[-1]} * 256 + {s.last_block_num_tokens} - 1 = "
          f"{s.block_table[-1] * 256 + s.last_block_num_tokens - 1}")
"""),
    md("""
## 四、chunked prefill：把长 prompt 切成几块

把 `max_num_batched_tokens` 调到 8，再看一条 600 token 的请求会怎样。你会看到 `num_scheduled_tokens = 8`，而且**请求还留在 waiting 里**——因为它没算完，下一轮接着算。

这就是 chunked prefill：用"多跑几步"换"不把长请求饿死短请求"。
"""),
    code("""
cfg2 = Config(str(labenv.MODEL_PATH))
cfg2.num_kvcache_blocks = 16
cfg2.eos = 151645
cfg2.max_num_batched_tokens = 8          # 故意调到极小
sch2 = Scheduler(cfg2)

sch2.add(Sequence(list(range(600)), SamplingParams(max_tokens=4)))
for step in range(3):
    seqs, is_prefill = sch2.schedule()
    s = seqs[0]
    print(f"step{step}: is_prefill={is_prefill}  scheduled={s.num_scheduled_tokens}  "
          f"cached={s.num_cached_tokens}/{s.num_tokens}  status={s.status.name}  "
          f"waiting={len(sch2.waiting)}")
    sch2.postprocess(seqs, [0] * len(seqs), is_prefill)
"""),
    md("""
看 `cached` 那列：0 → 8 → 16，每次推进 8 个 token。注意 `status` 一直是 `WAITING`，说明它还没被挪进 running。

> 代码里有一句 `if remaining < num_tokens and scheduled_seqs: break`，
> 意思是"chunked prefill 只允许切第一条请求"——否则一步里混着多个半截请求，`cu_seqlens` 会很难对齐。
"""),
    md("""
## 五、显存不够时：preempt

把 KV block 数量压到极小（2 块 = 512 token），然后塞三条各 600 token 的请求。第一条能塞下，后面两条会因为 `can_allocate` 返回 -1 而排队。
"""),
    code("""
cfg3 = Config(str(labenv.MODEL_PATH))
cfg3.num_kvcache_blocks = 3
cfg3.eos = 151645
sch3 = Scheduler(cfg3)

for i in range(3):
    sch3.add(Sequence(list(range(600)), SamplingParams(max_tokens=4)))

seqs, is_prefill = sch3.schedule()
print("本步实际调度:", [(s.seq_id, len(s.block_table)) for s in seqs])
print("仍排队:", [s.seq_id for s in sch3.waiting])
print("空闲 block 数:", len(sch3.block_manager.free_block_ids))
"""),
    md("""
只剩 0 块空闲时，如果还在 decode 的请求要"追加新块"（序列长度刚好跨过 256 的整数倍），`can_append` 就会返回 False，触发 `preempt`：把最末尾的请求踢回 waiting，释放它的块，让它之后**从头重新 prefill**。

代价很直观：被抢占的请求白算了。这就是 `gpu_memory_utilization` 和 `max_num_seqs` 需要调参的原因。

```
        add()                 prefill 完成
  ┌──────────┐  schedule()  ┌──────────┐
  │ waiting  │ ───────────► │ running  │ ──► FINISHED
  └──────────┘              └──────────┘
        ▲                         │
        └─────── preempt() ───────┘
                （显存不够，回炉重造）
```
"""),
    md("""
## 小结与思考

调度层的全部智慧就在 `scheduler.py` 那 70 行里：

- **prefill 优先**，waiting 空了才 decode
- **chunked prefill** 只切第一条，保证 `cu_seqlens` 简单
- **preempt** 是显存不够时的兜底，代价是重复计算

**思考题**

1. `postprocess` 里为什么先 `hash_blocks` 再 `num_cached_tokens += num_scheduled_tokens`？顺序反了会怎样？
2. 如果 `max_num_seqs=1`，上面第一个实验会变成什么样？动手改一下。
3. chunked prefill 期间 `seq.status` 一直是 `WAITING`，但它已经被 `scheduled_seqs` 引用了。这样设计会不会导致同一条请求被重复加入 running？

下一节 **L03** 深入 `BlockManager`，看 `block_table` 里的数字是怎么被分配、复用、回收的。
"""),
]


# =========================================================================== #
L03 = [
    md("""
## 本节目标

1. 算清楚 KV Cache 到底吃多少显存（这是 T4 上最现实的问题）
2. 手工跑一遍 `BlockManager` 的分配 / 回收
3. 看懂**前缀缓存**（prefix caching）是怎么靠 hash 链实现的

`BlockManager` 是 vLLM 那套 PagedAttention 的"朴素版"：没有 swap、没有 eviction 策略，只有引用计数和 hash 复用。正因为它简单，反而更适合学。
"""),
    md("""
## 一、KV Cache 显存账本

公式在 `model_runner.allocate_kv_cache()` 里，只有一行：

```python
block_bytes = 2 * num_hidden_layers * block_size * num_kv_heads * head_dim * dtype.itemsize
```

拆开看：

| 因子 | 含义 |
|---|---|
| `2` | K 和 V 各一份 |
| `num_hidden_layers` | 每层都有自己的 KV |
| `block_size` | 一个 block 存 256 个 token |
| `num_kv_heads * head_dim` | 每个 token 的 KV 向量长度（注意是 **kv_heads**，GQA 下比 heads 小得多） |
| `itemsize` | fp16 = 2 字节 |

然后：

```python
num_kvcache_blocks = (total * util - used - peak + current) // block_bytes
```

意思是"把显存用到 `gpu_memory_utilization` 为止，剩下的全给 KV Cache"。
"""),
    code("""
from transformers import AutoConfig
import labenv

hc = AutoConfig.from_pretrained(str(labenv.MODEL_PATH))
head_dim = getattr(hc, "head_dim", hc.hidden_size // hc.num_attention_heads)

print(f"num_hidden_layers     = {hc.num_hidden_layers}")
print(f"num_attention_heads   = {hc.num_attention_heads}")
print(f"num_key_value_heads   = {hc.num_key_value_heads}   <- GQA，KV 头比 Q 头少")
print(f"head_dim              = {head_dim}")
print(f"hidden_size           = {hc.hidden_size}")
print()

block_bytes = 2 * hc.num_hidden_layers * 256 * hc.num_key_value_heads * head_dim * 2
print(f"一个 block(256 token) 的 KV 占用 = {block_bytes / 2**20:.2f} MiB")
print(f"1024 个 block  = {block_bytes * 1024 / 2**30:.2f} GiB  (约 {1024*256:,} token)")
"""),
    md("""
Qwen3-0.6B 只有 28 层、8 个 KV 头、head_dim=128，一个 block 才 1.75 MiB。T4 的 15 GiB 显存里模型权重占 1.2 GiB，剩下 10 GiB 左右能给 KV Cache，够存 **五六十万 token**。

对比一下 Qwen3-8B（36 层、8 KV 头、head_dim=128）：一个 block 2.25 MiB，看着差不多，但它的权重就占 16 GiB，T4 根本装不下。**小模型是 T4 上唯一现实的选择。**
"""),
    md("""
## 二、BlockManager 的三个数据结构

```python
self.blocks: list[Block]              # 所有物理块
self.hash_to_block_id: dict[int, int] # 内容 hash -> 块号（前缀缓存用）
self.free_block_ids: deque[int]       # 空闲块，从左边取
self.used_block_ids: set[int]         # 已占用的块
```

`Block` 只有三个字段：`block_id`、`ref_count`、`hash`。**`ref_count` 是共享的关键**——两条请求可以指向同一个物理块，只要没人改它。

下面用小 `block_size=4` 便于观察（真实是 256）：
"""),
    code("""
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

Sequence.block_size = 4          # 必须和下面 BlockManager 的 block_size 一致

bm = BlockManager(num_blocks=8, block_size=4)
print("free:", list(bm.free_block_ids))

# 一条 10 token 的请求 -> 需要 ceil(10/4) = 3 块
seq1 = Sequence(list(range(10)), SamplingParams(max_tokens=4))
n_cached = bm.can_allocate(seq1)
print("can_allocate ->", n_cached, "（0 表示没有可复用的前缀）")
bm.allocate(seq1, n_cached)
print("block_table:", seq1.block_table)
print("free:", list(bm.free_block_ids), " used:", sorted(bm.used_block_ids))
print("num_cached_tokens:", seq1.num_cached_tokens)
"""),
    md("""
## 三、前缀缓存：两条请求共享开头

真实流程里，`postprocess` 会调用 `hash_blocks()`，把**已经填满的 block** 记进 `hash_to_block_id`。注意它只 hash 整块——半块的内容以后还会变，hash 了也没用。

下面的代码手工模拟"seq1 的 10 个 token 已经算完"：
"""),
    code("""
# 模拟 seq1 刚 prefill 完：此刻 num_cached=0, num_scheduled=10
seq1.num_scheduled_tokens = 10
bm.hash_blocks(seq1)
seq1.num_cached_tokens = 10

for b in seq1.block_table:
    blk = bm.blocks[b]
    print(f"block {b}: ref={blk.ref_count} hash={blk.hash if blk.hash==-1 else hex(blk.hash)[:12]} tokens={blk.token_ids}")
print("\\nhash_to_block_id 里有", len(bm.hash_to_block_id), "项")
"""),
    md("""
现在来一条**前 8 个 token 完全相同**的请求（10 个 token 里有 2 个整块命中）：
"""),
    code("""
seq2 = Sequence(list(range(8)) + [999, 998], SamplingParams(max_tokens=4))
n_cached = bm.can_allocate(seq2)
print("can_allocate ->", n_cached, "个块可复用")
bm.allocate(seq2, n_cached)
print("seq2.block_table:", seq2.block_table)
print("seq1.block_table:", seq1.block_table, "  <- 前两块是同一个物理块！")
print()
for b in seq1.block_table[:2]:
    print(f"block {b}: ref_count = {bm.blocks[b].ref_count}")
print("\\nfree:", list(bm.free_block_ids), "（seq2 只新申请了 1 块）")
"""),
    md("""
`ref_count` 从 1 变成 2。这就是**显存共享**：两条请求读同一份 KV，谁也不复制。

回收是 `ref_count -= 1`，减到 0 才真正归还：
"""),
    code("""
bm.deallocate(seq1)
print("seq1 释放后，seq2 仍在用的块:", [(b, bm.blocks[b].ref_count) for b in seq2.block_table])
bm.deallocate(seq2)
print("全部释放后 free:", sorted(bm.free_block_ids), " used:", bm.used_block_ids)
"""),
    md("""
## 四、hash 链：为什么 hash 要带上前一块的 hash

看 `compute_hash`：

```python
def compute_hash(cls, token_ids, prefix=-1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**block 的 hash 包含前一块的 hash**。为什么？因为前缀缓存要求"从第 0 个 token 开始完全相同"。如果只 hash 本块内容，那么"第 0-3 个 token 不同、第 4-7 个 token 相同"的两条请求会被误判为可复用——它们的第 2 块内容一样，但第 1 块不一样，KV 完全不同。

hash 链让这种误判不可能发生：第一块不同 → 第二块的 hash 自然不同。
"""),
    code("""
# 前 4 个 token 相同，后 4 个不同
a = Sequence([1, 2, 3, 4, 5, 6, 7, 8], SamplingParams(max_tokens=2))
b = Sequence([1, 2, 3, 4, 9, 9, 9, 9], SamplingParams(max_tokens=2))

bm2 = BlockManager(num_blocks=8, block_size=4)
bm2.allocate(a, bm2.can_allocate(a))
a.num_scheduled_tokens = 8
bm2.hash_blocks(a)
a.num_cached_tokens = 8

print("b 能复用几块:", bm2.can_allocate(b), " <- 只有第 1 块（前 4 个 token）能复用")
"""),
    md("""
## 小结与思考

| 概念 | 一句话 |
|---|---|
| 分页 | 序列不要求连续显存，`block_table` 负责把逻辑位置映射到物理块 |
| `ref_count` | 前缀相同的请求共享物理块，计数归零才回收 |
| hash 链 | hash 里带上前一块的 hash，保证"从头相同"才复用 |
| 只 hash 整块 | 半块内容会变，hash 了会失效 |

**思考题**

1. `can_allocate` 里为什么要额外判断 `self.blocks[block_id].token_ids != token_ids`？hash 相等还不够吗？（提示：hash 碰撞）
2. `deallocate` 为什么用 `reversed(seq.block_table)` 倒序释放？（提示：hash 链的方向）
3. 如果把 `block_size` 从 256 改小到 16，前缀缓存的命中粒度更细了，但会付出什么代价？

下一节 **L04** 进入整个项目的核心：`layers/attention.py`，看 `block_table` 和 `slot_mapping` 是怎么被真正用来读写的。
"""),
]

LESSONS = {
    "L01_环境与冒烟测试": L01,
    "L02_Sequence与调度器": L02,
    "L03_KV_Cache与BlockManager": L03,
}
