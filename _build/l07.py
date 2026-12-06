"""L07 课程内容。"""

from nbcommon import md, code

L07 = [
    md("""
## 本节目标

把前面六节的知识拼起来，做一次**受控对照实验**：

1. 量化 prefill / decode 两个阶段的吞吐差距
2. 逐个打开 CUDA Graph、前缀缓存、torch.compile，看它们在 T4 上到底值多少
3. 解释为什么你的数字和 README 里的 1434 tok/s 差了一个数量级

> 每次实验都跑在**独立子进程**里。原因：`ModelRunner.__init__` 会 `init_process_group`，
> 同进程建第二个 LLM 必崩；而 `NANOVLLM_NO_COMPILE` 是 import 时读的，也只能换进程。
"""),
    md("""
## 一、为什么两个阶段差 20 倍

| | prefill | decode |
|---|---|---|
| 一步算多少 | 整段 prompt（几百~几千 token） | 每条请求 1 token |
| 矩阵形状 | 大 M × 大 K × 大 N | **M = batch_size**（很小） |
| 瓶颈 | 算力（FLOPS） | **显存带宽** |
| GPU 利用率 | 高 | 极低（大部分 SM 在等数据） |

decode 的本质是：为了生成 1 个 token，要把**整个 KV Cache 从显存读一遍**。0.6B 模型、4K 上下文、8 条请求，一次 decode 要读约 `8 × 4096 × 28 × 2 × 8 × 128 × 2B ≈ 940 MB`。T4 的显存带宽是 320 GB/s，理论上限 340 tok/s——这还是理想情况。

所以 decode 优化的核心永远是两件事：**增大 batch**（摊薄读取成本）、**减少读取量**（更小的 KV、更少的层）。
"""),
    code("""
import subprocess, sys, json

def run(**kw):
    cmd = [sys.executable, "tools/bench_quick.py"]
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    hits = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if not hits:
        print(p.stdout[-1500:]); print(p.stderr[-1500:])
        raise RuntimeError("bench 失败，看上面的输出")
    return json.loads(hits[0][len("RESULT "):])

def show(r):
    print(f"  prefill {r['prefill_tok_s']:>8.1f} tok/s   "
          f"decode {r['decode_tok_s']:>7.1f} tok/s   "
          f"总耗时 {r['total_time_s']:>6.2f}s   "
          f"峰值显存 {r['peak_gib']:.2f} GiB   KV blocks {r['kv_blocks']}")
"""),
    md("""
## 二、基线：eager + 无编译

这是最"素"的配置，也是理解一切的起点。8 条请求、每条 512 token 输入、生成 64 token。
"""),
    code("""
base = run(mode="eager", compile=0, prefix=0, num_seqs=8, in_len=512, out_len=64)
print("基线 (eager, no compile):")
show(base)
"""),
    md("""
## 三、CUDA Graph

decode 每步要启动几百个 CUDA kernel（28 层 × 十几个算子）。每次 kernel 启动有 5~10 微秒的 CPU 开销，加起来比 GPU 实际计算还长——GPU 在"等指令"。

CUDA Graph 把整张计算图**录制成一次提交**，之后每步只发一条指令。nano-vllm 的做法（`model_runner.capture_cudagraph`）：

```python
for bs in [1, 2, 4, 8, 16, 32, ..., 512]:     # 预录每个 batch size
    with torch.cuda.graph(graph, pool):
        outputs[:bs] = model(input_ids[:bs], positions[:bs])
```

运行时按实际 batch 找最近的 `graph_bs` 重放。代价是显存（每个 size 一份图）和启动时间（录制要跑一遍）。

**注意**：图里的输入是**固定地址**的 buffer，所以 `run_model` 里要手动把 `input_ids` / `slot_mapping` 拷进 `graph_vars`。
"""),
    code("""
cg = run(mode="cudagraph", compile=0, prefix=0, num_seqs=8, in_len=512, out_len=64)
print("CUDA Graph:")
show(cg)
print(f"\\ndecode 提升 {cg['decode_tok_s'] / base['decode_tok_s']:.2f}x")
"""),
    md("""
## 四、前缀缓存

8 条请求共享前 512 个 token（超过一个 block=256，所以能命中 2 个块）。`bench_quick.py` 会先空跑一遍把缓存焐热，再测。

理论上 512 token 的前缀全部命中 → prefill 只需算后面的部分，如果 8 条请求的 prompt 只有前缀相同，那么每条请求实际只算 `in_len - 512` 个 token。
"""),
    code("""
pf = run(mode="eager", compile=0, prefix=1, num_seqs=8, in_len=512, out_len=64)
print("前缀缓存 (8 条共享 512 token 前缀):")
show(pf)
print(f"\\nprefill 提升 {pf['prefill_tok_s'] / base['prefill_tok_s']:.2f}x")
"""),
    md("""
## 五、torch.compile

`RMSNorm`、`SiluAndMul`、`RotaryEmbedding`、`Sampler` 上都挂了 `@torch.compile`。它会把相邻的小算子融合成一个大 kernel，减少 kernel 启动次数和显存往返。

**但要注意**：shape 每变一次就要重新编译。decode 阶段 batch size 在 1~8 之间跳，很容易触发重编译，反而更慢。这也是 `NANOVLLM_NO_COMPILE` 存在的原因。
"""),
    code("""
tc = run(mode="eager", compile=1, prefix=0, num_seqs=8, in_len=512, out_len=64)
print("torch.compile:")
show(tc)
print(f"\\ndecode 变化 {tc['decode_tok_s'] / base['decode_tok_s']:.2f}x  "
      f"prefill 变化 {tc['prefill_tok_s'] / base['prefill_tok_s']:.2f}x")
"""),
    md("""
## 六、汇总

把四个结果摆在一起看：
"""),
    code("""
rows = [
    ("基线 eager",        base),
    ("+ CUDA Graph",      cg),
    ("+ 前缀缓存",         pf),
    ("+ torch.compile",   tc),
]
print(f"{'配置':<18} {'prefill tok/s':>14} {'decode tok/s':>13} {'vs 基线':>9}")
print("-" * 58)
for name, r in rows:
    print(f"{name:<18} {r['prefill_tok_s']:>14.1f} {r['decode_tok_s']:>13.1f} "
          f"{r['decode_tok_s'] / base['decode_tok_s']:>8.2f}x")
"""),
    md("""
## 七、为什么和 README 差一个数量级

README 里 RTX 4070 跑出 **1434 tok/s**，你这里可能只有 50~150。三个原因叠加：

| 原因 | 影响倍数 |
|---|---|
| 注意力走**纯 PyTorch**（没有 flash-attn） | 3~10× |
| T4 算力只有 4070 的 1/5（65 vs 20 TFLOPS fp16），带宽 1/1.5（320 vs 504 GB/s） | 3~5× |
| 基准规模不同（README 是 256 条请求打满 batch） | 2~4× |

**这不是你的环境配错了。** 想验证补丁是否正常工作，看的是 `verify_env.py` 里那几项 PASS，而不是吞吐数字。

如果想在 T4 上看到接近真实水平的数字，唯一的办法是让注意力走真正的 kernel。可行的替代：
- `xformers` 的 `memory_efficient_attention`（支持 sm75，有预编译 wheel）
- Triton 写的 paged attention（vLLM 有 `triton_attn` backend，可以抄）

这两条都是很好的下一步练手项目。
"""),
    md("""
## 八、读完了，接下来读什么

你现在应该能完整讲出这条链路：

```
tokenizer.encode
  → Sequence（L02：四个计数器）
  → Scheduler.schedule（L02：prefill 优先 / chunked / preempt）
  → BlockManager.allocate（L03：分页 + hash 链 + ref_count）
  → ModelRunner.prepare_prefill（L04：cu_seqlens + slot_mapping）
  → Qwen3ForCausalLM（L05：模块树 + packed 权重）
  → Attention（L04：写缓存 + 分页读 + 因果掩码平移）
  → Sampler（L06：Gumbel-max + temperature）
  → postprocess 记账
```

**推荐的下一步**

1. **补上 TP**：借两张卡（或两台 Colab）把 `tensor_parallel_size=2` 跑通，看 `write_shm` / `read_shm` 那段共享内存通信
2. **换掉注意力**：用 xformers 或手写 Triton kernel 替换 `t4shim`，量一下能快多少
3. **加采样参数**：实现 top-k / top-p / repetition penalty，注意别破坏 `torch.compile`
4. **读 vLLM 源码**：nano-vllm 是 vLLM 的极简投影，你已经有的这些概念在 vLLM 里一一对应（`Scheduler` / `BlockSpaceManager` / `AttentionBackend`）

**最后一个思考题**：如果把 `kvcache_block_size` 从 256 改成 16，前缀缓存的命中粒度变细了、显存浪费变少了，但会付出什么代价？（提示：回到 L04，看 flash-attn 对 page size 的要求）
"""),
]

LESSONS = {"L07_性能剖析与优化项": L07}
