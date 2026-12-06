# nano-vllm 源码精读 · Colab T4 版

在 **Google Colab 免费 T4** 上，一节一节地把 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（约 1200 行的极简 vLLM）读透、跑通、改坏再修好。

课程材料全部放在这个私有仓库里，Colab 每次开新会话只要跑一格就能把仓库拉下来，不依赖本地文件。

---

## 先说结论：T4 上有两堵墙

nano-vllm 的基准是在 RTX 4070 上跑的，默认你用 Ampere 及以上的卡。T4 是 Turing（sm75），会直接撞墙：

| 问题                        | 报错                                                            | 本项目怎么解决                                            |
| ------------------------- | ------------------------------------------------------------- | -------------------------------------------------- |
| flash-attn v2 只编译了 sm80+  | `ImportError: ... flash_attn_2_cuda` / 编译几小时后失败               | `t4shim/attention_ref.py` 用纯 PyTorch 实现同名接口，语义完全一致 |
| Qwen3 权重是 bf16，Turing 不支持 | `RuntimeError: Current CUDA Device does not support bfloat16` | 补丁把 dtype 降级成 fp16（只在不支持 bf16 的卡上生效）               |

补丁只改 3 个文件、5 处，全部带 `# [T4-PATCH]` 标记，`python t4shim/patch.py --revert` 可随时还原成上游原样。

代价是注意力慢一个数量级——**但这恰好是学习机会**：flash-attn 里的 tiling / mask / softmax 全是黑盒，而替代实现是摊开的。

---

## 快速开始

### 1. 推到你的私有仓库

```bash
cd nano-vllm-lab
git init && git add -A && git commit -m "init: nano-vllm 学习实验室"
git branch -M main
git remote add origin https://github.com/<你的账号>/nano-vllm-lab.git
git push -u origin main
```

### 2. 在 Colab 里配一个 GitHub Token

私有仓库需要凭证。打开 <https://github.com/settings/tokens> 建一个 **classic token**，勾选 `repo` 权限，然后：

Colab 左侧栏 🔑 图标 → 添加密钥 → 名称 `GH_TOKEN`，值填 token → 打开"笔记本访问权限"。

### 3. 打开第一节

```python
# Colab 新建 notebook，粘这一格
import subprocess
from google.colab import userdata
subprocess.run(["git", "clone",
                f"https://{userdata.get('GH_TOKEN')}@github.com/<你的账号>/nano-vllm-lab.git",
                "/content/nano-vllm-lab"], check=True)
```

然后 `!python /content/nano-vllm-lab/colab_setup.py`，等它跑完（克隆 + 装依赖 + 打补丁 + 下模型，约 5 分钟）。

之后每节课的开头两格会自动处理这些事，直接打开 `lessons/L01_*.ipynb` 跑就行。

> 也可以直接在 Colab 里「文件 → 打开笔记本 → GitHub」选仓库（私有仓库需要授权 Colab 读取），  
> 但那种方式只加载 notebook 本身，仓库文件不在环境里，所以每节课的第一格仍然会 `git clone`。

---

## 自检

跑这一个脚本就知道环境是否可用：

```bash
!python /content/nano-vllm-lab/verify_env.py
```

六项检查：

| # | 检查                              | 失败时怎么办                                   |
| - | ------------------------------- | ---------------------------------------- |
| 1 | GPU / 算力 / bf16 / triton        | 运行时类型改成 T4 GPU                           |
| 2 | nano-vllm 源码与 commit            | 重跑 `colab_setup.py`                      |
| 3 | 三处 T4 补丁                        | `python t4shim/patch.py`                 |
| 4 | **注意力数值对拍**（shim vs torch SDPA） | 补丁或 shim 被改坏了                            |
| 5 | 模型权重完整                          | `colab_setup.py --skip-model` 的反面：不带参数重跑 |
| 6 | 端到端生成                           | 看具体报错                                    |

第 4 项是最关键的一项：它用 `torch.nn.functional.scaled_dot_product_attention` 当第三方参考，  
逐个场景校验分页读写的地址计算和因果掩码平移。**这一项过了，说明替代实现是可信的。**

也可以单独跑：

```bash
!python /content/nano-vllm-lab/t4shim/test_attention_ref.py
```



---

## 学习路线

先跑通再拆解。每节课都是「讲一段 → 跑一段 → 改一段」的节奏。

| 课       | 主题                                                                | 对应源码                                       | 需要 GPU |
| ------- | ----------------------------------------------------------------- | ------------------------------------------ | ------ |
| **L01** | 环境与冒烟测试：T4 的两个坑、项目分层、端到端跑一次                                       | 全局                                         | 是      |
| **L02** | `Sequence` 与 `Scheduler`：四个计数器、prefill 优先、chunked prefill、preempt | `engine/sequence.py` `engine/scheduler.py` | 否      |
| **L03** | KV Cache 与 `BlockManager`：显存账本、分页、`ref_count`、hash 链前缀复用          | `engine/block_manager.py`                  | 否      |
| **L04** | Attention：`slot_mapping` 写入、分页读取、因果掩码平移                           | `layers/attention.py`                      | 是      |
| **L05** | 模型结构与权重加载：`packed_modules_mapping`、和 transformers 对拍 logits       | `models/qwen3.py` `utils/loader.py`        | 是      |
| **L06** | 采样器：Gumbel-max 技巧、temperature 的真实作用                               | `layers/sampler.py`                        | 是      |
| **L07** | 性能剖析：CUDA Graph / 前缀缓存 / torch.compile 在 T4 上各值多少                 | `engine/model_runner.py`                   | 是      |

L02 / L03 是纯 CPU 的，没有 GPU 也能学。

---

## 目录结构

```
nano-vllm-lab/
├── colab_setup.py            一键准备环境（克隆 + 装依赖 + 打补丁 + 下模型）
├── verify_env.py             六项自检
├── labenv.py                 notebook 里的公共工具（boot / show_source / make_llm / reset_dist）
├── t4shim/
│   ├── attention_ref.py      flash-attn 的纯 PyTorch 等价实现（T4 上顶替它）
│   ├── patch.py              给 nano-vllm 打补丁（幂等 / --status / --revert）
│   └── test_attention_ref.py 数值对拍，可单独运行
├── tools/
│   └── bench_quick.py        单次基准测试，L07 用子进程反复调用
├── lessons/
│   └── L01..L07.ipynb        七节课
└── _build/                   notebook 的生成脚本（改完内容跑 python gen.py 重新生成）
```

nano-vllm 上游代码**不在这个仓库里**，而是每次在 Colab 里克隆到 `/content/nano-vllm`，运行时打补丁。这样上游更新了你随时能跟上，也不会把别人的代码混进你的提交历史。

---

## 常用操作

```bash
# 只重打补丁（改完 t4shim 之后）
python t4shim/patch.py

# 看补丁状态
python t4shim/patch.py --status

# 还原成上游原样
python t4shim/patch.py --revert

# 关掉 torch.compile（T4 上编译一次几十秒，调试时很碍事）
export NANOVLLM_NO_COMPILE=1

# 换个工作目录（默认 /content）
export LAB_WORKDIR=/content/drive/MyDrive/nanovllm
```

---

## 常见问题

**`RuntimeError: trying to initialize the default process group twice`**  
同一个 kernel 里建了两次 `LLM`。跑 `labenv.reset_dist()`，或者重启运行时。`verify_env.py` 和 `bench_quick.py` 都用了子进程来规避。

**`torch.OutOfMemoryError`**  
T4 只有 15 GiB。`labenv.make_llm()` 已经把 `max_num_batched_tokens` 从 16384 降到 4096、`gpu_memory_utilization` 降到 0.85。还 OOM 就再往下调，或者减小 `max_num_seqs`。

**第一次跑某个 cell 卡住十几秒**  
`@torch.compile` 在编译 Triton kernel。设 `NANOVLLM_NO_COMPILE=1` 可跳过。

**吞吐只有几十 tok/s，是不是配错了**  
不是。纯 PyTorch 注意力 + T4 算力，本来就比 README 里 4070 的数字低一个数量级。判断环境对不对看 `verify_env.py` 的 PASS，不看吞吐。

**Colab 断线后要重来吗**  
`/content` 会清空，重跑 `colab_setup.py` 即可（模型会重新下载，约 1.5 GB）。想省时间可以把 `LAB_WORKDIR` 指到 Google Drive。

**想用 A100 / L4**  
`colab_setup.py` 里的补丁是条件生效的：算力 ≥ sm80 时会自动走原生 flash-attn 路径（前提是 `pip install flash-attn` 成功），dtype 也不会被降级。什么都不用改。
