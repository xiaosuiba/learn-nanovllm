"""T4 兼容层：让 nano-vllm 在 sm75（T4/P100 之类）上跑起来。

两个模块：
    attention_ref  纯 PyTorch 版 flash-attn 接口（数值正确、速度慢）
    patch          给 nano-vllm 源码打补丁的脚本（幂等、可回滚）
"""
