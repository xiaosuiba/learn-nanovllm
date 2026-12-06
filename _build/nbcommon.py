"""把「课」写成 Python 列表，再序列化成 .ipynb。

手写 ipynb JSON 太痛苦，这里用最小 DSL：
    md("...")     -> markdown 单元
    code("...")   -> 代码单元
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "lessons"

# 每节课开头都要有的引导单元：确保私有仓库已在 /content 下、且工作目录正确
BOOTSTRAP = '''#@title ① 挂载私有仓库（每节课都要先跑这一格）
import os, subprocess, sys

REPO = "YOUR_GH_USER/nano-vllm-lab"   # <- 换成你的私有仓库
DST  = "/content/nano-vllm-lab"

if not os.path.isdir(DST):
    try:
        from google.colab import userdata
        tok = userdata.get("GH_TOKEN")          # Colab 左侧 🔑 里加一个 GH_TOKEN
    except Exception:
        tok = ""
    url = f"https://{tok}@github.com/{REPO}.git" if tok else f"https://github.com/{REPO}.git"
    print(f"$ git clone https://***@github.com/{REPO}.git {DST}")
    subprocess.run(["git", "clone", "--depth", "1", url, DST], check=True)
else:
    print(f"已存在 {DST}")

os.chdir(DST)
if DST not in sys.path:
    sys.path.insert(0, DST)
print("cwd =", os.getcwd())
'''

INIT = '''#@title ② 初始化（每节课都要先跑这一格）
import labenv
labenv.boot()
'''

_n = 0


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    global _n
    _n += 1
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n"),
    }


def build(name: str, cells: list[dict]) -> Path:
    """name 形如 'L01_环境与冒烟测试'。自动在开头插入 bootstrap / init 两格。"""
    global _n
    _n = 0
    head = [
        md(f"# {name}\n\n> nano-vllm 源码精读 · Colab T4 版\n\n"
           f"先跑下面两格把仓库和路径准备好，再往下读。"),
        code(BOOTSTRAP),
        code(INIT),
    ]
    nb = {
        "cells": head + cells,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True, "name": f"{name}.ipynb"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  wrote {path.name}  ({len(nb['cells'])} cells)")
    return path
