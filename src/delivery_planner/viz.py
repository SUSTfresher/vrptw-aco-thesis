"""结果可视化：路径图、收敛曲线、算法对比柱状图、动态重规划曲线。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import Routes


def _setup_cn_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_routes(
    inst: VRPTWInstance,
    routes: Routes,
    out_path: str | Path,
    title: str | None = None,
) -> None:
    _setup_cn_font()
    fig, ax = plt.subplots(figsize=(8, 7))
    n_r = max(len(routes), 1)
    colors = plt.cm.tab10(np.linspace(0, 1, min(n_r, 10), endpoint=False))
    for k, r in enumerate(routes):
        c = colors[k % len(colors)]
        xs = [inst.x[i] for i in r]
        ys = [inst.y[i] for i in r]
        ax.plot(xs, ys, "-o", color=c, linewidth=1.2, markersize=4, label=f"骑手 {k+1}")
    ax.scatter([inst.x[0]], [inst.y[0]], c="red", s=120, zorder=5, marker="s", label="配送站")
    ax.scatter(inst.x[1:], inst.y[1:], c="gray", s=18, alpha=0.6, zorder=4)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title or f"{inst.name} 配送路径")
    ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_convergence(
    series: Dict[str, Sequence[float]],
    out_path: str | Path,
    title: str = "收敛曲线（最优总距离）",
) -> None:
    _setup_cn_font()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, y in series.items():
        yy = np.array(y, dtype=float)
        ax.plot(range(1, len(yy) + 1), yy, label=name, linewidth=1.5)
    ax.set_xlabel("迭代代数")
    ax.set_ylabel("当前最优总距离")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bar_compare(
    names: List[str],
    costs: List[float],
    out_path: str | Path,
    title: str = "算法最优总距离对比",
) -> None:
    _setup_cn_font()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(names))
    ax.bar(x, costs, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("总距离")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_dynamic_compare(
    cold_hist: Sequence[float],
    warm_hist: Sequence[float],
    out_path: str | Path,
    title: str = "动态新订单：冷启动 vs 信息素继承",
) -> None:
    _setup_cn_font()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(cold_hist) + 1), cold_hist, label="冷启动 ACO", linewidth=1.5)
    ax.plot(range(1, len(warm_hist) + 1), warm_hist, label="热启动 ACO", linewidth=1.5)
    ax.set_xlabel("迭代代数")
    ax.set_ylabel("当前最优总距离")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
