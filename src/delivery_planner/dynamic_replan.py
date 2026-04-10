"""
动态场景：新订单到达后的重规划。
创新点：信息素矩阵扩容继承（旧弧按比例保留）+ 贪心插入热启动路径。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from delivery_planner.aco import ACOResult, run_aco
from delivery_planner.greedy import solve as greedy_solve
from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import (
    Routes,
    append_customer,
    copy_routes,
    euclidean_distance_matrix,
    expand_tau,
    greedy_insert_customer,
)


@dataclass
class DynamicCompare:
    cold: ACOResult
    warm: ACOResult
    new_customer_id: int


def _random_new_order(
    inst: VRPTWInstance, rng: np.random.Generator
) -> Tuple[float, float, int, float, float, float]:
    """在场景范围内生成一单新订单（坐标、需求、时间窗）。"""
    x = float(rng.uniform(0, 100))
    y = float(rng.uniform(0, 100))
    demand = int(rng.integers(5, 31))
    width = float(rng.integers(120, 400))
    ready = float(rng.integers(0, 800))
    due = min(ready + width, float(inst.due[0]) - 50)
    service = float(rng.choice([60, 90, 120]))
    return x, y, demand, ready, due, service


def compare_cold_vs_warm(
    inst: VRPTWInstance,
    dist: np.ndarray,
    base_routes: Routes,
    tau_matrix: np.ndarray,
    *,
    rng_seed: int = 42,
    n_ants: int = 16,
    n_iter: int = 40,
    scale_old_tau: float = 0.85,
    tau0: float = 0.1,
) -> DynamicCompare:
    """
    追加一名客户后对比：
    - 冷启动：全新信息素矩阵
    - 热启动：扩容继承信息素 + 贪心插入得到的 warm_routes
    两次 ACO 使用相同随机种子，仅初值不同，便于公平对比收敛曲线。
    """
    rng = np.random.default_rng(rng_seed)
    x, y, dem, e, l, sv = _random_new_order(inst, rng)
    inst2 = append_customer(inst, x, y, dem, e, l, sv, suffix="+1")
    dist2 = euclidean_distance_matrix(inst2)
    new_id = len(inst2.x) - 1

    warm0 = greedy_insert_customer(inst2, dist2, copy_routes(base_routes), new_id)
    if warm0 is None:
        warm0, _, _ = greedy_solve(inst2, dist2, rng=np.random.default_rng(rng_seed))

    initial_warm = expand_tau(tau_matrix * scale_old_tau, len(inst2.x), tau0)

    cold = run_aco(
        inst2,
        dist2,
        n_ants=n_ants,
        n_iter=n_iter,
        rng=np.random.default_rng(rng_seed),
        warm_routes=None,
        initial_tau=None,
        tau0=tau0,
    )
    warm = run_aco(
        inst2,
        dist2,
        n_ants=n_ants,
        n_iter=n_iter,
        rng=np.random.default_rng(rng_seed),
        warm_routes=warm0,
        initial_tau=initial_warm,
        tau0=tau0,
    )
    return DynamicCompare(cold=cold, warm=warm, new_customer_id=new_id)
