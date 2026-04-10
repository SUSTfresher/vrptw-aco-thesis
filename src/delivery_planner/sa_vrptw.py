"""模拟退火：排列邻域（随机交换）+ 贪心解码。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from delivery_planner.greedy import solve as greedy_solve
from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import Routes, decode_permutation, evaluate_routes, routes_to_customer_order


@dataclass
class SAResult:
    best_routes: Routes
    best_cost: float
    best_vehicles: int
    history_best: List[float]


def run_sa(
    inst: VRPTWInstance,
    dist: np.ndarray,
    *,
    max_iters: int = 8000,
    t0: float = 200.0,
    t_end: float = 1e-3,
    rng: Optional[np.random.Generator] = None,
) -> SAResult:
    rng = rng or np.random.default_rng()
    n = inst.n_customers
    perm = np.arange(1, n + 1)
    rng.shuffle(perm)
    routes = decode_permutation(inst, dist, perm)
    if routes is None:
        routes, _, _ = greedy_solve(inst, dist, rng=rng)
    perm = np.array(routes_to_customer_order(routes), dtype=int)
    ok, cur_cost, _ = evaluate_routes(inst, dist, routes)
    assert ok
    best_routes = [list(r) for r in routes]
    best_cost = cur_cost
    hist: List[float] = []

    alpha = (t_end / t0) ** (1.0 / max(max_iters - 1, 1))
    T = t0
    for _ in range(max_iters):
        a, b = rng.integers(0, n, size=2)
        new_perm = perm.copy()
        new_perm[a], new_perm[b] = new_perm[b], new_perm[a]
        nr = decode_permutation(inst, dist, new_perm)
        if nr is None:
            hist.append(best_cost)
            T *= alpha
            continue
        ok, new_cost, _ = evaluate_routes(inst, dist, nr)
        if not ok:
            hist.append(best_cost)
            T *= alpha
            continue
        delta = new_cost - cur_cost
        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-9)):
            perm = new_perm
            cur_cost = new_cost
            if new_cost < best_cost:
                best_cost = new_cost
                best_routes = [list(r) for r in nr]
        hist.append(best_cost)
        T *= alpha

    _, _, kv = evaluate_routes(inst, dist, best_routes)
    return SAResult(best_routes, best_cost, kv, hist)
