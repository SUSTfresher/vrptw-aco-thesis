"""遗传算法：排列编码 + 贪心解码（VRPTW）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from delivery_planner.greedy import solve as greedy_solve
from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import (
    Routes,
    decode_permutation,
    evaluate_routes,
    routes_to_customer_order,
)


@dataclass
class GAResult:
    best_routes: Routes
    best_cost: float
    best_vehicles: int
    history_best: List[float]


def _fitness(inst: VRPTWInstance, dist: np.ndarray, perm: np.ndarray) -> Tuple[float, Optional[Routes]]:
    routes = decode_permutation(inst, dist, perm)
    if routes is None:
        return 1e15, None
    ok, cost, _ = evaluate_routes(inst, dist, routes)
    if not ok:
        return 1e15, None
    return cost, routes


def _ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(p1)
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[a : b + 1] = p1[a : b + 1]
    fill = [x for x in p2 if x not in child[a : b + 1]]
    idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = fill[idx]
            idx += 1
    return child


def run_ga(
    inst: VRPTWInstance,
    dist: np.ndarray,
    *,
    pop_size: int = 60,
    generations: int = 120,
    mut_rate: float = 0.15,
    rng: Optional[np.random.Generator] = None,
) -> GAResult:
    rng = rng or np.random.default_rng()
    n = inst.n_customers
    base = np.arange(1, n + 1)
    seed_routes, _, _ = greedy_solve(inst, dist, rng=rng)
    seed_perm = np.array(routes_to_customer_order(seed_routes), dtype=int)
    pop: List[np.ndarray] = [seed_perm.copy()]
    while len(pop) < pop_size:
        p = rng.permutation(base)
        if decode_permutation(inst, dist, p) is None:
            p = seed_perm.copy()
            a, b = rng.integers(0, n, size=2)
            p[a], p[b] = p[b], p[a]
        pop.append(p)
    hist: List[float] = []
    best_cost = float("inf")
    best_routes: Optional[Routes] = None

    def tourney() -> np.ndarray:
        i, j = rng.integers(0, pop_size, size=2)
        fi, ri = _fitness(inst, dist, pop[i])
        fj, rj = _fitness(inst, dist, pop[j])
        return pop[i] if fi <= fj else pop[j]

    for _ in range(generations):
        new_pop: List[np.ndarray] = []
        # 精英保留
        scored = [( _fitness(inst, dist, p)[0], idx) for idx, p in enumerate(pop)]
        scored.sort(key=lambda x: x[0])
        elite_idx = scored[0][1]
        elite = pop[elite_idx].copy()
        new_pop.append(elite)
        _, er = _fitness(inst, dist, elite)
        if er is not None:
            ok, c, _ = evaluate_routes(inst, dist, er)
            if ok and c < best_cost:
                best_cost = c
                best_routes = [list(r) for r in er]

        while len(new_pop) < pop_size:
            p1 = tourney()
            p2 = tourney()
            if rng.random() < 0.9:
                c1 = _ox(p1, p2, rng)
                c2 = _ox(p2, p1, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                if rng.random() < mut_rate:
                    a, b = rng.integers(0, n, size=2)
                    c[a], c[b] = c[b], c[a]
                new_pop.append(c)
                if len(new_pop) >= pop_size:
                    break
        pop = new_pop[:pop_size]
        hist.append(best_cost if best_cost < float("inf") else 1e15)

    assert best_routes is not None
    _, _, kv = evaluate_routes(inst, dist, best_routes)
    return GAResult(best_routes, best_cost, kv, hist)
