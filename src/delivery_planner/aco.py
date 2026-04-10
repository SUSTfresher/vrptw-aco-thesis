"""
蚁群算法（VRPTW）+ 创新点：
- 贪心精英边信息素热启动
- 候选列表加速状态转移
- 对全局最优解做时间窗可行 2-opt 局部搜索
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np

from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import (
    Routes,
    check_route,
    evaluate_routes,
    local_search_routes,
    nearest_neighbors_candidates,
    route_distance,
)

EPS = 1e-12


@dataclass
class ACOResult:
    best_routes: Routes
    best_cost: float
    best_vehicles: int
    history_best: List[float]
    final_tau: Optional[np.ndarray] = None


def _feasible_customers(
    inst: VRPTWInstance,
    dist: np.ndarray,
    path: List[int],
    pos: int,
    load: int,
    unvisited: Set[int],
) -> List[int]:
    feas: List[int] = []
    for j in unvisited:
        if load + inst.demand[j] > inst.vehicle_capacity:
            continue
        trial = path + [j, 0]
        if check_route(inst, dist, trial).ok:
            feas.append(j)
    return feas


def _construct_ant(
    inst: VRPTWInstance,
    dist: np.ndarray,
    tau: np.ndarray,
    eta: np.ndarray,
    rng: np.random.Generator,
    alpha: float,
    beta: float,
    cand: np.ndarray,
    q0: float,
) -> Optional[Routes]:
    n = inst.n_customers
    unvisited: Set[int] = set(range(1, n + 1))
    routes: Routes = []
    while unvisited:
        path = [0]
        pos = 0
        load = 0
        while True:
            feas = _feasible_customers(inst, dist, path, pos, load, unvisited)
            if not feas:
                break
            # 候选列表过滤（车场 0 不参与 cand 行时保留全集）
            narrowed = [j for j in feas if j in set(cand[pos].tolist())] or feas
            probs = []
            for j in narrowed:
                t = max(tau[pos, j], EPS)
                h = max(eta[pos, j], EPS)
                probs.append((t**alpha) * (h**beta))
            s = sum(probs)
            if s <= 0:
                j_pick = int(rng.choice(narrowed))
            else:
                if rng.random() < q0:
                    j_pick = narrowed[int(np.argmax(probs))]
                else:
                    r = rng.random() * s
                    acc = 0.0
                    j_pick = narrowed[-1]
                    for j, p in zip(narrowed, probs):
                        acc += p
                        if acc >= r:
                            j_pick = j
                            break
            path.append(j_pick)
            load += inst.demand[j_pick]
            pos = j_pick
            unvisited.remove(j_pick)
        if len(path) == 1:
            return None
        path.append(0)
        if not check_route(inst, dist, path).ok:
            return None
        routes.append(path)
        if len(routes) > inst.vehicle_count:
            return None
    return routes


def _deposit(routes: Routes, delta: float, tau: np.ndarray) -> None:
    for r in routes:
        for a, b in zip(r[:-1], r[1:]):
            tau[a, b] += delta


def pheromone_warm_start(
    tau: np.ndarray,
    routes: Routes,
    boost: float,
) -> None:
    """在贪心/精英解经过的弧上增加初始信息素（热启动）。"""
    _deposit(routes, boost, tau)


def run_aco(
    inst: VRPTWInstance,
    dist: np.ndarray,
    *,
    n_ants: int = 24,
    n_iter: int = 80,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.15,
    q0: float = 0.85,
    tau0: float = 0.1,
    elite_deposit: float = 10.0,
    local_search_every: int = 5,
    rng: Optional[np.random.Generator] = None,
    warm_routes: Optional[Routes] = None,
    initial_tau: Optional[np.ndarray] = None,
    candidate_k: int = 15,
) -> ACOResult:
    rng = rng or np.random.default_rng()
    n_node = len(inst.x)
    if initial_tau is not None:
        tau = np.array(initial_tau, dtype=np.float64, copy=True)
        if tau.shape != (n_node, n_node):
            raise ValueError("initial_tau 维度与节点数不一致")
    else:
        tau = np.full((n_node, n_node), tau0, dtype=np.float64)
    eta = 1.0 / (dist + EPS)
    np.fill_diagonal(eta, 0.0)
    cand = nearest_neighbors_candidates(dist, min(candidate_k, n_node - 1))

    if warm_routes is not None:
        pheromone_warm_start(tau, warm_routes, boost=elite_deposit * 0.5)

    history: List[float] = []
    best_routes: Optional[Routes] = None
    best_cost = float("inf")
    best_k = 0
    if warm_routes is not None:
        ok_w, cw, kw = evaluate_routes(inst, dist, warm_routes)
        if ok_w:
            best_routes = [list(r) for r in warm_routes]
            best_cost = cw
            best_k = kw

    for it in range(n_iter):
        iter_best: Optional[Routes] = None
        iter_cost = float("inf")
        for _ in range(n_ants):
            sol = _construct_ant(
                inst, dist, tau, eta, rng, alpha, beta, cand, q0
            )
            if sol is None:
                continue
            ok, cost, k = evaluate_routes(inst, dist, sol)
            if ok and cost < iter_cost:
                iter_cost = cost
                iter_best = sol
        if iter_best is None:
            history.append(best_cost if best_cost < float("inf") else 0.0)
            continue

        tau *= 1.0 - rho
        if best_routes is not None:
            _deposit(best_routes, elite_deposit, tau)
        _deposit(iter_best, elite_deposit * 0.5, tau)

        if iter_cost < best_cost:
            best_cost = iter_cost
            best_routes = [list(r) for r in iter_best]
            _, _, best_k = evaluate_routes(inst, dist, best_routes)

        if (
            local_search_every > 0
            and best_routes is not None
            and (it + 1) % local_search_every == 0
        ):
            improved = local_search_routes(inst, dist, best_routes)
            ok, c2, k2 = evaluate_routes(inst, dist, improved)
            if ok and c2 < best_cost:
                best_routes = improved
                best_cost = c2
                best_k = k2

        history.append(best_cost)

    if best_routes is None:
        raise RuntimeError(
            "ACO: 全程无可行蚂蚁解且未提供可行 warm_routes"
        )
    return ACOResult(
        best_routes, best_cost, best_k, history, final_tau=tau.copy()
    )
