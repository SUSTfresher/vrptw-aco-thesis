"""最近邻可行构造（基线解）；失败时对随机排列做贪心解码兜底（R 类算例）。"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from delivery_planner.io_solomon import VRPTWInstance
from delivery_planner.vrptw_core import (
    Routes,
    check_route,
    decode_permutation,
    evaluate_routes,
    route_distance,
)


def nearest_neighbor(inst: VRPTWInstance, dist: np.ndarray) -> Routes:
    n = inst.n_customers
    unvisited = set(range(1, n + 1))
    routes: Routes = []
    while unvisited:
        path = [0]
        pos = 0
        load = 0
        while True:
            best_j: int | None = None
            best_d = float("inf")
            for j in unvisited:
                if load + inst.demand[j] > inst.vehicle_capacity:
                    continue
                trial = path + [j, 0]
                if check_route(inst, dist, trial).ok:
                    d = float(dist[pos, j])
                    if d < best_d:
                        best_d = d
                        best_j = j
            if best_j is None:
                break
            path.append(best_j)
            load += inst.demand[best_j]
            pos = best_j
            unvisited.remove(best_j)
        if len(path) == 1:
            raise RuntimeError("nearest_neighbor: 无法构造可行解")
        path.append(0)
        routes.append(path)
        if len(routes) > inst.vehicle_count:
            raise RuntimeError("nearest_neighbor: 超过车辆上限")
    return routes


def _perm_polar_sweep(inst: VRPTWInstance) -> List[int]:
    """按相对车场的极角排序客户（常用 sweep 构造）。"""
    ox, oy = inst.x[0], inst.y[0]
    order = list(range(1, inst.n_customers + 1))
    order.sort(key=lambda i: math.atan2(inst.y[i] - oy, inst.x[i] - ox))
    return order


def _perm_farthest_first(inst: VRPTWInstance, dist: np.ndarray) -> List[int]:
    """按距车场由远及近排序。"""
    order = list(range(1, inst.n_customers + 1))
    order.sort(key=lambda i: -dist[0, i])
    return order


def insertion_initial(inst: VRPTWInstance, dist: np.ndarray) -> Routes:
    """
    逐条路径：选可行种子后，反复将增量距离最小的客户插入当前路径任意缝隙；
    无法再插入则开新车。适用于 R 类等最近邻易失败算例。
    """
    U = set(range(1, inst.n_customers + 1))
    routes: Routes = []
    while U:
        seed: int | None = None
        for s in sorted(U, key=lambda x: -float(dist[0, x])):
            if check_route(inst, dist, [0, s, 0]).ok:
                seed = s
                break
        if seed is None:
            raise RuntimeError("insertion_initial: 无可用种子客户")
        r = [0, seed, 0]
        U.remove(seed)
        while True:
            best_nr: list[int] | None = None
            best_dlt = float("inf")
            pick_c: int | None = None
            for c in list(U):
                for pos in range(1, len(r)):
                    nr = r[:pos] + [c] + r[pos:]
                    if not check_route(inst, dist, nr).ok:
                        continue
                    dlt = route_distance(dist, nr) - route_distance(dist, r)
                    if dlt < best_dlt:
                        best_dlt = dlt
                        best_nr = nr
                        pick_c = c
            if best_nr is None or pick_c is None:
                break
            r = best_nr
            U.remove(pick_c)
        routes.append(r)
        if len(routes) > inst.vehicle_count:
            raise RuntimeError("insertion_initial: 超过车辆上限")
    return routes


def random_decode_initial(
    inst: VRPTWInstance,
    dist: np.ndarray,
    rng: np.random.Generator,
    max_tries: int = 8000,
) -> Routes:
    """结构化排列 + 随机排列，配合贪心解码，直到得到可行解。"""
    n = inst.n_customers
    base = np.arange(1, n + 1, dtype=int)
    structured = (
        _perm_polar_sweep(inst),
        _perm_farthest_first(inst, dist),
        list(reversed(_perm_polar_sweep(inst))),
    )
    for perm in structured:
        routes = decode_permutation(inst, dist, perm)
        if routes is not None:
            return routes
    for _ in range(max_tries):
        perm = rng.permutation(base)
        routes = decode_permutation(inst, dist, perm)
        if routes is not None:
            return routes
    raise RuntimeError(
        f"random_decode_initial: 结构化+{max_tries} 次随机仍未得到可行初始解"
    )


def solve(
    inst: VRPTWInstance,
    dist: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> tuple[Routes, float, int]:
    rng = rng or np.random.default_rng(0)
    try:
        routes = nearest_neighbor(inst, dist)
    except RuntimeError:
        try:
            routes = insertion_initial(inst, dist)
        except RuntimeError:
            routes = random_decode_initial(inst, dist, rng)
    ok, cost, k = evaluate_routes(inst, dist, routes)
    assert ok
    return routes, cost, k
