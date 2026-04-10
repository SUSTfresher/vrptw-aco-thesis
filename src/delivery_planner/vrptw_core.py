"""
VRPTW 核心：距离矩阵、路径可行性、解评价、排列解码。
行驶时间 = 欧氏距离（与常见 Solomon 启发式实现一致，速度归一化为 1）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from delivery_planner.io_solomon import VRPTWInstance

Routes = List[List[int]]


def euclidean_distance_matrix(inst: VRPTWInstance) -> np.ndarray:
    n = len(inst.x)
    xs = np.array(inst.x, dtype=np.float64)
    ys = np.array(inst.y, dtype=np.float64)
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    return np.sqrt(dx * dx + dy * dy)


@dataclass
class RouteCheck:
    ok: bool
    arrival: List[float]
    reason: str = ""


def check_route(
    inst: VRPTWInstance,
    dist: np.ndarray,
    route: Sequence[int],
    start_time: float = 0.0,
) -> RouteCheck:
    """单条路径：从车场 0 出发并回到 0；容量为路径上客户需求之和 ≤ 车载容量。"""
    if len(route) < 2 or route[0] != 0 or route[-1] != 0:
        return RouteCheck(False, [], "route must start/end at depot")
    internal = [i for i in route[1:-1] if i != 0]
    if sum(inst.demand[i] for i in internal) > inst.vehicle_capacity:
        return RouteCheck(False, [], "capacity")
    t = float(start_time)
    arrival = [t]
    pos = route[0]
    for nxt in route[1:]:
        t += float(dist[pos, nxt])
        if nxt != 0:
            if t < inst.ready[nxt]:
                t = float(inst.ready[nxt])
            if t > inst.due[nxt]:
                return RouteCheck(False, arrival, "time_window")
            t += float(inst.service[nxt])
        if t > inst.due[0] and nxt == 0:
            return RouteCheck(False, arrival, "depot_window")
        arrival.append(t)
        pos = nxt
    return RouteCheck(True, arrival, "")


def evaluate_routes(
    inst: VRPTWInstance,
    dist: np.ndarray,
    routes: Routes,
    vehicle_penalty: float = 0.0,
) -> Tuple[bool, float, int]:
    """
    返回 (可行, 目标值, 使用车辆数)。
    目标 = 总行驶距离 + vehicle_penalty * 车辆数（用于兼顾少车，默认 0）。
    """
    if not routes:
        return False, float("inf"), 0
    total = 0.0
    for r in routes:
        if len(r) < 2:
            return False, float("inf"), 0
        for a, b in zip(r[:-1], r[1:]):
            total += float(dist[a, b])
        ck = check_route(inst, dist, r)
        if not ck.ok:
            return False, float("inf"), len(routes)
    k = len(routes)
    return True, total + vehicle_penalty * k, k


def route_distance(dist: np.ndarray, route: Sequence[int]) -> float:
    return sum(float(dist[a, b]) for a, b in zip(route[:-1], route[1:]))


def decode_permutation(
    inst: VRPTWInstance,
    dist: np.ndarray,
    perm: Sequence[int],
    max_vehicles: Optional[int] = None,
) -> Optional[Routes]:
    """
    按客户顺序贪心拆线：尽量并入当前路径，否则发车新线。
    若超过 max_vehicles 或无法服务则返回 None。
    """
    kmax = max_vehicles if max_vehicles is not None else inst.vehicle_count
    routes: Routes = []
    remaining = list(perm)
    while remaining:
        path = [0]
        load = 0
        while remaining:
            c = remaining[0]
            if load + inst.demand[c] > inst.vehicle_capacity:
                break
            trial = path + [c]
            closed = trial + [0]
            ck = check_route(inst, dist, closed, start_time=0.0)
            if ck.ok:
                path = trial
                load += inst.demand[c]
                remaining.pop(0)
            else:
                break
        if len(path) == 1:
            return None
        path.append(0)
        if not check_route(inst, dist, path).ok:
            return None
        routes.append(path)
        if len(routes) > kmax:
            return None
    return routes


def copy_routes(routes: Routes) -> Routes:
    return [list(r) for r in routes]


def routes_to_customer_order(routes: Routes) -> List[int]:
    out: List[int] = []
    for r in routes:
        for n in r[1:-1]:
            out.append(n)
    return out


def two_opt_route(
    inst: VRPTWInstance,
    dist: np.ndarray,
    route: List[int],
) -> List[int]:
    """对单条路径做时间窗可行的 2-opt 改进（穷举最佳一次改进）。"""
    if len(route) <= 4:
        return route
    inner = route[1:-1]
    m = len(inner)
    best = list(route)
    best_d = route_distance(dist, best)
    improved = True
    while improved:
        improved = False
        inner = best[1:-1]
        m = len(inner)
        for i in range(m):
            for j in range(i + 1, m):
                new_inner = inner[:i] + list(reversed(inner[i : j + 1])) + inner[j + 1 :]
                cand = [0] + new_inner + [0]
                if check_route(inst, dist, cand).ok:
                    dd = route_distance(dist, cand)
                    if dd + 1e-9 < best_d:
                        best = cand
                        best_d = dd
                        improved = True
                        break
            if improved:
                break
    return best


def local_search_routes(
    inst: VRPTWInstance,
    dist: np.ndarray,
    routes: Routes,
) -> Routes:
    return [two_opt_route(inst, dist, list(r)) for r in routes]


def nearest_neighbors_candidates(dist: np.ndarray, k: int) -> np.ndarray:
    """每行排除自身后取 k 个最近邻索引（含车场）。"""
    n = dist.shape[0]
    nn = np.argsort(dist, axis=1)[:, 1 : k + 1]
    return nn


def append_customer(
    inst: VRPTWInstance,
    x: float,
    y: float,
    demand: int,
    ready: float,
    due: float,
    service: float,
    suffix: str = "_dyn",
) -> VRPTWInstance:
    """在原实例末尾新增一名客户（用于动态新订单仿真实验）。"""
    return VRPTWInstance(
        name=inst.name + suffix,
        vehicle_capacity=inst.vehicle_capacity,
        vehicle_count=inst.vehicle_count,
        x=inst.x + [x],
        y=inst.y + [y],
        demand=inst.demand + [demand],
        ready=inst.ready + [ready],
        due=inst.due + [due],
        service=inst.service + [service],
    )


def expand_tau(tau: np.ndarray, new_size: int, tau0: float) -> np.ndarray:
    """信息素矩阵扩容，旧值保留，新弧用 tau0。"""
    old = tau.shape[0]
    out = np.full((new_size, new_size), tau0, dtype=np.float64)
    out[:old, :old] = tau
    return out


def greedy_insert_customer(
    inst: VRPTWInstance,
    dist: np.ndarray,
    routes: Routes,
    new_id: int,
) -> Optional[Routes]:
    """
    将新客户 new_id 插入现有路径中使距离增量最小的可行位置；
    若无可行插入则返回 None。
    """
    best: Optional[Routes] = None
    best_delta = float("inf")
    for ri, r in enumerate(routes):
        for pos in range(1, len(r)):
            cand_r = r[:pos] + [new_id] + r[pos:]
            if not check_route(inst, dist, cand_r).ok:
                continue
            old_d = route_distance(dist, r)
            new_d = route_distance(dist, cand_r)
            delta = new_d - old_d
            if delta < best_delta:
                best_delta = delta
                new_routes = copy_routes(routes)
                new_routes[ri] = cand_r
                ok, _, _ = evaluate_routes(inst, dist, new_routes)
                if ok:
                    best = new_routes
    if best is None:
        trial = [[0, new_id, 0]]
        if check_route(inst, dist, trial[0]).ok and len(routes) < inst.vehicle_count:
            return copy_routes(routes) + trial
    return best
