"""
一键实验：贪心 + ACO（含 2-opt、热启动、候选列表）+ GA + SA；
生成路径图、收敛曲线、对比柱状图、动态重规划曲线。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def main() -> None:
    _ensure_src_on_path()

    from delivery_planner.aco import run_aco
    from delivery_planner.dynamic_replan import compare_cold_vs_warm
    from delivery_planner.ga_vrptw import run_ga
    from delivery_planner.greedy import solve as greedy_solve
    from delivery_planner.io_solomon import default_solomon_dir, load_solomon_txt, project_root
    from delivery_planner.sa_vrptw import run_sa
    from delivery_planner.vrptw_core import euclidean_distance_matrix, local_search_routes, evaluate_routes
    from delivery_planner.viz import (
        plot_bar_compare,
        plot_convergence,
        plot_dynamic_compare,
        plot_routes,
    )

    parser = argparse.ArgumentParser(description="VRPTW 外卖路径规划实验")
    parser.add_argument("--instance", type=str, default="c101", help="算例名（不含 .txt）")
    parser.add_argument("--quick", action="store_true", help="缩短迭代，便于试跑")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = project_root()
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)

    data_path = default_solomon_dir() / f"{args.instance}.txt"
    if not data_path.is_file():
        print(f"未找到算例: {data_path}")
        return

    import numpy as np

    inst = load_solomon_txt(data_path)
    dist = euclidean_distance_matrix(inst)
    rng = np.random.default_rng(args.seed)

    print(f"算例 {inst.name}: 客户 {inst.n_customers}, 容量 {inst.vehicle_capacity}, 车辆上限 {inst.vehicle_count}")

    # --- 贪心基线 + 2-opt ---
    g_routes, g_cost, g_k = greedy_solve(inst, dist)
    g_routes = local_search_routes(inst, dist, g_routes)
    ok, g_cost, g_k = evaluate_routes(inst, dist, g_routes)
    print(f"贪心(+2opt): 距离={g_cost:.2f}, 车辆={g_k}")

    if args.quick:
        aco_kw = dict(n_ants=12, n_iter=35, local_search_every=4)
        ga_kw = dict(pop_size=40, generations=50)
        sa_kw = dict(max_iters=3000)
        dyn_kw = dict(n_ants=10, n_iter=22)
    else:
        aco_kw = dict(n_ants=24, n_iter=90, local_search_every=5)
        ga_kw = dict(pop_size=60, generations=120)
        sa_kw = dict(max_iters=8000)
        dyn_kw = dict(n_ants=16, n_iter=40)

    aco = run_aco(
        inst,
        dist,
        rng=rng,
        warm_routes=g_routes,
        **aco_kw,
    )
    print(f"ACO: 距离={aco.best_cost:.2f}, 车辆={aco.best_vehicles}")

    ga = run_ga(inst, dist, rng=np.random.default_rng(args.seed + 1), **ga_kw)
    print(f"GA:  距离={ga.best_cost:.2f}, 车辆={ga.best_vehicles}")

    sa = run_sa(inst, dist, rng=np.random.default_rng(args.seed + 2), **sa_kw)
    print(f"SA:  距离={sa.best_cost:.2f}, 车辆={sa.best_vehicles}")

    plot_routes(
        inst,
        aco.best_routes,
        results / f"{inst.name}_routes_aco.png",
        title=f"{inst.name} 蚁群最优路径（创新：热启动+候选列表+2-opt）",
    )
    plot_routes(
        inst,
        g_routes,
        results / f"{inst.name}_routes_greedy.png",
        title=f"{inst.name} 贪心基线路径",
    )

    L = min(len(aco.history_best), len(ga.history_best), len(sa.history_best))
    plot_convergence(
        {
            "ACO": aco.history_best[:L],
            "GA": ga.history_best[:L],
            "SA": sa.history_best[:L],
        },
        results / f"{inst.name}_convergence.png",
    )

    names = ["贪心+2opt", "ACO", "GA", "SA"]
    costs = [g_cost, aco.best_cost, ga.best_cost, sa.best_cost]
    plot_bar_compare(names, costs, results / f"{inst.name}_compare_bar.png")

    if aco.final_tau is not None:
        dyn = compare_cold_vs_warm(
            inst,
            dist,
            aco.best_routes,
            aco.final_tau,
            rng_seed=args.seed + 99,
            **dyn_kw,
        )
        plot_dynamic_compare(
            dyn.cold.history_best,
            dyn.warm.history_best,
            results / f"{inst.name}_dynamic_cold_warm.png",
        )
        print(
            f"动态(新订单 id={dyn.new_customer_id}): "
            f"冷启动末距={dyn.cold.best_cost:.2f}, 热启动末距={dyn.warm.best_cost:.2f}"
        )

    print(f"图表已保存到: {results}")


if __name__ == "__main__":
    main()
