"""
毕设批量实验：多算例 × 多种子 × 多算法，导出 CSV 明细与汇总（均值/标准差/与参考最优差距）。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _kw_quick() -> Tuple[dict, dict, dict]:
    return (
        dict(n_ants=12, n_iter=35, local_search_every=4),
        dict(pop_size=40, generations=50),
        dict(max_iters=3000),
    )


def _kw_full() -> Tuple[dict, dict, dict]:
    return (
        dict(n_ants=24, n_iter=90, local_search_every=5),
        dict(pop_size=60, generations=120),
        dict(max_iters=8000),
    )


def run_batch(
    instances: List[str],
    n_seeds: int,
    base_seed: int,
    quick: bool,
    out_dir: Path,
) -> None:
    _ensure_src_on_path()

    import numpy as np

    from delivery_planner.aco import run_aco
    from delivery_planner.ga_vrptw import run_ga
    from delivery_planner.greedy import solve as greedy_solve
    from delivery_planner.io_solomon import default_solomon_dir, load_solomon_txt, project_root
    from delivery_planner.sa_vrptw import run_sa
    from delivery_planner.solomon_refs import reference_for
    from delivery_planner.vrptw_core import (
        euclidean_distance_matrix,
        evaluate_routes,
        local_search_routes,
    )

    if quick:
        aco_kw, ga_kw, sa_kw = _kw_quick()
    else:
        aco_kw, ga_kw, sa_kw = _kw_full()

    data_dir = default_solomon_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "batch_details.csv"
    summary_path = out_dir / "batch_summary.csv"
    config_path = out_dir / "batch_config.txt"

    rows: List[Dict[str, Any]] = []

    with open(config_path, "w", encoding="utf-8") as cf:
        cf.write(f"time={datetime.now().isoformat()}\n")
        cf.write(f"instances={instances}\n")
        cf.write(f"n_seeds={n_seeds}\n")
        cf.write(f"base_seed={base_seed}\n")
        cf.write(f"quick={quick}\n")
        cf.write(f"aco_kw={aco_kw}\n")
        cf.write(f"ga_kw={ga_kw}\n")
        cf.write(f"sa_kw={sa_kw}\n")
        cf.write(f"data_dir={data_dir}\n")
        cf.write(
            "note=batch_details/summary 在全部算例尝试结束后写入；"
            "若进程中途崩溃，目录里可能仅有本配置文件。\n"
        )

    run_id = 0
    for idx, name in enumerate(instances):
        name = name.strip()
        if not name:
            continue
        path = data_dir / f"{name}.txt"
        if not path.is_file():
            print(f"[跳过] 未找到算例: {path}")
            continue
        try:
            inst = load_solomon_txt(path)
            dist = euclidean_distance_matrix(inst)
            print(f"=== {inst.name} 客户={inst.n_customers} ===")

            g_rng = np.random.default_rng(base_seed + idx * 10007)
            t0 = time.perf_counter()
            g_routes, g_cost, g_k = greedy_solve(inst, dist, rng=g_rng)
            g_routes = local_search_routes(inst, dist, g_routes)
            ok, g_cost, g_k = evaluate_routes(inst, dist, g_routes)
            t1 = time.perf_counter()
            if not ok:
                print(f"  贪心不可行，跳过该算例")
                continue
            run_id += 1
            rows.append(
                {
                    "run_id": run_id,
                    "instance": inst.name,
                    "algorithm": "Greedy+2opt",
                    "seed": "",
                    "best_distance": round(g_cost, 4),
                    "vehicles": g_k,
                    "time_sec": round(t1 - t0, 4),
                }
            )
            print(f"  Greedy+2opt  distance={g_cost:.2f}  vehicles={g_k}  t={t1-t0:.2f}s")

            for s in range(n_seeds):
                seed = base_seed + s * 17
                t0 = time.perf_counter()
                aco = run_aco(
                    inst,
                    dist,
                    rng=np.random.default_rng(seed),
                    warm_routes=g_routes,
                    **aco_kw,
                )
                t1 = time.perf_counter()
                run_id += 1
                rows.append(
                    {
                        "run_id": run_id,
                        "instance": inst.name,
                        "algorithm": "ACO",
                        "seed": seed,
                        "best_distance": round(aco.best_cost, 4),
                        "vehicles": aco.best_vehicles,
                        "time_sec": round(t1 - t0, 4),
                    }
                )
                print(
                    f"  ACO seed={seed}  distance={aco.best_cost:.2f}  vehicles={aco.best_vehicles}  t={t1-t0:.2f}s"
                )

                t0 = time.perf_counter()
                ga = run_ga(
                    inst, dist, rng=np.random.default_rng(seed + 10000), **ga_kw
                )
                t1 = time.perf_counter()
                run_id += 1
                rows.append(
                    {
                        "run_id": run_id,
                        "instance": inst.name,
                        "algorithm": "GA",
                        "seed": seed,
                        "best_distance": round(ga.best_cost, 4),
                        "vehicles": ga.best_vehicles,
                        "time_sec": round(t1 - t0, 4),
                    }
                )
                print(
                    f"  GA  seed={seed}  distance={ga.best_cost:.2f}  vehicles={ga.best_vehicles}  t={t1-t0:.2f}s"
                )

                t0 = time.perf_counter()
                sa = run_sa(
                    inst, dist, rng=np.random.default_rng(seed + 20000), **sa_kw
                )
                t1 = time.perf_counter()
                run_id += 1
                rows.append(
                    {
                        "run_id": run_id,
                        "instance": inst.name,
                        "algorithm": "SA",
                        "seed": seed,
                        "best_distance": round(sa.best_cost, 4),
                        "vehicles": sa.best_vehicles,
                        "time_sec": round(t1 - t0, 4),
                    }
                )
                print(
                    f"  SA  seed={seed}  distance={sa.best_cost:.2f}  vehicles={sa.best_vehicles}  t={t1-t0:.2f}s"
                )
        except Exception as e:
            print(f"[失败] {name}: {e}")

    if not rows:
        print("无任何成功记录，未写入 CSV。")
        return

    fieldnames = [
        "run_id",
        "instance",
        "algorithm",
        "seed",
        "best_distance",
        "vehicles",
        "time_sec",
    ]
    with open(details_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # 汇总：按 instance + algorithm
    agg: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    agg_v: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    agg_t: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        key = (r["instance"], r["algorithm"])
        agg[key].append(float(r["best_distance"]))
        agg_v[key].append(int(r["vehicles"]))
        agg_t[key].append(float(r["time_sec"]))

    summary_rows: List[Dict[str, Any]] = []
    for (inst_name, algo), dists in sorted(agg.items()):
        ref = reference_for(inst_name)
        mean_d = float(np.mean(dists))
        std_d = float(np.std(dists, ddof=1)) if len(dists) > 1 else 0.0
        mean_v = float(np.mean(agg_v[(inst_name, algo)]))
        mean_t = float(np.mean(agg_t[(inst_name, algo)]))
        gap = ""
        if ref is not None and ref[0] > 0:
            gap = round((mean_d - ref[0]) / ref[0] * 100.0, 2)
        summary_rows.append(
            {
                "instance": inst_name,
                "algorithm": algo,
                "n_runs": len(dists),
                "mean_distance": round(mean_d, 4),
                "std_distance": round(std_d, 4),
                "mean_vehicles": round(mean_v, 3),
                "mean_time_sec": round(mean_t, 4),
                "ref_distance": ref[0] if ref else "",
                "ref_vehicles": ref[1] if ref else "",
                "gap_pct_vs_ref": gap,
            }
        )

    sum_fields = [
        "instance",
        "algorithm",
        "n_runs",
        "mean_distance",
        "std_distance",
        "mean_vehicles",
        "mean_time_sec",
        "ref_distance",
        "ref_vehicles",
        "gap_pct_vs_ref",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n明细: {details_path}")
    print(f"汇总: {summary_path}")
    print(f"配置: {config_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="批量实验并导出 CSV")
    parser.add_argument(
        "--instances",
        type=str,
        default="c101,c201,r101,rc101",
        help="逗号分隔算例名（不含 .txt）",
    )
    parser.add_argument("--seeds", type=int, default=5, help="每种随机算法重复次数（ACO/GA/SA 各跑 seeds 次）")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="缩短迭代（试跑）")
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="输出子目录名（默认 batch_时间戳，位于 results/ 下）",
    )
    args = parser.parse_args()

    _ensure_src_on_path()
    from delivery_planner.io_solomon import project_root

    root = project_root()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sub = args.out.strip() or f"batch_{stamp}"
    out_dir = root / "results" / sub

    inst_list = [x.strip() for x in args.instances.split(",") if x.strip()]
    run_batch(
        instances=inst_list,
        n_seeds=max(1, args.seeds),
        base_seed=args.base_seed,
        quick=args.quick,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
