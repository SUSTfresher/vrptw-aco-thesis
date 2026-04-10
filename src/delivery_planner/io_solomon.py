"""
读取 Solomon 格式 VRPTW 实例（.txt）。

将解压后的算例放在项目根目录的 data/solomon/ 下。
格式参考 SINTEF Solomon benchmark。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class VRPTWInstance:
    """单车场、多客户 VRPTW 实例。"""

    name: str
    vehicle_capacity: int
    vehicle_count: int
    # 节点 0 为车场；1..n 为客户
    x: List[float]
    y: List[float]
    demand: List[int]
    ready: List[float]
    due: List[float]
    service: List[float]

    @property
    def n_customers(self) -> int:
        return len(self.demand) - 1


def load_solomon_txt(path: str | Path) -> VRPTWInstance:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()

    name = path.stem
    vehicle_count = 25
    vehicle_capacity = 200
    in_customer = False
    rows: List[Tuple[int, float, float, int, float, float, float]] = []

    for line in text:
        s = line.strip()
        if not s:
            continue
        upper = s.upper()
        if upper.startswith("VEHICLE"):
            in_customer = False
            continue
        if upper.startswith("CUSTOMER"):
            in_customer = True
            continue
        if upper.startswith("CUST NO.") or upper.startswith("CUSTNO"):
            continue

        if in_customer:
            parts = s.split()
            if len(parts) < 7:
                continue
            try:
                cid = int(float(parts[0]))
                x = float(parts[1])
                y = float(parts[2])
                dem = int(float(parts[3]))
                ready = float(parts[4])
                due = float(parts[5])
                serv = float(parts[6])
            except ValueError:
                continue
            rows.append((cid, x, y, dem, ready, due, serv))

    if not rows:
        raise ValueError(f"未解析到任何客户行: {path}")

    rows.sort(key=lambda r: r[0])
    x, y, demand, ready, due, service = [], [], [], [], [], []
    for _, xi, yi, d, e, l, sv in rows:
        x.append(xi)
        y.append(yi)
        demand.append(d)
        ready.append(e)
        due.append(l)
        service.append(sv)

    # 从文件头部尝试读取车辆数与容量（若存在）
    for i, line in enumerate(text):
        u = line.strip().upper()
        if u.startswith("VEHICLE"):
            # 下一行可能是 NUMBER CAPACITY
            for j in range(i + 1, min(i + 5, len(text))):
                nums = text[j].split()
                if len(nums) >= 2:
                    try:
                        vehicle_count = int(float(nums[0]))
                        vehicle_capacity = int(float(nums[1]))
                        break
                    except ValueError:
                        continue
            break

    return VRPTWInstance(
        name=name,
        vehicle_capacity=vehicle_capacity,
        vehicle_count=vehicle_count,
        x=x,
        y=y,
        demand=demand,
        ready=ready,
        due=due,
        service=service,
    )


def project_root() -> Path:
    """代码包在 src/delivery_planner 下时，项目根为向上两级。"""
    return Path(__file__).resolve().parents[2]


def default_solomon_dir() -> Path:
    return project_root() / "data" / "solomon"
