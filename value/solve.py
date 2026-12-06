"""The battery's best plan for each day with that day's prices known (battery.py, costs.py), spread over the cores."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from battery import battery_schedule  # noqa: E402
from costs import cost_of, costs  # noqa: E402

C = costs()


def one(day):
    x = battery_schedule(day, costs=C)
    return float(day @ x) - cost_of(x, C), float(day @ x), float((day - day.mean()) @ x), float(x.sum())


def block(b):
    return [one(d) for d in b]


def solve(p):
    """p: (..., 24) prices. Per day: profit after fee and wear, price times sale, and (price minus the day's mean)
    times sale, and the net sale. They give delta and vega: what the profit gains if prices, or their swings, grow."""
    flat = p.reshape(-1, 24)
    chunks = np.array_split(flat, max(1, len(flat) // 1000))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        out = np.array([r for part in ex.map(block, chunks) for r in part])
    return [out[:, k].reshape(p.shape[:-1]) for k in range(4)]
