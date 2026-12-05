# test_member4.py
"""
Member 4: verification tests and stress benchmarks
"""
import time
import csv
import numpy as np

from planner import planner

# ----------------------------------------------------------------------------
# Reference fixtures (the page-1 / page-2 sample)
# ----------------------------------------------------------------------------
SAMPLE_MAP = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 2, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]

EXPECTED_VALUE_MAP = [
    [1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1, 1],
    [1, 21, 20, 19, 18, 18,  1,  1, 14, 14, 14, 14, 14, 14,  1,  1,  3,  3,  3, 1],
    [1, 21, 20, 19, 18, 17,  1,  1, 14, 13, 13, 13, 13, 13,  1,  1,  3,  2,  3, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 12, 12, 12,  1,  1,  3,  3,  3, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 11, 11,  1,  1,  4,  4,  4, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 10,  1,  1,  5,  5,  5, 1],
    [1, 21, 20, 19,  1,  1,  1,  1,  1, 13, 12, 11, 10,  9,  1,  1,  6,  6,  6, 1],
    [1, 21, 20, 19,  1,  1,  1,  1,  1, 13, 12, 11, 10,  9,  8,  7,  7,  7,  7, 1],
    [1, 21, 20, 19, 18, 17, 17,  1,  1, 13, 12, 11, 10,  9,  8,  8,  8,  8,  8, 1],
    [1, 21, 20, 19, 18, 17, 16,  1,  1, 13, 12, 11, 10,  9,  9,  9,  9,  9,  9, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 10,  1, 10, 10, 10, 10, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 11,  1,  1, 11, 11, 11, 11, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 12,  1,  1,  1, 12, 12, 12, 12, 1],
    [1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1, 1],
]

EXPECTED_TRAJECTORY = [
    [13, 2], [13, 3], [13, 4], [13, 5], [13, 6], [13, 7], [13, 8], [13, 9],
    [13, 10], [13, 11], [12, 12], [11, 13], [10, 14], [9, 15], [8, 16],
    [7, 17], [6, 17], [5, 17], [4, 17], [3, 18],
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _open_grid(rows, cols, walls=None, goal=(None, None)):
    """Build a 1-indexed grid: 1 = wall border, 0 = free. Optional interior walls + goal=2."""
    g = np.ones((rows, cols), dtype=int)
    g[1:-1, 1:-1] = 0
    if walls:
        for r, c in walls:
            g[r, c] = 1
    if goal[0] is not None:
        g[goal] = 2
    return g.tolist()


# ----------------------------------------------------------------------------
# 1. Reference sample
# ----------------------------------------------------------------------------
def test_sample_map():
    value_map, trajectory = planner(SAMPLE_MAP, 13, 2)
    assert np.array_equal(np.asarray(value_map), np.asarray(EXPECTED_VALUE_MAP)), \
        "value_map mismatch on 14x20 sample"
    assert trajectory == EXPECTED_TRAJECTORY, "trajectory mismatch on 14x20 sample"
    print("[PASS] 14x20 sample map")


# ----------------------------------------------------------------------------
# 2. Edge cases
# ----------------------------------------------------------------------------
def test_start_equals_goal():
    """Path is a single cell; distance at goal is 2 (free space is 0, goal is 2)."""
    # 1-indexed: goal at (5, 5) in 0-indexed array is passed as (6, 6)
    grid = _open_grid(10, 10, goal=(5, 5))
    value_map, trajectory = planner(grid, 6, 6)
    value_map = np.asarray(value_map)
    
    assert trajectory == [[6, 6]], f"expected [[6,6]], got {trajectory}"
    # Bug #2 Fix: Goal in value_map retains its '2' marker per PDF
    assert value_map[5, 5] == 2, "goal distance must retain its '2' marker"
    print("[PASS] start == goal")


def test_wall_start_raises_or_returns_empty():
    """Start on a wall is illegal."""
    grid = _open_grid(8, 8, goal=(1, 1))
    grid[3][3] = 1  # 0-indexed wall
    
    try:
        # 1-indexed: (3,3) in 0-indexed is (4,4)
        value_map, trajectory = planner(grid, 4, 4)
    except (ValueError, IndexError, RuntimeError):
        print("[PASS] wall start -> exception (acceptable)")
        return
        
    assert trajectory == [], f"wall start must not produce a path, got {trajectory}"
    print("[PASS] wall start -> empty trajectory")


def test_unreachable_start():
    """Start is free but enclosed by walls."""
    grid = _open_grid(9, 9, goal=(1, 1))
    # Box the start at 0-indexed (7,7) which is 1-indexed (8,8)
    for r, c in [(6, 6), (6, 7), (6, 8), (7, 6), (7, 8), (8, 6), (8, 7), (8, 8)]:
        grid[r][c] = 1
        
    value_map, trajectory = planner(grid, 8, 8)
    value_map = np.asarray(value_map)
    
    assert trajectory == [], f"unreachable start must yield empty path, got {trajectory}"
    assert value_map[7, 7] in (0, -1, 255), \
        f"unreachable cell marker should be 0/-1/255, got {value_map[7, 7]}"
    print("[PASS] unreachable start -> empty trajectory")


def test_uint8_overflow():
    """Tests planner with uint8 array input on a large grid."""
    rows = cols = 300
    goal = (rows - 2, cols - 2)  # 0-indexed (298, 298) -> 1-indexed (299, 299)
    
    grid = _open_grid(rows, cols, goal=goal)
    # Bug #3 Fix: Cast to uint8 so we actually test the intended input type
    grid = np.array(grid, dtype=np.uint8)
    
    value_map, _ = planner(grid, 2, 2)  # 0-indexed (1,1) -> 1-indexed (2,2)
    value_map = np.asarray(value_map)

    # Bug #3 Fix: 8-connected (Chebyshev) distance + 2 for the goal marker
    max_expected = max(goal[0] - 1, goal[1] - 1) + 2
    
    if value_map.dtype == np.uint8 and max_expected > 255:
        assert value_map.max() <= 255, "uint8 cannot exceed 255"
        assert value_map[goal] == 2, "goal must be 2 even under saturation"
        
        r = goal[0]
        chain = value_map[r, 1:goal[1] + 1]
        if np.any(np.diff(chain.astype(int)) > 1):
            raise AssertionError("uint8 wrap-around detected: distances reset — use uint16/int32")
        print("[PASS] uint8 saturates safely (no wrap)")
    else:
        assert value_map[1, 1] == max_expected, \
            f"expected exact distance {max_expected}, got {value_map[1, 1]}"
        print(f"[PASS] uint8 overflow handled with dtype={value_map.dtype}")


# ----------------------------------------------------------------------------
# 3. Stress benchmarks for Member 5's Big-O plot
# ----------------------------------------------------------------------------
def run_stress_benchmarks(sizes=(20, 30, 40, 50, 75, 100, 125, 150, 200, 250, 300),
                          repeats=3, out_csv="stress_benchmark.csv"):
    """Time planner() on square open grids across `sizes`."""
    results = []
    print(f"{'rows':>5} {'cols':>5} {'cells':>8} {'best(s)':>10} {'mean(s)':>10}")
    
    for n in sizes:
        # Bug #4 Fix: pass goal to _open_grid
        goal = (n - 2, n - 2)
        grid = _open_grid(n, n, goal=goal)
        
        # Bug #4 Fix: start at (2,2) 1-indexed because (1,1) is a border wall
        start = (2, 2)
        
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            planner(grid, *start)
            times.append(time.perf_counter() - t0)
            
        best, mean = min(times), sum(times) / len(times)
        row = {"rows": n, "cols": n, "cells": n * n,
               "seconds_best": best, "seconds_mean": mean}
        results.append(row)
        print(f"{n:>5} {n:>5} {n*n:>8} {best:>10.6f} {mean:>10.6f}")

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote {out_csv} ({len(results)} rows) for Member 5's Big-O plot.")
    return results


def fit_big_o(results):
    """Fit seconds_best = a * cells + b"""
    areas = np.array([r["cells"] for r in results], dtype=float)
    times = np.array([r["seconds_best"] for r in results], dtype=float)
    a, b = np.polyfit(areas, times, 1)
    pred = a * areas + b
    ss_res = np.sum((times - pred) ** 2)
    ss_tot = np.sum((times - times.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"\nLinear fit: t ≈ {a:.3e} * cells + {b:.3e}   (R²={r2:.4f})")
    print("Expected: linear in number of cells  →  O(rows × cols).")
    return a, b, r2


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    test_sample_map()
    test_start_equals_goal()
    test_wall_start_raises_or_returns_empty()
    test_unreachable_start()
    test_uint8_overflow()
    print("\n--- Stress benchmarks ---")
    results = run_stress_benchmarks()
    fit_big_o(results)
