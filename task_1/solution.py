"""
Counting Islands
----------------
Given an M×N binary grid where 1 = land and 0 = water, return the number of
distinct islands. Two cells belong to the same island when they are connected
horizontally or vertically (4-connectivity).

Algorithm: BFS with in-place flood-fill
  - Scan every cell once. On finding a 1, increment the counter and BFS-flood
    the entire connected component, marking visited cells as 0.
  - Time:  O(M × N)  — each cell is enqueued at most once.
  - Space: O(min(M, N)) — maximum BFS queue size for a dense grid.

CLI usage:
    echo "3 3
    0 1 0
    0 0 0
    0 1 1" | python solution.py
"""

from __future__ import annotations

import sys
from collections import deque


def count_islands(grid: list[list[int]]) -> int:
    """Return the number of islands in *grid*.

    The grid is mutated in place to avoid allocating a separate visited array.
    Pass a copy if the caller needs the original preserved.
    """
    if not grid or not grid[0]:
        return 0

    rows, cols = len(grid), len(grid[0])
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1:
                islands += 1
                _bfs(grid, r, c, rows, cols)

    return islands


def _bfs(grid: list[list[int]], start_r: int, start_c: int, rows: int, cols: int) -> None:
    """Flood-fill the connected component of (start_r, start_c) with 0s."""
    queue: deque[tuple[int, int]] = deque([(start_r, start_c)])
    grid[start_r][start_c] = 0

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[nr][nc] = 0
                queue.append((nr, nc))


def parse_input(text: str) -> list[list[int]]:
    """Parse the problem's stdin format into a 2-D integer list.

    Expected format:
        M N
        row_0_col_0 row_0_col_1 ...
        ...
    """
    lines = text.strip().splitlines()
    m, n = map(int, lines[0].split())
    grid = []
    for line in lines[1 : m + 1]:
        row = list(map(int, line.split()))
        if len(row) != n:
            raise ValueError(f"Expected {n} columns, got {len(row)}: '{line}'")
        grid.append(row)
    if len(grid) != m:
        raise ValueError(f"Expected {m} rows, got {len(grid)}")
    return grid


def main() -> None:
    raw = sys.stdin.read()
    grid = parse_input(raw)
    # count_islands mutates, so pass a deep copy to keep parse result intact
    result = count_islands([row[:] for row in grid])
    print(result)


if __name__ == "__main__":
    main()
