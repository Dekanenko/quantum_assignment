"""
Test suite for the island-counting solution.

Covers:
  - All three spec-provided examples.
  - Edge cases: empty grid, all zeros, all ones, single cell,
    single row/column strips, and diagonally adjacent 1s (not connected).
"""

import pytest

from solution import count_islands, parse_input


def grid(text: str) -> list[list[int]]:
    """Build a grid from a multiline string of space-separated 0/1 rows."""
    return [[int(v) for v in line.split()] for line in text.strip().splitlines()]


# ---------------------------------------------------------------------------
# Spec examples
# ---------------------------------------------------------------------------

def test_spec_case_1():
    # Two islands: isolated (0,1) and the pair (2,1)+(2,2).
    g = grid("""
        0 1 0
        0 0 0
        0 1 1
    """)
    assert count_islands(g) == 2


def test_spec_case_2():
    # Three diagonal 1s — diagonal adjacency doesn't count.
    g = grid("""
        0 0 0 1
        0 0 1 0
        0 1 0 0
    """)
    assert count_islands(g) == 3


def test_spec_case_3():
    # Right-side cluster forms two components despite proximity.
    g = grid("""
        0 0 0 1
        0 0 1 1
        0 1 0 1
    """)
    assert count_islands(g) == 2


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_all_zeros():
    assert count_islands(grid("0 0 0\n0 0 0")) == 0


def test_all_ones_is_one_island():
    g = grid("""
        1 1 1
        1 1 1
        1 1 1
    """)
    assert count_islands(g) == 1


def test_single_cell_land():
    assert count_islands([[1]]) == 1


def test_single_cell_water():
    assert count_islands([[0]]) == 0


def test_single_row_alternating():
    assert count_islands([[1, 0, 1, 0, 1]]) == 3


def test_single_column():
    assert count_islands([[1], [0], [1], [1]]) == 2


def test_empty_grid():
    assert count_islands([]) == 0


def test_empty_rows():
    assert count_islands([[], []]) == 0


def test_diagonal_not_connected():
    # Diagonal neighbours are NOT part of the same island.
    assert count_islands(grid("1 0\n0 1")) == 2


def test_large_snake_single_island():
    g = grid("""
        1 1 1 1 1
        0 0 0 0 1
        1 1 1 1 1
        1 0 0 0 0
        1 1 1 1 1
    """)
    assert count_islands(g) == 1


def test_does_not_mutate_caller_grid():
    original = [[1, 0], [0, 1]]
    copy = [row[:] for row in original]
    count_islands(copy)
    assert original == [[1, 0], [0, 1]]


# ---------------------------------------------------------------------------
# parse_input
# ---------------------------------------------------------------------------

def test_parse_spec_case_1():
    assert parse_input("3 3\n0 1 0\n0 0 0\n0 1 1") == [[0, 1, 0], [0, 0, 0], [0, 1, 1]]


def test_parse_wrong_column_count():
    with pytest.raises(ValueError):
        parse_input("2 3\n1 0\n0 1 0")


def test_parse_wrong_row_count():
    with pytest.raises(ValueError):
        parse_input("3 2\n1 0\n0 1")
