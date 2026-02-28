# Task 1 — Counting Islands

Given an M×N binary grid (1 = land, 0 = water), count the number of distinct islands. Two cells belong to the same island if they are connected horizontally or vertically (4-connectivity).

## Algorithm

BFS flood-fill: scan every cell; when a `1` is found, increment the counter and BFS-mark the entire connected component as `0`. No extra visited array needed.

- **Time:** O(M × N)
- **Space:** O(min(M, N)) — bounded by BFS queue depth

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ required. No third-party runtime dependencies — `requirements.txt` only adds pytest for the test suite.

## Usage

Input format: first line is `M N`, followed by M rows of N space-separated values (0 or 1).

```bash
echo "3 3
0 1 0
0 0 0
0 1 1" | python solution.py
# 2
```

Or from a file:

```bash
python solution.py < input.txt
```

## Tests

```bash
pytest tests.py -v
```
