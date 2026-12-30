"""Small static A* navigation grid for the scripted baseline policies.

Learned policies never import or call this module.  Only fixed obstacles are
represented; movable props are handled reactively by the controllers.
"""
from __future__ import annotations

import heapq
import math
from functools import lru_cache

from . import spec as S

CELL = 0.30
N = int(round(2 * S.HALF / CELL))  # 30 x 30
OFF = -S.HALF
CLEAR = S.AGENT_RADIUS + 0.02


def _cell_free(gx: int, gy: int) -> bool:
    if gx < 0 or gy < 0 or gx >= N or gy >= N:
        return False
    x = OFF + (gx + 0.5) * CELL
    y = OFF + (gy + 0.5) * CELL
    if x < -S.HALF + CLEAR or x > S.HALF - CLEAR or y < -S.HALF + CLEAR or y > S.HALF - CLEAR:
        return False
    for name, cx, cy, sx, sy, _h, _los in S.FIXED_OBSTACLES:
        if name == "loft":
            if (S.LOFT_XMIN - CLEAR < x < S.LOFT_XMAX + CLEAR
                    and S.LOFT_YMIN - CLEAR < y < S.LOFT_YMAX + CLEAR):
                return False
        else:
            if abs(x - cx) < sx / 2 + CLEAR and abs(y - cy) < sy / 2 + CLEAR:
                return False
    return True


_FREE = [[_cell_free(gx, gy) for gy in range(N)] for gx in range(N)]
_FREE_LIST = [(gx, gy) for gx in range(N) for gy in range(N) if _FREE[gx][gy]]


def _snap(x: float, y: float) -> tuple[int, int]:
    gx = int((x - OFF) / CELL)
    gy = int((y - OFF) / CELL)
    gx = max(0, min(N - 1, gx))
    gy = max(0, min(N - 1, gy))
    if _FREE[gx][gy]:
        return gx, gy
    best, best_d = (gx, gy), 1e18
    for fx, fy in _FREE_LIST:
        d = (fx - gx) ** 2 + (fy - gy) ** 2
        if d < best_d:
            best, best_d = (fx, fy), d
    return best


def _centre(c: tuple[int, int]) -> tuple[float, float]:
    return OFF + (c[0] + 0.5) * CELL, OFF + (c[1] + 0.5) * CELL


@lru_cache(maxsize=16384)
def _astar(start: tuple[int, int], goal: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    if start == goal:
        return (start,)
    open_heap = [(0.0, start)]
    gscore = {start: 0.0}
    came: dict[tuple[int, int], tuple[int, int]] = {}
    while open_heap:
        _f, cur = heapq.heappop(open_heap)
        if cur == goal:
            break
        cx, cy = cur
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < N and 0 <= ny < N) or not _FREE[nx][ny]:
                continue
            if dx and dy:
                if not (_FREE[cx + dx][cy] and _FREE[cx][cy + dy]):
                    continue
            step = 1.41421356 if (dx and dy) else 1.0
            ng = gscore[cur] + step
            nxt = (nx, ny)
            if ng < gscore.get(nxt, 1e18):
                gscore[nxt] = ng
                came[nxt] = cur
                h = math.hypot(goal[0] - nx, goal[1] - ny)
                heapq.heappush(open_heap, (ng + h, nxt))
    if goal not in came and goal != start:
        return ()
    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])
    path.reverse()
    return tuple(path)


def next_waypoint(x: float, y: float, tx: float, ty: float) -> tuple[float, float]:
    """Return the next waypoint toward (tx, ty) on the static navigation grid."""
    if math.hypot(tx - x, ty - y) <= 0.9:
        return tx, ty
    sc, gc = _snap(x, y), _snap(tx, ty)
    path = _astar(sc, gc)
    if not path:
        return tx, ty
    # Pick the first path cell that is at least 0.55 m away from the agent.
    chosen = None
    for c in path[1:]:
        px, py = _centre(c)
        if math.hypot(px - x, py - y) >= 0.55:
            chosen = (px, py)
            break
    if chosen is None:
        # Go to the exact target if it is in the goal cell.
        chosen = (tx, ty)
    return chosen
