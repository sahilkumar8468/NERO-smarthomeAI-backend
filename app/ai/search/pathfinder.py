import heapq
import time
from collections import deque
from typing import Any

GRID_ROWS = 8
GRID_COLS = 12

# Default smart home floorplan obstacles (walls/furniture)
DEFAULT_OBSTACLES = [
    [1, 3], [2, 3], [3, 3],
    [5, 3], [6, 3],
    [1, 7], [2, 7], [4, 7], [5, 7],
    [3, 5], [3, 6],
]

ROOM_WAYPOINTS = {
    "Charging Dock": [0, 0],
    "Living Room": [1, 1],
    "Bedroom": [6, 1],
    "Hallway": [4, 5],
    "Kitchen": [1, 10],
    "Office": [6, 10],
}

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _neighbors(r: int, c: int, obstacle_set: set[tuple[int, int]]) -> list[tuple[int, int, float]]:
    out = []
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and (nr, nc) not in obstacle_set:
            # Slightly higher traversal cost in middle doorway corridor to illustrate UCS/A* cost awareness
            step_cost = 1.5 if (nr == 4 and nc in (3, 7)) else 1.0
            out.append((nr, nc, step_cost))
    return out


def _reconstruct(parent: dict[tuple[int, int], tuple[int, int] | None], goal: tuple[int, int]) -> list[list[int]]:
    path = []
    cur: tuple[int, int] | None = goal
    while cur is not None:
        path.append([cur[0], cur[1]])
        cur = parent.get(cur)
    path.reverse()
    return path


def _run_single(algorithm: str, start: tuple[int, int], goal: tuple[int, int], obstacle_set: set[tuple[int, int]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    explored: list[list[int]] = []
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    found = False
    total_cost = 0.0

    if algorithm == "bfs":
        q = deque([start])
        visited = {start}
        while q:
            cur = q.popleft()
            explored.append([cur[0], cur[1]])
            if cur == goal:
                found = True
                break
            for nr, nc, _ in _neighbors(cur[0], cur[1], obstacle_set):
                nxt = (nr, nc)
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = cur
                    q.append(nxt)

    elif algorithm == "dfs":
        stack = [start]
        visited = {start}
        while stack:
            cur = stack.pop()
            explored.append([cur[0], cur[1]])
            if cur == goal:
                found = True
                break
            for nr, nc, _ in reversed(_neighbors(cur[0], cur[1], obstacle_set)):
                nxt = (nr, nc)
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = cur
                    stack.append(nxt)

    elif algorithm == "ucs":
        pq: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        best_g = {start: 0.0}
        closed = set()
        while pq:
            g, cur = heapq.heappop(pq)
            if cur in closed:
                continue
            closed.add(cur)
            explored.append([cur[0], cur[1]])
            if cur == goal:
                found = True
                total_cost = g
                break
            for nr, nc, step_cost in _neighbors(cur[0], cur[1], obstacle_set):
                nxt = (nr, nc)
                ng = g + step_cost
                if ng < best_g.get(nxt, float("inf")):
                    best_g[nxt] = ng
                    parent[nxt] = cur
                    heapq.heappush(pq, (ng, nxt))

    else:  # astar
        def h(a: tuple[int, int], b: tuple[int, int]) -> float:
            return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

        pq_a: list[tuple[float, float, tuple[int, int]]] = [(h(start, goal), 0.0, start)]
        best_g = {start: 0.0}
        closed = set()
        while pq_a:
            _, g, cur = heapq.heappop(pq_a)
            if cur in closed:
                continue
            closed.add(cur)
            explored.append([cur[0], cur[1]])
            if cur == goal:
                found = True
                total_cost = g
                break
            for nr, nc, step_cost in _neighbors(cur[0], cur[1], obstacle_set):
                nxt = (nr, nc)
                ng = g + step_cost
                if ng < best_g.get(nxt, float("inf")):
                    best_g[nxt] = ng
                    parent[nxt] = cur
                    heapq.heappush(pq_a, (ng + h(nxt, goal), ng, nxt))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    path = _reconstruct(parent, goal) if found else []
    if found and total_cost == 0.0 and len(path) > 1:
        total_cost = float(len(path) - 1)

    return {
        "algorithm": algorithm,
        "found": found,
        "path": path,
        "explored": explored,
        "path_length": max(0, len(path) - 1),
        "path_cost": round(total_cost, 2),
        "nodes_expanded": len(explored),
        "execution_ms": elapsed_ms,
    }


def solve_floorplan_path(
    start: list[int],
    goal: list[int],
    obstacles: list[list[int]] | None = None,
    algorithm: str = "astar",
) -> dict[str, Any]:
    obs = DEFAULT_OBSTACLES if obstacles is None else obstacles
    start_t = (max(0, min(GRID_ROWS - 1, int(start[0]))), max(0, min(GRID_COLS - 1, int(start[1]))))
    goal_t = (max(0, min(GRID_ROWS - 1, int(goal[0]))), max(0, min(GRID_COLS - 1, int(goal[1]))))
    obstacle_set = {(int(r), int(c)) for r, c in obs if (int(r), int(c)) not in (start_t, goal_t)}

    comparison = []
    selected_result = None
    for algo in ("bfs", "dfs", "ucs", "astar"):
        res = _run_single(algo, start_t, goal_t, obstacle_set)
        comparison.append(
            {
                "algorithm": algo.upper(),
                "found": res["found"],
                "path_length": res["path_length"],
                "path_cost": res["path_cost"],
                "nodes_expanded": res["nodes_expanded"],
                "execution_ms": res["execution_ms"],
            }
        )
        if algo == algorithm:
            selected_result = res

    if selected_result is None:
        selected_result = _run_single("astar", start_t, goal_t, obstacle_set)

    return {
        "grid_rows": GRID_ROWS,
        "grid_cols": GRID_COLS,
        "start": list(start_t),
        "goal": list(goal_t),
        "obstacles": [[r, c] for r, c in sorted(obstacle_set)],
        "waypoints": ROOM_WAYPOINTS,
        "selected": selected_result,
        "comparison": comparison,
    }
