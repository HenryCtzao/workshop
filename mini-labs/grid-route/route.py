"""Compare grid search effort on paired snapshots. Python 3.10+."""
from collections import deque
from heapq import heappop, heappush
from random import Random
from statistics import median


def neighbors(point, walls, size):
    x, y = point
    for a, b in ((x+1, y), (x, y+1), (x-1, y), (x, y-1)):
        if 0 <= a < size and 0 <= b < size and (a, b) not in walls:
            yield a, b


def plan(start, goal, walls, size, astar=True):
    for x, y in (start, goal):
        if not (0 <= x < size and 0 <= y < size) or (x, y) in walls:
            return [], 0

    def h(p):
        return abs(p[0]-goal[0])+abs(p[1]-goal[1]) if astar else 0

    frontier = [(h(start), 0, start)]
    cost, parent = {start: 0}, {start: None}
    popped = 0
    while frontier:
        _, negative_g, p = heappop(frontier)
        if -negative_g != cost[p]:
            continue
        popped += 1
        if p == goal:
            path = []
            while p is not None:
                path.append(p)
                p = parent[p]
            return path[::-1], popped
        for v in neighbors(p, walls, size):
            g = cost[p]+1
            if g < cost.get(v, float('inf')):
                parent[v], cost[v] = p, g
                heappush(frontier, (g+h(v), -g, v))
    return [], popped


def bfs(start, goal, walls, size):
    if any(x < 0 or x >= size or y < 0 or y >= size or (x,y) in walls
           for x,y in (start,goal)):
        return -1
    queue, visited = deque([(start, 0)]), {start}
    while queue:
        u, d = queue.popleft()
        if u == goal:
            return d
        for v in neighbors(u, walls, size):
            if v not in visited:
                visited.add(v)
                queue.append((v, d+1))
    return -1


def check(start, goal, walls, size):
    expected = bfs(start, goal, walls, size)
    counts = []
    for astar in (False, True):
        path, n = plan(start, goal, walls, size, astar)
        assert len(path)-1 == expected
        if path:
            assert path[0] == start and path[-1] == goal
            assert all(v in neighbors(u, walls, size) for u, v in zip(path, path[1:]))
        counts.append(n)
    return path, counts


def benchmark():
    assert plan((0, 0), (0, 0), set(), 1)[0] == [(0, 0)]
    assert not plan((0, 0), (1, 1), {(1, 1)}, 2)[0]
    assert not check((0, 0), (1, 1), {(0, 1), (1, 0)}, 2)[0]
    rng = Random(2026)
    size = 32
    start, goal = (0, 0), (31, 31)
    counts, reroutes, blocked = [], [], 0
    for _ in range(100):
        walls = {(x, y) for x in range(size) for y in range(size)
                 if rng.random() < .23} - {start, goal}
        path, costs = check(start, goal, walls, size)
        if not path:
            blocked += 1
            continue
        counts.append(costs)
        # After reaching the quarter-way point, the next cell becomes occupied.
        pos = len(path)//4
        reroute, efforts = check(path[pos], goal, walls | {path[pos+1]}, size)
        if reroute:
            reroutes.append(efforts)
    print('Unreachable at start:', blocked)
    for label, values in [('reachable', counts), ('detour found', reroutes)]:
        print(label, len(values), 'median valid pops (Dijkstra, A*)',
              [median(series) for series in zip(*values)])


if __name__ == '__main__':
    benchmark()

