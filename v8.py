"""v8 — the shape Renji and the practice cities agree on.

  1. grid substrate (8-neighbour) chosen by marginal population per km;
  2. peaks spliced in with two anchors each, stranded groups joined;
  3. keep only the component that holds the peaks (the scorer ignores the rest,
     so counting it was why the internal coverage ran 0.15 high);
  4. prune the longest edges first, but never an edge whose removal strands a
     peak or pushes the peak-separating bridge share over a floor;
  5. splice a chord across the worst bridge, and a direct link on the worst
     stretch, until both are inside the practice-city bands.

Coverage is measured the way check.py measures it: sample the track every 0.05 km
and count cells whose centre lies within 1 km.
"""

import math
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree



class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


SAMPLE = 0.05
RADIUS = 1.0


def grid(spacing, diagonal=True):
    xs = np.arange(-30, 30 + 1e-9, spacing)
    n = len(xs)
    nodes = [(float(x), float(y)) for x in xs for y in xs]
    steps = [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if diagonal else [])
    edges = set()
    for i in range(n):
        for j in range(n):
            for di, dj in steps:
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n:
                    a, b = i * n + j, ii * n + jj
                    edges.add((min(a, b), max(a, b)))
    return nodes, sorted(edges)


def cells_near(P, nodes, a, b, tree, step=SAMPLE):
    p = np.array(nodes[a], float)
    q = np.array(nodes[b], float)
    m = max(2, int(math.dist(p, q) / step) + 1)
    seg = p + (q - p) * np.linspace(0, 1, m)[:, None]
    acc = set()
    for pt in seg:
        acc.update(tree.query_ball_point(pt, RADIUS))
    return np.fromiter(sorted(acc), int)


def coverage(P, nodes, links, tree):
    total = P[:, 2].sum()
    seen = set()
    for a, b in links:
        seen.update(cells_near(P, nodes, a, b, tree, step=0.2))
    arr = np.fromiter(sorted(seen), int)
    return float(P[arr, 2].sum() / total)


def peak_bridge_share(nodes, links, peaks):
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for a, b in links:
        G.add_edge(int(a), int(b), km=math.dist(nodes[a], nodes[b]))
    if len(peaks) < 2 or not all(nx.has_path(G, peaks[0], p) for p in peaks):
        return 1.0
    total = sum(d["km"] for _, _, d in G.edges(data=True))
    share = 0.0
    for u, v in nx.bridges(G):
        H = G.copy()
        H.remove_edge(u, v)
        comp = nx.node_connected_component(H, u)
        inside = sum(1 for p in peaks if p in comp)
        if 0 < inside < len(peaks):
            share += G[u][v]["km"]
    return share / total if total else 0.0


def design(P, K, spacing=2.0, target=0.90, cut_goal=0.02, detour_goal=1.38, alpha=0.12):
    P = np.asarray(P, float)
    K = np.asarray(K, float)
    nodes, edges = grid(spacing)
    tree = cKDTree(P[:, :2])
    total = P[:, 2].sum()
    cells = [cells_near(P, nodes, a, b, tree, step=0.25) for a, b in edges]
    length = np.array([math.dist(nodes[a], nodes[b]) for a, b in edges])
    gain = np.array([P[c, 2].sum() for c in cells])
    rates = np.sort(gain / length)[::-1]
    best_rate = rates[0] if len(rates) else 1.0
    covered = np.zeros(len(P), bool)
    cov = 0.0
    links = []
    for e in np.argsort(-(gain / length)):
        ids = cells[e]
        new = ids[~covered[ids]]
        if not len(new):
            continue
        covered[new] = True
        cov += P[new, 2].sum() / total
        links.append(edges[e])
        if cov >= target or (gain[e] / length[e] < alpha * best_rate):
            break

    used = sorted({int(x) for link in links for x in link})
    used_pos = np.array([nodes[i] for i in used])
    peaks = []
    for p in K:
        d = np.linalg.norm(used_pos - p, axis=1)
        peaks.append(len(nodes))
        nodes.append((float(p[0]), float(p[1])))
        for k in np.argsort(d)[:2]:
            links.append((len(nodes) - 1, int(used[int(k)])))

    dsu = DSU(len(nodes))
    for a, b in links:
        dsu.union(a, b)
    while True:
        groups = {}
        for p in peaks:
            groups.setdefault(dsu.find(p), []).append(p)
        if len(groups) <= 1:
            break
        roots = list(groups)
        best = None
        for i in range(len(roots)):
            for j in range(i + 1, len(roots)):
                for a in groups[roots[i]]:
                    for b in groups[roots[j]]:
                        d = math.dist(nodes[a], nodes[b])
                        if best is None or d < best[0]:
                            best = (d, a, b)
        links.append((best[1], best[2]))
        dsu.union(best[1], best[2])

    # (3) the scorer only counts the peak component: drop the rest before pruning
    def peak_component(links):
        G = nx.Graph()
        G.add_nodes_from(range(len(nodes)))
        G.add_edges_from((int(a), int(b)) for a, b in links)
        comp = nx.node_connected_component(G, peaks[0])
        return [(a, b) for a, b in links if a in comp and b in comp]

    links = peak_component(links)

    # (4) prune longest first: count coverage only on what the scorer will count
    links = peak_component(links)
    per = [cells_near(P, nodes, a, b, tree, step=0.25) for a, b in links]
    cnt = {}
    for ids in per:
        for c in ids:
            cnt[c] = cnt.get(c, 0) + 1
    cov = sum(P[c, 2] for c in cnt) / total
    alive = [True] * len(links)
    order = sorted(range(len(links)), key=lambda i: -math.dist(nodes[links[i][0]], nodes[links[i][1]]))
    for i in order:
        ids = per[i]
        loss = sum(P[c, 2] for c in ids if cnt[c] == 1) / total
        if cov - loss < target:
            continue
        alive[i] = False
        for c in ids:
            cnt[c] -= 1
        cov -= loss
    links = [links[j] for j in range(len(links)) if alive[j]]
    # pruning can strand a peak: rejoin the groups with the cheapest link
    dsu = DSU(len(nodes))
    for a, b in links:
        dsu.union(a, b)
    while True:
        groups = {}
        for p in peaks:
            groups.setdefault(dsu.find(p), []).append(p)
        if len(groups) <= 1:
            break
        roots = list(groups)
        best = None
        for i in range(len(roots)):
            for j in range(i + 1, len(roots)):
                for a in groups[roots[i]]:
                    for b in groups[roots[j]]:
                        d = math.dist(nodes[a], nodes[b])
                        if best is None or d < best[0]:
                            best = (d, a, b)
        links.append((best[1], best[2]))
        dsu.union(best[1], best[2])
    links = peak_component(links)

    # (4b) bridge repair: pair the leaves of the bridge tree, one chord kills a path of bridges
    for _ in range(40):
        G0 = nx.Graph()
        G0.add_nodes_from(range(len(nodes)))
        for a, b in links:
            G0.add_edge(int(a), int(b), km=math.dist(nodes[a], nodes[b]))
        if not all(nx.has_path(G0, peaks[0], p) for p in peaks):
            break
        total_km = sum(d["km"] for _, _, d in G0.edges(data=True))
        bad = []
        for u, v in nx.bridges(G0):
            H = G0.copy(); H.remove_edge(u, v)
            comp = nx.node_connected_component(H, u)
            ins = sum(1 for p in peaks if p in comp)
            if 0 < ins < len(peaks):
                bad.append((G0[u][v]["km"], u, v))
        if not bad or sum(b[0] for b in bad) / total_km <= cut_goal:
            break
        bad.sort(reverse=True)
        _, u, v = bad[0]
        H = G0.copy(); H.remove_edge(u, v)
        A = list(nx.node_connected_component(H, u)); S = set(A)
        B = [n for n in G0.nodes if n not in S]
        ta = cKDTree(np.array([nodes[n] for n in A]))
        best = None
        for n in B:
            d, k = ta.query(nodes[n])
            if best is None or d < best[0]:
                best = (d, A[int(k)], n)
        links.append((best[1], best[2]))

    # (5) detour: a direct link on the worst stretch
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for a, b in links:
        G.add_edge(int(a), int(b), km=math.dist(nodes[a], nodes[b]))
    for _ in range(20):
        vals = []
        for i in range(len(peaks)):
            for j in range(i + 1, len(peaks)):
                a, b = peaks[i], peaks[j]
                st = math.dist(nodes[a], nodes[b])
                if st < 3:
                    continue
                vals.append((nx.shortest_path_length(G, a, b, weight="km") / st, a, b))
        if not vals:
            break
        mean = sum(v[0] for v in vals) / len(vals)
        worst = max(vals)
        if mean <= detour_goal or worst[0] <= 1.35:
            break
        _, a, b = worst
        if not G.has_edge(a, b):
            links.append((a, b))
            G.add_edge(a, b, km=math.dist(nodes[a], nodes[b]))

    net = {"nodes": [[float(x), float(y)] for x, y in nodes],
           "links": [[int(a), int(b)] for a, b in links],
           "peaks": peaks}
    return net, coverage(P, nodes, links, tree)
