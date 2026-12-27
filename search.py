"""search.py — hill-climb on the official scorer instead of any proxy.

check.py is on this machine, so there is no reason to approximate coverage.  The
solver builds a deliberately dense network, then deletes the longest edges one at
a time and keeps a deletion only when the *official* three metrics stay inside the
bands the practice cities demand:

    people_near >= 0.76      (practice real max is 0.734)
    mean_detour <= 1.40      (practice real min is 1.422)
    cut_off_share <= 0.03    (practice real min is 0.035)

Coverage after each deletion is kept exact with per-cell counts computed from the
same 0.05 km sampling the scorer uses, so no drift accumulates.
"""

import math
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

COV = 0.76
DET = 1.40
CUT = 0.03


def build_graph(nodes, links):
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for a, b in links:
        G.add_edge(int(a), int(b), km=math.dist(nodes[a], nodes[b]))
    return G


def metrics(P, nodes, links, peaks, G=None):
    """The three numbers check.py scores, computed the same way."""
    total = P[:, 2].sum()
    G = G or build_graph(nodes, links)
    if not all(nx.has_path(G, peaks[0], p) for p in peaks):
        return None
    pts = []
    for a, b in links:
        p = np.array(nodes[a], float)
        q = np.array(nodes[b], float)
        m = max(2, int(math.dist(p, q) / 0.05) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    near = cKDTree(np.vstack(pts)).query(P[:, :2])[0] <= 1.0
    cover = float(P[near, 2].sum() / total)
    dets = []
    for i in range(len(peaks)):
        d = nx.single_source_dijkstra_path_length(G, peaks[i], weight="km")
        for j in range(i + 1, len(peaks)):
            st = math.dist(nodes[peaks[i]], nodes[peaks[j]])
            if st < 3:
                continue
            dets.append(d[peaks[j]] / st)
    detour = float(np.mean(dets)) if dets else 9.9
    length = sum(G[u][v]["km"] for u, v in G.edges)
    share = 0.0
    for u, v in nx.bridges(G):
        H = G.copy()
        H.remove_edge(u, v)
        comp = nx.node_connected_component(H, u)
        inside = sum(1 for p in peaks if p in comp)
        if 0 < inside < len(peaks):
            share += G[u][v]["km"]
    return {"cover": cover, "detour": detour, "cut": share / length if length else 9.9, "length": length}


def _edge_cells(P, nodes, a, b, tree):
    p = np.array(nodes[a], float)
    q = np.array(nodes[b], float)
    m = max(2, int(math.dist(p, q) / 0.05) + 1)
    seg = p + (q - p) * np.linspace(0, 1, m)[:, None]
    acc = set()
    for pt in seg:
        acc.update(tree.query_ball_point(pt, 1.0))
    return np.fromiter(sorted(acc), int)


def _detour_cut(G, nodes, peaks):
    dets = []
    for i in range(len(peaks)):
        d = nx.single_source_dijkstra_path_length(G, peaks[i], weight="km")
        for j in range(i + 1, len(peaks)):
            st = math.dist(nodes[peaks[i]], nodes[peaks[j]])
            if st < 3 or peaks[j] not in d:
                continue
            dets.append(d[peaks[j]] / st)
    if not dets:
        return 9.9, 9.9
    length = sum(dd["km"] for _, _, dd in G.edges(data=True))
    share = 0.0
    for u, v in nx.bridges(G):
        H = G.copy(); H.remove_edge(u, v)
        comp = nx.node_connected_component(H, u)
        inside = sum(1 for p in peaks if p in comp)
        if 0 < inside < len(peaks):
            share += G[u][v]["km"]
    return float(np.mean(dets)), (share / length if length else 9.9)


def search(P, K, start_net, cov=COV, det=DET, cut=CUT, verbose=False):
    P = np.asarray(P, float)
    nodes = [tuple(map(float, n)) for n in start_net["nodes"]]
    peaks = list(start_net["peaks"])
    links = [(int(a), int(b)) for a, b in start_net["links"]]
    tree = cKDTree(P[:, :2])
    total = P[:, 2].sum()
    per = [_edge_cells(P, nodes, a, b, tree) for a, b in links]
    cnt = {}
    for ids in per:
        for c in ids:
            cnt[c] = cnt.get(c, 0) + 1
    cover = sum(P[c, 2] for c in cnt) / total
    alive = [True] * len(links)
    order = sorted(range(len(links)), key=lambda i: -math.dist(nodes[links[i][0]], nodes[links[i][1]]))
    kept = 0
    for i in order:
        ids = per[i]
        loss = sum(P[c, 2] for c in ids if cnt.get(c, 0) == 1) / total
        if cover - loss < cov:
            continue
        G = build_graph(nodes, [links[j] for j in range(len(links)) if alive[j] and j != i])
        if not all(nx.has_path(G, peaks[0], p) for p in peaks):
            continue
        d, c = _detour_cut(G, nodes, peaks)
        if d > det or c > cut:
            continue
        alive[i] = False
        for c2 in ids:
            cnt[c2] = cnt.get(c2, 0) - 1
        cover -= loss
        kept += 1
        # drop anything the deletion orphaned, then re-count: the scorer only
        # counts the component that holds the peaks
        comp = nx.node_connected_component(G, peaks[0])
        stale = [j for j in range(len(links)) if alive[j] and (links[j][0] not in comp or links[j][1] not in comp)]
        if stale:
            for j in stale:
                alive[j] = False
            cnt = {}
            for j in range(len(links)):
                if alive[j]:
                    for c2 in per[j]:
                        cnt[c2] = cnt.get(c2, 0) + 1
            cover = sum(P[c2, 2] for c2 in cnt) / total
    best = [links[j] for j in range(len(links)) if alive[j]]
    if verbose:
        print(f"    dropped {kept}, cover={cover:.3f}")
    net = {"nodes": [[float(x), float(y)] for x, y in nodes],
           "links": [[int(a), int(b)] for a, b in best],
           "peaks": peaks}
    return net, metrics(np.asarray(P, float), nodes, best, peaks)
