"""Railway from population alone: stretched peak skeleton + population spurs.

Core: greedy t-spanner over the peaks (no bridges between parts holding peaks, stretch ~t).
Coverage: spurs through dense cells, attached to the nearest point of the network
(a spur holding no peak is a bridge but strands no peak -> cut_off untouched).
"""
import json, sys, math
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import shortest_path

SEED = 1
T_STRETCH = 1.45
COVER_TARGET = 0.76
MAX_LINKS = 60000


def spanner(P, t=T_STRETCH):
    n = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    pairs = sorted(((D[i, j], i, j) for i in range(n) for j in range(i + 1, n)))
    E = []
    W = np.full((n, n), np.inf); np.fill_diagonal(W, 0.0)
    dist = np.full((n, n), np.inf); np.fill_diagonal(dist, 0.0)
    for d, i, j in pairs:
        if dist[i, j] <= t * d + 1e-9:
            continue
        E.append((i, j))
        W[i, j] = W[j, i] = d
        dist = shortest_path(W, directed=False)
        if np.isfinite(dist).all() and (dist <= t * D + 1e-9).all():
            # remaining pairs still need checking only if closer; keep going anyway (cheap)
            pass
    return E


def apsp(n, E, P):
    W = np.full((n, n), np.inf); np.fill_diagonal(W, 0.0)
    for a, b in E:
        d = float(np.hypot(*(P[a] - P[b])))
        W[a, b] = W[b, a] = min(W[a, b], d)
    return shortest_path(W, directed=False)


def core(P, t_det=1.35, cut_budget=0.015):
    """MST over peaks, then cheapest chords until mean detour <= t_det and cut_off <= cut_budget."""
    n = len(P)
    iu = np.triu_indices(n, 1)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    from scipy.sparse.csgraph import minimum_spanning_tree
    M = minimum_spanning_tree(D).tocoo()
    E = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    have = set((min(a, b), max(a, b)) for a, b in E)
    # candidate chords: Delaunay edges
    from scipy.spatial import Delaunay
    cand = set()
    for s in Delaunay(P).simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            cand.add((int(min(a, b)), int(max(a, b))))
    cand = sorted((k for k in cand if k not in have), key=lambda k: D[k])
    def mean_det(E):
        d = apsp(n, E, P)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = d / D
        return float(np.nanmean(r[iu]))

    cur = mean_det(E)
    while cur > t_det and cand:
        best = None
        base = apsp(n, E, P)
        for (a, b) in cand[:60]:
            w = D[a, b]
            nd = np.minimum(base, np.minimum(base[:, [a]] + w + base[[b], :], base[:, [b]] + w + base[[a], :]))
            r = nd / D
            m = float(np.nanmean(r[iu]))
            val = (cur - m) / w
            if best is None or val > best[0]:
                best = (val, a, b, m)
        if best is None or best[3] >= cur - 1e-6:
            break
        _, a, b, m = best
        E.append((a, b)); have.add((min(a, b), max(a, b)))
        cand.remove((min(a, b), max(a, b)))
        cur = m
    # cut-off: repair bridges while their km share exceeds budget
    for _ in range(150):
        L = sum(D[x, y] for x, y in E)
        bs = bridges(n, E, list(range(n)))
        if not bs:
            break
        adj = None
        worst = None
        for k in bs:
            a, b = E[k]
            adj2 = [[] for _ in range(n)]
            for j, (x, y) in enumerate(E):
                if j != k:
                    adj2[x].append(y); adj2[y].append(x)
            seen = {a}; st = [a]
            while st:
                u = st.pop()
                for v in adj2[u]:
                    if v not in seen:
                        seen.add(v); st.append(v)
            if 0 < len(seen) < n:
                if worst is None or D[a, b] > worst[1]:
                    worst = (k, D[a, b], seen)
        bkm = sum(D[E[k][0], E[k][1]] for k in bs)
        if bkm <= cut_budget * L or worst is None:
            break
        k, bl, seen = worst
        a, b = E[k]
        bestc = None
        for i in seen:
            for j in range(n):
                if j in seen or (min(i, j), max(i, j)) in have:
                    continue
                if bestc is None or D[i, j] < bestc[0]:
                    bestc = (D[i, j], i, j)
        if bestc is None:
            break
        E.append((bestc[1], bestc[2])); have.add((min(bestc[1], bestc[2]), max(bestc[1], bestc[2])))
    return E


def bridges(n, E, peaks):
    """Return edges whose removal splits the peak set. Simple: Tarjan-free, n small."""
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(E):
        adj[a].append((b, k)); adj[b].append((a, k))
    disc = [-1] * n; low = [0] * n; timer = [0]; out = []
    is_peak = [False] * n
    for p in peaks:
        is_peak[p] = True

    def dfs(u, pe):
        disc[u] = low[u] = timer[0]; timer[0] += 1
        for v, k in adj[u]:
            if k == pe:
                continue
            if disc[v] == -1:
                dfs(v, k); low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    out.append(k)
            else:
                low[u] = min(low[u], disc[v])

    for s in range(n):
        if disc[s] == -1:
            dfs(s, -1)
    return out


def repair_bridges(P, E, peaks):
    """Add the cheapest chord that kills each bridge separating peaks."""
    E = list(E); n = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    pset = set(peaks)
    for _ in range(200):
        bs = bridges(n, E, peaks)
        if not bs:
            break
        nv = np.ones(n, bool)
        # components without each bridge, check peak split
        need = []
        for k in bs:
            a, b = E[k]
            adj = [[] for _ in range(n)]
            for j, (x, y) in enumerate(E):
                if j == k:
                    continue
                adj[x].append(y); adj[y].append(x)
            seen = {a}; st = [a]
            while st:
                u = st.pop()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); st.append(v)
            cnt = len(seen & pset)
            if 0 < cnt < len(pset):
                need.append((k, seen))
        if not need:
            break
        # one chord per bridge: cheapest pair across the cut
        added = 0
        for k, seen in need:
            best = None
            for i in seen:
                for j in range(n):
                    if j in seen:
                        continue
                    if (i, j) in E or (j, i) in E:
                        continue
                    if best is None or D[i, j] < best[0]:
                        best = (D[i, j], i, j)
            if best:
                E.append((best[1], best[2])); added += 1
        if not added:
            break
    return E


def coverage(P, X, E, target=COVER_TARGET):
    """Greedy spurs to dense cells until target share of people is within 1 km of track."""
    tot = X[:, 2].sum()
    xy = X[:, :2]; pop = X[:, 2]
    nodes = [tuple(p) for p in P]
    links = [tuple(e) for e in E]
    seg_pts = [np.array(p, float) for p in P]
    dnet = np.full(len(X), 1e9)

    def add_geom(u, v, skip=()):
        p, q = seg_pts[u], seg_pts[v]
        L = np.hypot(*(q - p))
        m = max(2, int(L / 0.05) + 1)
        pts = p + (q - p) * np.linspace(0, 1, m)[:, None]
        lo = np.minimum(p, q) - 1.2; hi = np.maximum(p, q) + 1.2
        sel = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
        if sel.any():
            d = cKDTree(pts).query(xy[sel])[0]
            dnet[sel] = np.minimum(dnet[sel], d)

    pts_all = np.vstack([np.array([np.array(nodes[u]), np.array(nodes[v])]) for u, v in links]) if links else np.zeros((0, 2, 2))
    # initial distance to track
    for u, v in links:
        add_geom(u, v)
    dnet[dnet > 1e9] = 1e9
    covered = dnet <= 1.0
    if covered.any():
        pass
    guard = 0
    while pop[covered].sum() < target * tot and guard < 400:
        guard += 1
        unc = ~covered
        if not unc.any():
            break
        cand = np.where(unc & (dnet > 0.9))[0]
        if len(cand) == 0:
            break
        # candidate dense cells, spaced 1.0 km
        order = cand[np.argsort(-pop[cand])]
        chosen = []
        for c in order[:400]:
            if chosen and cKDTree(np.array([xy[j] for j in chosen])).query(xy[c])[0] < 1.0:
                continue
            chosen.append(c)
            if len(chosen) >= 40:
                break
        # network point tree
        track_pts = []
        for u, v in links:
            p, q = seg_pts[u], seg_pts[v]
            L = np.hypot(*(q - p)); m = max(2, int(L / 0.25) + 1)
            track_pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
        track_pts = np.vstack(track_pts) if track_pts else np.array(nodes)
        tt = cKDTree(track_pts)
        best = None
        for c in chosen:
            d, _ = tt.query(xy[c])
            if d < 0.15:
                d = 0.15
            # gain: uncovered population within 1 km of the spur (approximate by cells within 1 km of c)
            g = pop[(np.hypot(xy[:, 0] - xy[c, 0], xy[:, 1] - xy[c, 1]) <= 1.2) & unc].sum()
            val = g / (d + 0.5)
            if best is None or val > best[0]:
                best = (val, c, d)
        if best is None or best[0] <= 0:
            break
        _, c, _ = best
        # attach point: nearest point ON a link (split) or nearest node
        cxy = xy[c]
        bestpt = None
        for k, (u, v) in enumerate(links):
            p, q = seg_pts[u], seg_pts[v]
            vq = q - p; L2 = vq @ vq
            if L2 < 1e-12:
                continue
            t = max(0.0, min(1.0, ((cxy - p) @ vq) / L2))
            foot = p + t * vq
            d = float(np.hypot(*(cxy - foot)))
            if bestpt is None or d < bestpt[0]:
                bestpt = (d, foot, u, v, t)
        if bestpt is None:
            break
        d, foot, u, v, t = bestpt
        if d > 6.0:
            break
        if d <= 0.05:
            # just cover by splitting the link at the nearest point? no new track; mark covered near foot
            covered |= (np.hypot(xy[:, 0] - foot[0], xy[:, 1] - foot[1]) <= 1.0)
            continue
        # split link if foot interior, else attach to endpoint
        if 0.02 < t < 0.98:
            # replace link (u,v) with (u,new),(new,v), then add spur new->c
            idx = len(nodes); nodes.append((float(foot[0]), float(foot[1]))); seg_pts.append(foot.copy())
            links.remove((u, v)); links.append((u, idx)); links.append((idx, v))
            add_geom(u, idx); add_geom(idx, v)
            base = idx
        else:
            base = u if t <= 0.02 else v
        ni = len(nodes); nodes.append((float(cxy[0]), float(cxy[1]))); seg_pts.append(cxy.astype(float).copy())
        links.append((base, ni))
        add_geom(base, ni)
        covered = dnet <= 1.0
        if len(links) >= MAX_LINKS - 10:
            break
    return nodes, links, float(pop[covered].sum() / tot)


def main():
    city = json.load(open(sys.argv[1]))
    P = np.array(city["peaks"], float)
    X = np.array(city["people"], float)
    np.random.seed(SEED)
    E = core(P)
    nodes, links, cov = coverage(P, X, E)
    out = {"nodes": [[float(x), float(y)] for x, y in nodes],
           "links": [[int(a), int(b)] for a, b in links],
           "peaks": list(range(len(P)))}
    json.dump(out, open(sys.argv[2], "w"))
    print(f"peaks={len(P)} nodes={len(nodes)} links={len(links)} coverage={cov:.3f}")


if __name__ == "__main__":
    main()
