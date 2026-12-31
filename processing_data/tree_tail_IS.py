"""Importance sampling of the tail f(1) of the infinite c-regular tree (Eq. ftree of the notes), for small f.

f(1) = E[g_root],  g_root = theta(-Delta_root) - (1/2) sum_{k in d root} b_{root,k},
with b the link term of Eq. ftree. g_root depends on the couplings of a ball of depth R around the root
and on the cavity messages Delta_{leaf -> parent} that enter the ball from outside, which are drawn from
the population of the cavity equation (RMT_infinite_tree.population).

The couplings of the ball are drawn from a mixture
    q = pi_0 p + sum_k pi_k q_k ,
where p is the true distribution (independent Gaussians of mean m0 and standard deviation sigma) and
q_k is p with the means shifted to a configuration of small cost (the minimiser of the cost of
Sec. clustertails of the notes, centred at a node or link near the root). The estimate
    f = E_q[ g_root p/q ]
is unbiased for any choice of the shifts; the shifts only reduce its variance.

Kinds:
  UG : couplings u = J_ij ~ N(-mu, sigma^2); link weight X = u v if u, v > 0.
  P  : couplings a ~ N(mu, sigma^2); link weight p = a b if p > 0 (loss of the P-property).
Shifted configurations:
  'link' : central link at u = v = 1 (X = 1), other links at the mean (UG, mu >= 0; P, mu = 0);
  'node' : radial configuration s_r of RMT_small_sigma.cost_I (P, mu > 0), links at distance r
           from the central node at u = v = s_r for r < 4;
  'linkrad' : radial configuration around a central link (RMT_small_sigma.cost_I(-mu, 'link')),
           the link at profile_link[0] and the links at distance r at profile_link[r];
  'star' : central node with its c links at u = v = 1/sqrt(k) on k of them (k = 2, 3), for the
           degenerate case mu = 0.
"""
import numpy as np
import RMT_infinite_tree as T

c = 3


class Ball:
    """Rooted ball of depth R of the c-regular tree. Links are indexed by their child node."""

    def __init__(self, R):
        self.R = R
        parent, depth = [-1], [0]
        level = [0]
        for d in range(1, R + 1):
            new = []
            for v in level:
                for _ in range(c if v == 0 else c - 1):
                    parent.append(v)
                    depth.append(d)
                    new.append(len(parent) - 1)
            level = new
        self.parent = np.array(parent)
        self.depth = np.array(depth)
        self.n = len(parent)
        self.levels = [np.where(self.depth == d)[0] for d in range(R + 1)]
        # adjacency for distances
        self.adj = [[] for _ in range(self.n)]
        for v in range(1, self.n):
            self.adj[v].append(self.parent[v])
            self.adj[self.parent[v]].append(v)

    def dist_from(self, v0):
        d = np.full(self.n, -1)
        d[v0] = 0
        q = [v0]
        for x in q:
            for y in self.adj[x]:
                if d[y] < 0:
                    d[y] = d[x] + 1
                    q.append(y)
        return d

    def link_dist_node(self, v0):
        """Distance of each link (child index) from node v0: min of the distances of its endpoints."""
        d = self.dist_from(v0)
        ld = np.full(self.n, -1)
        ld[1:] = np.minimum(d[1:], d[self.parent[1:]])
        return ld

    def link_dist_link(self, e0):
        """Distance of each link from link e0 (0 for e0 itself)."""
        d1, d2 = self.dist_from(e0), self.dist_from(self.parent[e0])
        ld = np.full(self.n, -1)
        ld[1:] = np.minimum(np.minimum(d1[1:], d1[self.parent[1:]]),
                            np.minimum(d2[1:], d2[self.parent[1:]])) + 1
        ld[e0] = 0
        return ld


def shifts(ball, kind, mu, family, rc, profile=None, profile_link=None):
    """List of shifted means (array n_links x 2, rows indexed by child node; row 0 unused)."""
    m0 = -mu if kind == "UG" else mu
    out = []
    base = np.full((ball.n, 2), m0)
    if family == "link":
        for e in range(1, ball.n):
            if ball.depth[e] <= rc + 1 and ball.depth[e] >= 1:
                m = base.copy()
                m[e] = 1.0
                out.append(m)
    elif family == "node":
        for v in range(ball.n):
            if ball.depth[v] <= rc:
                ld = ball.link_dist_node(v)
                m = base.copy()
                for r, s in enumerate(profile):
                    sel = ld == r
                    sel[0] = False
                    m[sel] = s
                out.append(m)
    elif family == "linkrad":
        # radial configuration around a central link: profile[0] on the link, profile[r] at distance r
        for e in range(1, ball.n):
            if 1 <= ball.depth[e] <= rc + 1:
                ld = ball.link_dist_link(e)
                m = base.copy()
                for r, sv in enumerate(profile_link):
                    sel = ld == r
                    sel[0] = False
                    m[sel] = sv
                out.append(m)
    elif family == "star":
        import itertools
        for v in range(ball.n):
            if ball.depth[v] <= rc:
                nb = [x for x in ball.adj[v]]
                links = [x if ball.parent[x] == v else v for x in nb]   # child index of each link
                for k in (2, 3):
                    for sub in itertools.combinations(links, k):
                        m = base.copy()
                        for e in sub:
                            m[e] = 1 / np.sqrt(k)
                        out.append(m)
    return out


def X_of(kind, x1, x2):
    if kind == "UG":
        return np.where((x1 > 0) & (x2 > 0), x1 * x2, 0.0)
    p = x1 * x2
    return np.where(p > 0, p, 0.0)


def estimate(kind, mu, s, families, R=6, rc=2, n=200_000, B=20_000, M=1_000_000, sweeps=30, pi0=0.02,
             profile=None, profile_link=None, rng=None, return_samples=False):
    rng = np.random.default_rng() if rng is None else rng
    sampler = T.sample_X if kind == "UG" else T.sample_X_P
    D = T.population(mu, s, c, 1.0, M, sweeps, rng, sampler)
    ball = Ball(R)
    m0 = -mu if kind == "UG" else mu
    comps = []
    for fam in families:
        comps += shifts(ball, kind, mu, fam, rc, profile, profile_link)
    K = len(comps)
    Mu = np.array(comps)[:, 1:, :].reshape(K, -1)                 # K x (2 E)
    A = (Mu - m0) / s ** 2                                        # log q_k/p = A_k . x + B_k
    Bk = -((Mu ** 2 - m0 ** 2) / (2 * s ** 2)).sum(axis=1)
    logpi = np.log(np.r_[pi0, np.full(K, (1 - pi0) / K)])
    E = ball.n - 1
    leaves = ball.levels[-1]
    lw_all, g_all = [], []
    done = 0
    while done < n:
        b_ = min(B, n - done)
        comp = rng.choice(K + 1, size=b_, p=np.exp(logpi))
        x = m0 + s * rng.standard_normal((b_, 2 * E))
        sel = comp > 0
        x[sel] += Mu[comp[sel] - 1] - m0
        L = x @ A.T + Bk                                          # b_ x K
        Lall = np.concatenate([np.zeros((b_, 1)), L], axis=1) + logpi
        mx = Lall.max(axis=1, keepdims=True)
        lq = (mx[:, 0] + np.log(np.exp(Lall - mx).sum(axis=1)))   # log q/p
        lw = -lq
        xx = x.reshape(b_, E, 2)
        X = np.zeros((b_, ball.n))
        X[:, 1:] = X_of(kind, xx[:, :, 0], xx[:, :, 1])
        # upward messages
        up = np.zeros((b_, ball.n))
        up[:, leaves] = D[rng.integers(0, len(D), (b_, len(leaves)))]
        for d in range(ball.R - 1, 0, -1):
            for v in ball.levels[d]:
                pass
            nodes = ball.levels[d]
            ch = ball.levels[d + 1]
            acc = np.zeros((b_, ball.n))
            np.add.at(acc.T, ball.parent[ch], (X[:, ch] / up[:, ch]).T)
            up[:, nodes] = 1.0 - acc[:, nodes]
        rch = ball.levels[1]
        terms = X[:, rch] / up[:, rch]
        tot = terms.sum(axis=1)
        Droot = 1.0 - tot
        g = (Droot < 0).astype(float)
        for j, k in enumerate(rch):
            Dr = 1.0 - (tot - terms[:, j])                           # Delta_{root -> k}
            Dk = up[:, k]
            P = Dr * Dk
            bb = ((Dr > 0) & (Dk > 0) & (X[:, k] > P)).astype(float) - \
                 ((Dr < 0) & (Dk < 0) & (X[:, k] > P)).astype(float)
            g -= 0.5 * bb
        lw_all.append(lw)
        g_all.append(g)
        done += b_
    lw = np.concatenate(lw_all)
    g = np.concatenate(g_all)
    ref = lw.max()
    v = g * np.exp(lw - ref)
    mean, err = v.mean(), v.std() / np.sqrt(len(v))
    nz = g != 0
    ess = (np.exp(lw[nz] - ref).sum() ** 2 / np.exp(2 * (lw[nz] - ref)).sum()) if nz.any() else 0.0
    out = dict(logf=np.log(abs(mean)) + ref if mean != 0 else -np.inf, rel=abs(err / mean) if mean else np.inf,
               sign=np.sign(mean), frac_nonzero=nz.mean(), ess=ess)
    if return_samples:
        out.update(lw=lw, g=g)
    return out
