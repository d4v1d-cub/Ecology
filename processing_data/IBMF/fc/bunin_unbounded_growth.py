#!/usr/bin/env python3
"""Replica-symmetric (cavity) predictions of Bunin, PRE 95, 042414 (2017), for equal carrying capacities (sigma_K = 0).

Couplings with mean mu/N, standard deviation sigma/sqrt(N) and corr(a_ij, a_ji) = gamma (our FC convention, K_i = 1).
Parametrized by Delta, with w_k(D) = int_{-D}^inf Dz (z + D)^k (Eqs. 10-12, u = 1/sigma at large N):
    q = w2/w1^2,  v = w0/(w1 sqrt(q)),  u = gamma v + sqrt(q) w1,  h = D sqrt(q),  phi = w0,  sigma = 1/u
    UFP/MA boundary:   phi = (u - gamma v)^2        ->  sigma_c = sqrt(2)/(1 + gamma)
    unbounded growth:  <N> = 1/(sigma h + mu) diverges, sigma h + mu = 0
The expression for h is exact in the UFP phase and approximate in the MA phase (sigma > sigma_c), so sigma_UG is
approximate whenever it lies above sigma_c.
Usage: python bunin_unbounded_growth.py   (prints a table of sigma_c and sigma_UG)
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def _state(D, gamma):
    w0 = norm.cdf(D)
    w1 = norm.pdf(D) + D * w0
    w2 = w0 + D * w1
    q = w2 / w1 ** 2
    v = w0 / (w1 * np.sqrt(q))
    u = gamma * v + np.sqrt(q) * w1
    return dict(sigma=1 / u, h=D * np.sqrt(q), phi=w0, mc=w0 - (u - gamma * v) ** 2)


def sigma_c(gamma):
    D = brentq(lambda D: _state(D, gamma)['mc'], -5, 5)
    return _state(D, gamma)['sigma']


def sigma_ug(gamma, mu):
    """sigma at which sigma h + mu = 0 (largest root with sigma > 0)"""
    f = lambda D: (lambda s: s['sigma'] * s['h'] + mu)(_state(D, gamma))
    Ds = np.linspace(-8, 5, 2000)
    fs = np.array([f(D) for D in Ds])
    roots = [brentq(f, Ds[i], Ds[i + 1]) for i in range(len(Ds) - 1) if fs[i] * fs[i + 1] < 0]
    sig = [_state(D, gamma)['sigma'] for D in roots]
    sig = [s for s in sig if 0 < s < 1e3]
    return max(sig) if sig else np.nan


if __name__ == '__main__':
    for g in (1.0, 0.5, 0.0):
        print(f"gamma={g:+.1f}  sigma_c={sigma_c(g):.4f}  " +
              "  ".join(f"mu={mu}: sigma_UG={sigma_ug(g, mu):.4f}" for mu in (2.0, 4.0, 6.0)))
