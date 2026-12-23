"""Spectral tail of the star, rho(lambda) = 2 lambda P_phi(lambda^2), phi = sum_{j=1}^c u_j v_j,
u, v ~ N(-mu, sigma^2) independent.

exact:   P_phi(phi) = e^{-xi phi} Z(xi)^c int dt/(2pi) e^{-i t phi} [Z(xi+it)/Z(xi)]^c   (any |xi|<1/sigma^2)
         Z(s) = <e^{s uv}> = (1 - s^2 sigma^4)^{-1/2} exp[mu^2 s / (1 - s sigma^2)]
small sigma (mu != 0), m = |mu| sqrt(c):
         rho ~ m^{(1-c)/2} lambda^{(c-1)/2} (2 - m/lambda)^{-c/2} exp[-(lambda-m)^2/sigma^2] / (sigma sqrt(pi))
mu = 0:  rho ~ 2^{1-c/2} lambda^{c-1} exp(-lambda^2/sigma^2) / (Gamma(c/2) sigma^c)
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

c = 3


def logZ(s, mu, sig):
    return -0.5 * np.log(1 - s * sig**2) - 0.5 * np.log(1 + s * sig**2) + mu**2 * s / (1 - s * sig**2)


def rho_exact(lam, mu, sig):
    phi = lam**2
    m = abs(mu) * np.sqrt(c)
    xi = (1 - m / lam) / sig**2 if mu != 0 else (1 - c * sig**2 / (2 * phi)) / sig**2
    xi = np.clip(xi, -0.999 / sig**2, 0.999 / sig**2)
    L0 = logZ(xi, mu, sig).real
    f = lambda t: (np.exp(-1j * t * phi + c * (logZ(xi + 1j * t, mu, sig) - L0))).real
    I = 2 * quad(f, 0, np.inf, limit=2000, epsabs=0, epsrel=1e-10)[0] / (2 * np.pi)
    return np.log(2 * lam) - xi * phi + c * L0 + np.log(I)


def rho_small_sigma(lam, mu, sig):
    m = abs(mu) * np.sqrt(c)
    return (0.5 * (1 - c) * np.log(m) + 0.5 * (c - 1) * np.log(lam) - 0.5 * c * np.log(2 - m / lam)
            - (lam - m)**2 / sig**2 - np.log(sig * np.sqrt(np.pi)))


def rho_mu0(lam, sig):
    return (1 - c / 2) * np.log(2) + (c - 1) * np.log(lam) - lam**2 / sig**2 - np.log(gamma(c / 2) * sig**c)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # check of Z by sampling
    for mu, sig, s in ((0.3, 0.4, 2.0), (-0.2, 0.5, -1.5)):
        u, v = rng.normal(-mu, sig, 10**7), rng.normal(-mu, sig, 10**7)
        print(f"Z check mu={mu} sig={sig} xi={s}: MC {np.log(np.mean(np.exp(s*u*v))):.5f}  formula {logZ(s, mu, sig):.5f}")
    # check of the exact representation against sampled stars
    mu, sig = 0.2, 0.3
    u, v = rng.normal(-mu, sig, (2 * 10**7, c)), rng.normal(-mu, sig, (2 * 10**7, c))
    phi = np.sum(u * v, 1)
    lamS = np.sqrt(phi[phi > 0])
    for lam in (0.5, 0.7, 0.9):
        h = 0.01
        frac = np.sum(np.abs(lamS - lam) < h / 2) / len(phi) / h
        print(f"MC mu={mu} sig={sig} lam={lam}: log rho MC {np.log(frac):.3f}  exact {rho_exact(lam, mu, sig):.3f}")
    for mu in (0.1, 0.2, 0.36):
        for sig in (0.1, 0.2, 0.3):
            out = []
            for lam in (0.5, 1.0, 2.0):
                if lam < abs(mu) * np.sqrt(c) / 2 * 1.2:
                    continue
                out.append(f"lam={lam}: {rho_exact(lam, mu, sig):9.3f} {rho_small_sigma(lam, mu, sig):9.3f}")
            print(f"mu={mu} sig={sig}  (exact, small-sigma)  " + "   ".join(out))
    for sig in (0.1, 0.2, 0.3):
        print(f"mu=0 sig={sig}  " + "   ".join(
            f"lam={lam}: {rho_exact(lam, 0.0, sig):9.3f} {rho_mu0(lam, sig):9.3f}" for lam in (0.5, 1.0, 2.0)))
