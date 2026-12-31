"""Exact calibration of local-stochastic volatility models.

This program accompanies the article of the same title. It calibrates the leverage function to the implied
volatilities of the EURO STOXX 50 index on March 1, 2010 and prints the errors of the calls.

    python exact_calibration.py [heston | bergomi | rough] [number of paths]

The calls come from an implicit scheme for Dupire's equation, whose local volatility is fitted to the quotes.
  algorithm : Section 1.2 of the article (convergence proved), a literal transcription
  fast      : Section 2.3 of the article (exact calls, convergence observed)
Prices are divided by the forward, so S(0) = 1. Requires numpy and scipy. Running time: less than one minute.
"""
import csv
import os
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")            # the matrices are small: one thread is faster

import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr, ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
QUOTES = os.path.join(HERE, "..", "data", "eurostoxx50_2010-03-01.csv")
C0 = 0.9813436                      # correlation of a normal and a Laplace variable at the same quantile level


# ---------------------------------------------------------------- the grid and the market

class Grid:
    """Strikes S_0 < ... < S_K; second differences D2 as in the article."""

    def __init__(self, S):
        self.S, self.h, self.K = S, np.diff(S), len(S) - 1
        self.w = np.r_[1.0, self.h[:-1] + self.h[1:], 1.0]          # h_{k-1} + h_k at the interior strikes

    def D2(self, g):
        d = np.diff(g, axis=-1) / self.h
        zero = np.zeros(d.shape[:-1] + (1,))
        return np.concatenate([d, zero], -1) - np.concatenate([zero, d], -1)

    def matrix(self):
        return self.D2(np.eye(self.K + 1))                          # symmetric

    def calls(self, q):
        return np.maximum(self.S[:, None] - self.S[None], 0).T @ q


def solve(a, q, grid):
    """Solution x of x - D2[a x] = q for every row. All the operations are sums of positive numbers."""
    up, down, K = 1 / grid.h, 1 / grid.h, grid.K
    pivot, x = np.empty_like(q), np.empty_like(q)
    move_up, move_down = a[:, :-1] * up, a[:, 1:] * down            # rates k -> k+1 and k+1 -> k
    rest = 1.0 + 0.0 * a[:, 0]                                      # pivot minus the rate to the right
    for k in range(K + 1):
        right = move_up[:, k] if k < K else 0.0
        pivot[:, k] = rest + right
        x[:, k] = q[:, k] + (move_up[:, k - 1] * x[:, k - 1] / pivot[:, k - 1] if k > 0 else 0.0)
        if k < K:
            rest = 1.0 + move_down[:, k] * rest / pivot[:, k]
    x[:, K] /= pivot[:, K]
    for k in range(K - 1, -1, -1):
        x[:, k] = (x[:, k] + move_down[:, k] * x[:, k + 1]) / pivot[:, k]
    return x


def dupire_step(grid, m, theta, dt):
    """One implicit step for the masses with the local volatility theta on the strikes. Returns the masses and C^{n+1} - C^n."""
    a = dt * (theta * grid.S) ** 2 / grid.w
    a[[0, -1]] = 0.0
    m = solve(a[None], m[None], grid)[0]
    return m, a * m


def implied_volatility(C, k, T):
    def price(v):
        d = -np.log(k) / (v * np.sqrt(T)) + 0.5 * v * np.sqrt(T)
        return ndtr(d) - k * ndtr(d - v * np.sqrt(T))
    return brentq(lambda v: price(v) - C, 1e-3, 3.0, xtol=1e-13)


def read_quotes(expiries):
    quotes = {}
    with open(QUOTES, newline="") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            quotes.setdefault(float(row["expiry"]), []).append((float(row["strike"]), float(row["volatility"])))
    return [(T, *np.array(quotes[T]).T) for T in sorted(quotes)[:expiries]]


def market(quotes, dt, width):
    """Dates, grid, and an implicit scheme fitted to the quotes: masses m[n], increments dC[n] = C^{n+1} - C^n, and calls C[n].
    The quoted strikes belong to the grid."""
    quoted = np.unique(np.concatenate([k for _, k, _ in quotes] + [[1.0]]))
    knots = np.r_[0.02, 0.05, 0.1, 0.2, 0.35, quoted, 1.8, 2.3, 3.2, 5.0]
    S = [knots[0]]
    for a, b in zip(knots[:-1], knots[1:]):
        n = max(1, int(np.ceil(np.log(b / a) / (width * (1 + 6 * max(abs(np.log(a)), abs(np.log(b))))))))
        S.extend(np.geomspace(a, b, n + 1)[1:])
    grid = Grid(np.array(S))
    dates, m, dC, t0 = [0.0], [(grid.S == 1.0) * 1.0], [], 0.0
    for T, k, vol in quotes:
        n = max(3, int(round((T - t0) / dt)))
        h, index = (T - t0) / n, np.searchsorted(grid.S, k - 1e-9)

        def path(theta):
            out, sigma = [(m[-1], None)], np.interp(np.log(grid.S), np.log(k), theta)
            for _ in range(n):
                out.append(dupire_step(grid, out[-1][0], sigma, h))
            return out[1:]

        def error(theta):
            c = grid.calls(path(theta)[-1][0])[index]
            model = [implied_volatility(x, s, T) for x, s in zip(c, k)]
            return np.r_[np.array(model) - vol, 1e-3 * np.diff(theta, 2)]

        theta = least_squares(error, vol, bounds=(0.03, 1.5), xtol=1e-10, ftol=1e-12).x
        for mass, increment in path(theta):
            m.append(mass)
            dC.append(increment)
        dates.extend(t0 + h * np.arange(1, n + 1))
        t0 = T
    return np.array(dates), grid, dict(m=np.array(m), dC=np.array(dC), C=np.array([grid.calls(x) for x in m]))


# ---------------------------------------------------------------- the volatility

def volatility(name, dates, M, seed=0, sub=8):
    """Returns rho and, for each step and path: the increment dB, the integrals of A and of sqrt(A) dB over the step,
    the integral that is known at the beginning of the step, and A at the dates."""
    rng, N = np.random.default_rng(seed), len(dates) - 1
    fine = np.concatenate([np.linspace(a, b, sub + 1)[:-1] for a, b in zip(dates[:-1], dates[1:])] + [dates[-1:]])
    dt = np.diff(fine)[:, None]
    dB = np.sqrt(dt) * rng.standard_normal((N * sub, M))
    A = np.ones((N * sub + 1, M))
    known = None
    if name == "heston":
        kappa, mean, nu, rho = 2.0230, 0.0964, 1.3275, -0.8176
        A[0] = 0.1052
        for i in range(N * sub):                                    # drift-implicit Euler scheme, truncated at 0
            A[i + 1] = np.maximum((A[i] + kappa * mean * dt[i] + nu * np.sqrt(A[i]) * dB[i]) / (1 + kappa * dt[i]), 0)
        h = np.diff(dates)[:, None]
        known = mean * h + (A[:-1:sub] - mean) * (1 - np.exp(-kappa * h)) / kappa
    elif name == "bergomi":
        kappa, nu, rho, Y, var = 1.5, 1.8, -0.7, np.zeros(M), 0.0
        for i in range(N * sub):
            decay = np.exp(-kappa * dt[i, 0])
            Y, var = decay * (Y + dB[i]), decay ** 2 * (var + dt[i, 0])
            A[i + 1] = np.exp(nu * Y - 0.5 * nu ** 2 * var)
    elif name == "rough":
        H, eta, rho = 0.1, 1.9, -0.7
        for i in range(N * sub):                                    # weights: mean of the kernel over each small step
            left, right = fine[i + 1] - fine[: i + 1], np.maximum(fine[i + 1] - fine[1 : i + 2], 0)
            weight = np.sqrt(2 * H) / (H + 0.5) * (left ** (H + 0.5) - right ** (H + 0.5)) / dt[: i + 1, 0]
            var = (weight ** 2 * dt[: i + 1, 0]).sum()
            A[i + 1] = np.exp(eta * weight @ dB[: i + 1] - 0.5 * eta ** 2 * var)
    else:
        raise ValueError("unknown model: " + name)
    total = lambda x: x.reshape(N, sub, M).sum(1)
    I = np.maximum(total(0.5 * (A[1:] + A[:-1]) * dt), 1e-12)
    if known is None:                                               # integral over the previous step, with the current length
        h = np.diff(dates)[:, None]
        known = np.concatenate([h[:1] * A[:1], I[:-1] / h[:-1] * h[1:]])
    return rho, dict(dB=total(dB), I=I, Y=total(np.sqrt(A[:-1]) * dB), known=np.maximum(known, 1e-12), A=A[::sub])


# ---------------------------------------------------------------- the calibration

def implicit_step(q, I, dC, m, pi, grid, sweeps, tol=1e-13):
    """Step 1: alternate between the tridiagonal systems and the update of e. Returns e, the distributions, the number of iterations."""
    inside = slice(1, -1)
    ratio = (pi @ q)[inside] / np.maximum((pi * I) @ q, 1e-300)[inside]
    positive = (pi @ q)[inside] > 1e-14
    ratio = np.interp(np.arange(grid.K - 1), np.flatnonzero(positive), ratio[positive])
    e = np.zeros(grid.K + 1)
    for it in range(1, sweeps + 1):
        e[inside] = (dC / m)[inside] * ratio
        x = solve(I[:, None] * e, q, grid)                          # M independent tridiagonal systems
        if abs(grid.calls(pi @ x - m)).max() < tol:
            break
        ratio = (pi @ x)[inside] / ((pi * I) @ x)[inside]
    return e, x, it


def correction(q, m, pi):
    """Step 3: the increasing transport of the mean of q to m, applied to every path."""
    p = pi @ q
    F, G = np.cumsum(p), np.cumsum(m)
    F, G = np.r_[0.0, F / F[-1]], np.r_[0.0, G / G[-1]]
    levels = np.unique(np.r_[F, G])
    size, middle = np.diff(levels), 0.5 * (levels[1:] + levels[:-1])
    i = np.clip(np.searchsorted(F, middle) - 1, 0, len(p) - 1)
    k = np.clip(np.searchsorted(G, middle) - 1, 0, len(p) - 1)
    T = np.zeros((len(p), len(p)))
    np.add.at(T, (i, k), size)
    row = T.sum(1)
    T = np.where(row[:, None] > 0, T / np.where(row > 0, row, 1.0)[:, None], np.eye(len(p)))
    return q @ T


def algorithm(grid, mk, rho, vol, pi, sweeps=60):
    """Section 1.2. Yields the date index, the calls of the model, the smallest mass, and the leverage function."""
    r, D, one = rho / C0, grid.matrix(), np.eye(grid.K + 1)
    q = np.tile(mk["m"][0], (len(pi), 1))
    for n in range(len(mk["dC"])):
        m, dC, h = mk["m"][n + 1], mk["dC"][n], vol["h"][n]
        e, _, it = implicit_step(q, vol["known"][n], dC, m, pi, grid, sweeps)
        z, new = vol["dB"][n] / np.sqrt(h), np.empty_like(q)
        R = np.linalg.inv(one - vol["known"][n][:, None, None] * (e[:, None] * D))
        for j in range(len(pi)):                                    # step 2: transition given the noise of the path
            F = np.clip(np.cumsum(R[j], 1), 0.0, 1.0)
            F[:, -1] = 1.0
            F = ndtr((ndtri(F) - r * z[j]) / np.sqrt(1 - r * r))
            new[j] = q[j] @ np.diff(F, axis=1, prepend=0.0)
        q = correction(new, m, pi)
        yield n + 1, grid.calls(pi @ q), q.min(), it, np.sqrt(e * grid.w / h) / grid.S


def fast_version(grid, mk, rho, vol, pi, sweeps=2):
    """Section 2.3, with fixed strikes. The calls at the date t* are interpolated between C^n and C^{n+1}."""
    x, q = np.log(grid.S), None
    edges = 0.5 * (x[1:] + x[:-1])
    gap = 1e-7 * np.arange(len(edges))
    for n in range(len(mk["dC"])):
        m, dC, I, Y = mk["m"][n + 1], mk["dC"][n], vol["I"][n], rho * vol["Y"][n]
        if n == 0:                                                  # log-normal distribution given the path
            at = np.argmin(abs(grid.S - 1))
            lev2 = (2 * ndtri(0.5 + mk["C"][1][at] / 2)) ** 2 / (pi @ I)
            F = ndtr((edges[None] - (np.sqrt(lev2) * Y - 0.5 * lev2 * I)[:, None]) / np.sqrt(lev2 * (1 - rho ** 2) * I)[:, None])
            q, it = correction(np.diff(np.c_[np.zeros(len(pi)), F, np.ones(len(pi))], axis=1), m, pi), 0
        else:
            J, before = rho ** 2 * I, mk["m"][n]
            middle = (1 - rho ** 2) * before + rho ** 2 * m
            inside = np.flatnonzero((before > 1e-10) & (middle > 1e-10) & (dC > 0))        # flat in the far tails
            mean = (pi @ q)[inside] / ((pi * J) @ q)[inside]
            lev2 = grid.w[inside] / grid.S[inside] ** 2 * rho ** 2 * dC[inside] / np.sqrt(before * middle)[inside] * mean
            lev2 = np.interp(np.arange(grid.K + 1), inside, lev2)
            lev = np.sqrt(lev2)
            l, slope = 0.5 * (lev[1:] + lev[:-1]), np.diff(lev) / np.diff(x)
            moved = np.empty_like(q)
            for j in range(len(pi)):                                # part (a): each path is moved by its own noise
                X = edges + l * Y[j] - 0.5 * l ** 2 * J[j] + 0.5 * l * slope * (Y[j] ** 2 - J[j])
                X = np.maximum.accumulate(X - gap) + gap                # increasing order
                X = np.r_[2 * X[0] - X[2], X, 2 * X[-1] - X[-3]]
                F = PchipInterpolator(X, np.r_[0.0, np.clip(np.cumsum(q[j])[:-1], 0, 1), 1.0])(np.clip(edges, X[0], X[-1]))
                moved[j] = np.diff(np.r_[0.0, np.maximum.accumulate(np.clip(F, 0, 1)), 1.0])
            q = correction(moved, middle, pi)
            _, q, it = implicit_step(q, (1 - rho ** 2) * I, (1 - rho ** 2) * dC, m, pi, grid, sweeps)        # part (b)
            q = correction(q, m, pi)
        V = (pi * vol["A"][n + 1]) @ q / np.maximum(m, 1e-300)
        yield n + 1, grid.calls(pi @ q), q.min(), it, V


def main(name="heston", M=200):
    quotes = read_quotes(8)
    start = time.perf_counter()
    dates, grid, mk = market(quotes, dt=0.05, width=0.012)
    fit_seconds = time.perf_counter() - start
    C = mk["C"]
    quoted = np.concatenate([v for _, _, v in quotes])
    quote_nodes = {}
    fitted = []
    for maturity, strikes, _ in quotes:
        n = np.argmin(abs(dates - maturity))
        indices = np.array([np.argmin(abs(grid.S - strike)) for strike in strikes])
        if abs(dates[n] - maturity) > 1e-12 or not np.allclose(grid.S[indices], strikes, rtol=0, atol=1e-12):
            raise RuntimeError("The grid does not contain every quoted date and strike")
        quote_nodes[n] = (maturity, strikes, indices)
        fitted.extend(implied_volatility(C[n, i], strike, maturity) for i, strike in zip(indices, strikes))
    fitted = np.asarray(fitted)
    print(f"{len(quotes)} expiries, {len(quoted)} quotes, {len(dates) - 1} time steps, {grid.K + 1} strikes")
    fit_error = 1e4 * (fitted - quoted)
    print(f"fitted target versus raw quotes: RMS {np.sqrt(np.mean(fit_error**2)):.3f} bp, "
          f"max {np.max(abs(fit_error)):.3f} bp, target preparation {fit_seconds:.2f} s")
    start = time.perf_counter()
    rho, vol = volatility(name, dates, M)
    factor_seconds = time.perf_counter() - start
    vol["h"], pi = np.diff(dates), np.full(M, 1 / M)
    print(f"model {name}, rho = {rho}, {M} paths")
    np.seterr(over="ignore", under="ignore")
    for label, scheme in (("algorithm", algorithm), ("fast version", fast_version)):
        start, worst, smallest = time.perf_counter(), 0.0, 0.0
        iterations, model_vols = [], []
        for n, calls, low, it, _ in scheme(grid, mk, rho, vol, pi):
            worst, smallest = max(worst, abs(calls - C[n])[1:-1].max()), min(smallest, low)
            iterations.append(it)
            if n in quote_nodes:
                maturity, strikes, indices = quote_nodes[n]
                model_vols.extend(implied_volatility(calls[i], strike, maturity) for i, strike in zip(indices, strikes))
        solve_seconds = time.perf_counter() - start
        model_vols = np.asarray(model_vols)
        raw_error = 1e4 * (model_vols - quoted)
        target_error = 1e4 * (model_vols - fitted)
        print(f"{label:13s} target call max {worst:.1e} (S(0) = 1), target IV max {np.max(abs(target_error)):.2e} bp, "
              f"raw IV RMS {np.sqrt(np.mean(raw_error**2)):.3f} bp, raw IV max {np.max(abs(raw_error)):.3f} bp")
        print(f"{'':13s} smallest mass {smallest:.1e}, iterations per step {np.mean(iterations):.1f}, "
              f"factor + solver {factor_seconds + solve_seconds:.2f} s (solver {solve_seconds:.2f} s)")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["heston"]), *(int(a) for a in sys.argv[2:3]))
