"""Numerical verification of the exponential-clock algorithm for all rho in [-1, 1].

Usage:
    python code/check_exp_clock.py

Requires numpy and scipy. Uses exact_calibration.py (from Paper 1) and
data/eurostoxx50_2010-03-01.csv.
"""
import os
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exact_calibration as ec


def laplace_cdf(x, h):
    """CDF of a centered Laplace variable with variance h."""
    scale = np.sqrt(0.5 * h)
    y = x / scale
    return np.where(y < 0.0, 0.5 * np.exp(y), 1.0 - 0.5 * np.exp(-y))


def exp_clock_step2_matrix(R, u, rho):
    """Conditional transition matrix R* given uniform Laplace level u and correlation rho in [-1, 1]."""
    F = np.clip(np.cumsum(R, axis=1), 0.0, 1.0)
    F[:, -1] = 1.0
    a = abs(rho)
    F_star = a * (u <= F).astype(float) + (1.0 - a) * F
    F_star[:, -1] = 1.0
    return np.diff(F_star, axis=1, prepend=0.0)


def test_one_step_correlation():
    print("=== Test 1: One-step realized correlation (sigma=0.2, h=0.02, fine log-grid) ===")
    x = np.linspace(-0.35, 0.35, 401)
    S = np.exp(x)
    grid = ec.Grid(S)
    D, one = grid.matrix(), np.eye(grid.K + 1)
    h, sigma = 0.02, 0.2
    a = h * (sigma * grid.S) ** 2 / grid.w
    a[[0, -1]] = 0.0
    i0 = len(S) // 2
    row = np.linalg.inv(one - a[:, None] * D)[i0]
    F0 = np.clip(np.cumsum(row), 0.0, 1.0)
    F0[-1] = 1.0
    var_x = (row @ (x ** 2)) - (row @ x) ** 2

    rng = np.random.default_rng(7)
    M = 200_000
    theta = rng.exponential(scale=h, size=M)
    dB = np.sqrt(theta) * rng.standard_normal(M)

    print(f"{'rho':>7s} | {'realized':>10s} | {'abs err':>10s}")
    print("-" * 35)
    for rho in (-1.00, -0.995, -0.99, -0.98, -0.95, -0.90, -0.70, 0.0, 0.90, 1.00):
        sgn = -1.0 if rho < 0 else 1.0
        u = laplace_cdf(sgn * dB, h)
        idx = np.clip(np.searchsorted(F0, u), 0, grid.K)
        q_x = x[idx]
        mean_x = abs(rho) * q_x + (1.0 - abs(rho)) * (row @ x)
        corr = float(np.mean(mean_x * dB) / np.sqrt(var_x * h))
        print(f"{rho:7.3f} | {corr:10.5f} | {abs(corr - rho):10.5f}")
    print()


def test_eurostoxx_full(rhos=(-0.8176, -0.98, -0.99, -1.0)):
    print("=== Test 2: Full EURO STOXX 50 calibration (Heston, 8 expiries, M=200) ===")
    quotes = ec.read_quotes(8)
    dates, grid, mk = ec.market(quotes, dt=0.05, width=0.012)
    h_arr = np.diff(dates)
    N = len(h_arr)
    M = 200
    pi = np.full(M, 1.0 / M)
    D, one = grid.matrix(), np.eye(grid.K + 1)
    kappa, mean, nu, A0 = 2.0230, 0.0964, 1.3275, 0.1052

    rng = np.random.default_rng(0)
    sub = 8
    dB = np.empty((N, M))
    known = np.empty((N, M))
    tau = np.zeros(M)
    A = np.full(M, A0)
    max_clock_dev = 0.0
    for n in range(N):
        h = h_arr[n]
        known[n] = np.maximum(mean * h + (A - mean) * (1.0 - np.exp(-kappa * h)) / kappa, 1e-12)
        theta = rng.exponential(scale=h, size=M)
        dt = theta / sub
        inc_sum = np.zeros(M)
        for _ in range(sub):
            inc = np.sqrt(dt) * rng.standard_normal(M)
            inc_sum += inc
            A = np.maximum((A + kappa * mean * dt + nu * np.sqrt(A) * inc) / (1.0 + kappa * dt), 0.0)
        dB[n] = inc_sum
        tau += theta
        max_clock_dev = max(max_clock_dev, float(np.sqrt(np.mean((tau - dates[n + 1]) ** 2))))

    print(f"Grid: {N} steps, {grid.K + 1} strikes, M={M}; max RMS clock deviation = {max_clock_dev:.4f} yr")
    print(f"{'rho':>8s} | {'time (s)':>8s} | {'call max':>10s} | {'min mass':>10s} | {'it/step':>7s}")
    print("-" * 55)
    np.seterr(over="ignore", under="ignore")
    for rho in rhos:
        sgn = -1.0 if rho < 0 else 1.0
        q = np.tile(mk["m"][0], (M, 1))
        worst, smallest, its = 0.0, 0.0, []
        t0 = time.perf_counter()
        for n in range(N):
            m, dC, h = mk["m"][n + 1], mk["dC"][n], h_arr[n]
            e, _, it = ec.implicit_step(q, known[n], dC, m, pi, grid, sweeps=60)
            its.append(it)
            u = laplace_cdf(sgn * dB[n], h)
            R = np.linalg.inv(one - known[n][:, None, None] * (e[:, None] * D))
            new = np.empty_like(q)
            for j in range(M):
                Rstar = exp_clock_step2_matrix(R[j], u[j], rho)
                new[j] = q[j] @ Rstar
            q = ec.correction(new, m, pi)
            calls = grid.calls(pi @ q)
            worst = max(worst, float(abs(calls - mk["C"][n + 1])[1:-1].max()))
            smallest = min(smallest, float(q.min()))
        dt_s = time.perf_counter() - t0
        print(f"{rho:8.4f} | {dt_s:8.2f} | {worst:10.1e} | {smallest:10.1e} | {np.mean(its):7.1f}")


if __name__ == "__main__":
    test_one_step_correlation()
    test_eurostoxx_full()
