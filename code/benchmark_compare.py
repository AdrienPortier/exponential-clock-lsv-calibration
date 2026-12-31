"""Apples-to-apples EURO STOXX 50 benchmark comparing Paper 1 (Gaussian copula,
fast version) and Paper 2 (exponential-clock Laplace coupling).

Usage:
    python code/benchmark_compare.py
"""
import os
import sys
import time
from statistics import median

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exact_calibration as ec


def laplace_cdf(x, h):
    y = x / np.sqrt(0.5 * h)
    return np.where(y < 0.0, 0.5 * np.exp(y), 1.0 - 0.5 * np.exp(-y))


def exp_clock_volatility(name, dates, M, seed=0, sub=8):
    rng, h_arr = np.random.default_rng(seed), np.diff(dates)
    N = len(h_arr)
    dB = np.empty((N, M))
    known = np.empty((N, M))
    A_dates = np.empty((N + 1, M))
    if name == "heston":
        kappa, mean, nu, rho = 2.0230, 0.0964, 1.3275, -0.8176
        A = np.full(M, 0.1052)
        A_dates[0] = A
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
            A_dates[n + 1] = A
    elif name == "bergomi":
        kappa, nu, rho = 1.5, 1.8, -0.7
        Y, var = np.zeros(M), np.zeros(M)
        A = np.ones(M)
        A_dates[0] = A
        prev_I = None
        for n in range(N):
            h = h_arr[n]
            theta = rng.exponential(scale=h, size=M)
            dt = theta / sub
            inc_sum = np.zeros(M)
            I_cur = np.zeros(M)
            A_prev = A.copy()
            for _ in range(sub):
                inc = np.sqrt(dt) * rng.standard_normal(M)
                inc_sum += inc
                decay = np.exp(-kappa * dt)
                Y = decay * (Y + inc)
                var = decay ** 2 * (var + dt)
                A_new = np.exp(nu * Y - 0.5 * nu ** 2 * var)
                I_cur += 0.5 * (A_prev + A_new) * dt
                A_prev = A_new
            A = A_prev
            known[n] = np.maximum(h * A_dates[n] if n == 0 else prev_I / h_arr[n - 1] * h, 1e-12)
            prev_I = I_cur
            dB[n] = inc_sum
            A_dates[n + 1] = A
    elif name == "rough":
        H, eta, rho = 0.1, 1.9, -0.7
        A_dates[0] = 1.0
        tau_fine = np.zeros((N * sub + 1, M))
        dB_fine = np.zeros((N * sub, M))
        dt_fine = np.zeros((N * sub, M))
        for n in range(N):
            theta = rng.exponential(scale=h_arr[n], size=M)
            dt = theta / sub
            for s in range(sub):
                idx = n * sub + s
                dt_fine[idx] = dt
                tau_fine[idx + 1] = tau_fine[idx] + dt
                dB_fine[idx] = np.sqrt(dt) * rng.standard_normal(M)
        A_all = np.ones((N * sub + 1, M))
        coef = np.sqrt(2 * H) / (H + 0.5)
        for i in range(N * sub):
            left = tau_fine[i + 1 : i + 2] - tau_fine[: i + 1]
            right = np.maximum(tau_fine[i + 1 : i + 2] - tau_fine[1 : i + 2], 0.0)
            w = coef * (left ** (H + 0.5) - right ** (H + 0.5)) / np.maximum(dt_fine[: i + 1], 1e-18)
            var = np.sum(w ** 2 * dt_fine[: i + 1], axis=0)
            G = np.sum(w * dB_fine[: i + 1], axis=0)
            A_all[i + 1] = np.exp(eta * G - 0.5 * eta ** 2 * var)
        prev_I = None
        for n in range(N):
            sl = slice(n * sub, (n + 1) * sub)
            dB[n] = dB_fine[sl].sum(axis=0)
            I_cur = np.maximum(np.sum(0.5 * (A_all[sl] + A_all[n * sub + 1 : (n + 1) * sub + 1]) * dt_fine[sl], axis=0), 1e-12)
            known[n] = np.maximum(h_arr[n] * A_dates[n] if n == 0 else prev_I / h_arr[n - 1] * h_arr[n], 1e-12)
            prev_I = I_cur
            A_dates[n + 1] = A_all[(n + 1) * sub]
    else:
        raise ValueError(name)
    return rho, dict(dB=dB, known=known, A=A_dates, h=h_arr)


def exp_clock_algorithm(grid, mk, rho, vol, pi, sweeps=60):
    sgn = 1.0 if rho >= 0 else -1.0
    a_rho = abs(rho)
    D, one = grid.matrix(), np.eye(grid.K + 1)
    q = np.tile(mk["m"][0], (len(pi), 1))
    for n in range(len(mk["dC"])):
        m, dC, h = mk["m"][n + 1], mk["dC"][n], vol["h"][n]
        e, _, it = ec.implicit_step(q, vol["known"][n], dC, m, pi, grid, sweeps)
        u = laplace_cdf(sgn * vol["dB"][n], h)
        R = np.linalg.inv(one - vol["known"][n][:, None, None] * (e[:, None] * D))
        new = np.empty_like(q)
        for j in range(len(pi)):
            F = np.clip(np.cumsum(R[j], 1), 0.0, 1.0)
            F[:, -1] = 1.0
            F_star = a_rho * (u[j] <= F).astype(float) + (1.0 - a_rho) * F
            F_star[:, -1] = 1.0
            new[j] = q[j] @ np.diff(F_star, axis=1, prepend=0.0)
        q = ec.correction(new, m, pi)
        V = (pi * vol["known"][n] / h) @ q / np.maximum(m, 1e-300)
        yield n + 1, grid.calls(pi @ q), q.min(), it, V


def main():
    print("=== EURO STOXX 50 (8 expiries, 105 quotes, 52 steps, 81 strikes, M=200, median of 3 runs) ===", flush=True)
    quotes = ec.read_quotes(8)
    dates, grid, mk = ec.market(quotes, dt=0.05, width=0.012)
    C = mk["C"]
    quoted = np.concatenate([v for _, _, v in quotes])
    quote_nodes = {}
    for maturity, strikes, _ in quotes:
        n = int(np.argmin(abs(dates - maturity)))
        indices = np.array([int(np.argmin(abs(grid.S - strike))) for strike in strikes])
        quote_nodes[n] = (maturity, strikes, indices)
    M = 200
    pi = np.full(M, 1.0 / M)
    np.seterr(over="ignore", under="ignore")

    print(f"{'Model':10s} | {'Method':16s} | {'Factor+Solv(s)':>14s} | {'Solver(s)':>9s} | {'Call max':>9s} | {'Raw IV RMS':>10s} | {'it/step':>7s}", flush=True)
    print("-" * 91, flush=True)
    for model in ("heston", "bergomi", "rough"):
        def run_p1(scheme_fn):
            t_f0 = time.perf_counter()
            rho, vol = ec.volatility(model, dates, M, seed=0)
            vol["h"] = np.diff(dates)
            t_s0 = time.perf_counter()
            worst, its, model_vols = 0.0, [], []
            for n, calls, _, it, _ in scheme_fn(grid, mk, rho, vol, pi):
                worst = max(worst, float(abs(calls - C[n])[1:-1].max()))
                its.append(it)
                if n in quote_nodes:
                    mat, ks, idxs = quote_nodes[n]
                    model_vols.extend(ec.implied_volatility(calls[i], s, mat) for i, s in zip(idxs, ks))
            t_end = time.perf_counter()
            rms = 1e4 * float(np.sqrt(np.mean((np.asarray(model_vols) - quoted) ** 2)))
            return (t_end - t_f0, t_end - t_s0, worst, rms, float(np.mean(its)))

        def run_p2():
            t_f0 = time.perf_counter()
            rho, vol = exp_clock_volatility(model, dates, M, seed=0)
            t_s0 = time.perf_counter()
            worst, its, model_vols = 0.0, [], []
            for n, calls, _, it, _ in exp_clock_algorithm(grid, mk, rho, vol, pi):
                worst = max(worst, float(abs(calls - C[n])[1:-1].max()))
                its.append(it)
                if n in quote_nodes:
                    mat, ks, idxs = quote_nodes[n]
                    model_vols.extend(ec.implied_volatility(calls[i], s, mat) for i, s in zip(idxs, ks))
            t_end = time.perf_counter()
            rms = 1e4 * float(np.sqrt(np.mean((np.asarray(model_vols) - quoted) ** 2)))
            return (t_end - t_f0, t_end - t_s0, worst, rms, float(np.mean(its)))

        for label, fn in (
            ("P1 algorithm", lambda: run_p1(ec.algorithm)),
            ("P1 fast version", lambda: run_p1(ec.fast_version)),
            ("P2 exp-clock", run_p2),
        ):
            fn()  # warm-up
            res = [fn() for _ in range(3)]
            print(f"{model:10s} | {label:16s} | {median(r[0] for r in res):14.2f} | {median(r[1] for r in res):9.2f} | "
                  f"{max(r[2] for r in res):9.1e} | {res[0][3]:7.3f} bp | {res[0][4]:7.1f}", flush=True)


if __name__ == "__main__":
    main()
