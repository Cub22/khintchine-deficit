#!/usr/bin/env python3
"""Numerics for 'On the dimension-dependent L^p--L^4 Khintchine constant'."""

import numpy as np
from scipy.special import gamma as Gamma, comb
from scipy.optimize import minimize
from itertools import product


# ---------- Gaussian moments ----------

def gamma_p(p):
    # (E|G|^p)^{1/p}, G standard normal
    return (2**(p/2) * Gamma((p+1)/2) / np.sqrt(np.pi))**(1/p)

def mu_p(p):
    return 2**(p/2) * Gamma((p+1)/2) / np.sqrt(np.pi)


# ---------- exact Rademacher moments ----------

def flat_moment(n, q):
    """E|S_n / sqrt(n)|^q via binomial sum."""
    val = 0.0
    for k in range(n + 1):
        s = (2*k - n) / np.sqrt(n)
        val += comb(n, k, exact=True) / 2**n * abs(s)**q
    return val

def flat_ratio(n, p):
    return flat_moment(n, p)**(1/p) / flat_moment(n, 4)**0.25


# ---------- F_n ----------

def Fn(x, n, p):
    """(E|x + S_n|^p)^{1/p} / (E(x + S_n)^4)^{1/4}"""
    mp, m4 = 0.0, 0.0
    for k in range(n + 1):
        s = 2*k - n
        prob = comb(n, k, exact=True) / 2**n
        mp += prob * abs(x + s)**p
        m4 += prob * (x + s)**4
    return mp**(1/p) / m4**0.25


# ---------- Hessian of log F_n at x=1 ----------

def hessian(n, p):
    N = n + 1
    vals = np.array([2*k - n + 1 for k in range(n + 1)], dtype=float)
    probs = np.array([comb(n, k, exact=True) / 2**n for k in range(n + 1)])

    Tp   = np.sum(probs * np.abs(vals)**p)
    Tpm2 = np.sum(probs * np.abs(vals)**(p - 2))
    Tsgn = np.sum(probs * vals * np.abs(vals)**(p - 2))
    T4   = np.sum(probs * vals**4)
    T3   = np.sum(probs * vals**3)

    h, hp, hpp = Tp, p * Tsgn, p * (p - 1) * Tpm2
    g, gp, gpp = T4, 4 * T3, 12 * N

    d2 = hpp/(p*h) - hp**2/(p*h**2) - gpp/(4*g) + gp**2/(4*g**2)
    pred = -2*(p - 4) / (3*N**2)
    return d2, pred


# ---------- C_{p,4,n} via Nelder--Mead on S^{n-1} ----------

def Cpn_optimize(n, p, restarts=30):
    signs = np.array(list(product([-1, 1], repeat=n)), dtype=float)

    def neg_ratio(a_raw):
        a = a_raw / np.linalg.norm(a_raw)
        S = signs @ a
        return -(np.mean(np.abs(S)**p)**(1/p)) / (np.mean(S**4)**0.25)

    best = 0.0
    for t in range(restarts):
        if t == 0:
            a0 = np.ones(n) / np.sqrt(n)
        else:
            a0 = np.random.randn(n)
            a0 /= np.linalg.norm(a0)
        res = minimize(neg_ratio, a0, method='Nelder-Mead',
                       options={'maxiter': 5000, 'xatol': 1e-12, 'fatol': 1e-14})
        best = max(best, -res.fun)
    return best


# ---------- G_n(c/sqrt(n)) for cancellation (Prop. 4.1) ----------

def Gn_shifted(c, n, p):
    y = c / np.sqrt(n)
    mp, m4 = 0.0, 0.0
    for k in range(n + 1):
        xval = (2*k - n) / np.sqrt(n)
        prob = comb(n, k, exact=True) / 2**n
        mp += prob * abs(y + xval)**p
        m4 += prob * (y + xval)**4
    return mp**(1/p) / m4**0.25


# =====================================================================

if __name__ == '__main__':

    gp4 = gamma_p(4)
    P_LIST = [5, 6, 8, 10, 12]

    # --- Table 1: rescaled deficit ---
    print("=" * 70)
    print("TABLE 1  –  delta_{p,n} = n * (gamma_p/gamma_4 - C_{p,4,n})")
    print("=" * 70)
    ns_tab1 = [10, 50, 100, 500, 1000]
    hdr = f"{'p':>3}" + "".join(f"{'n='+str(n):>10}" for n in ns_tab1) + f"{'L_p':>10}"
    print(hdr)
    print("-" * len(hdr))
    for p in [5, 6, 8]:
        gp  = gamma_p(p)
        Cp4 = gp / gp4
        Lp  = (p - 4) * gp / (12 * gp4)
        row = f"{p:>3}"
        for n in ns_tab1:
            delta = n * (Cp4 - flat_ratio(n, p))
            row += f"{delta:>10.4f}"
        row += f"{Lp:>10.4f}"
        print(row)

    # Richardson extrapolation
    print("\nRichardson (2*delta_1000 - delta_500):")
    for p in [5, 6, 8]:
        gp  = gamma_p(p)
        Cp4 = gp / gp4
        Lp  = (p - 4) * gp / (12 * gp4)
        d500  = 500  * (Cp4 - flat_ratio(500, p))
        d1000 = 1000 * (Cp4 - flat_ratio(1000, p))
        print(f"  p={p}: extrap = {2*d1000 - d500:.6f},  predicted = {Lp:.6f}")

    # --- Table 2: Hessian ---
    print("\n" + "=" * 70)
    print("TABLE 2  –  (log F_n)''(1):  computed (C) vs predicted (P)")
    print("=" * 70)
    ns_tab2 = [2, 5, 10, 20, 50]
    hdr = f"{'p':>3}"
    for n in ns_tab2:
        hdr += f"{'C(n='+str(n)+')':>11}{'P':>8}"
    print(hdr)
    print("-" * len(hdr))
    for p in [5, 6, 8]:
        row = f"{p:>3}"
        for n in ns_tab2:
            c, pr = hessian(n, p)
            row += f"{c:>11.5f}{pr:>8.5f}"
        print(row)

    # --- Conjecture 1.3: flat vector is global maximiser ---
    print("\n" + "=" * 70)
    print("CONJECTURE 1.3  –  C_{p,4,n} vs flat-vector ratio")
    print("(enumeration + Nelder-Mead, n <= 10)")
    print("=" * 70)
    for p in [5, 6, 8]:
        gp  = gamma_p(p)
        Cp4 = gp / gp4
        print(f"\np = {p},  gamma_p/gamma_4 = {Cp4:.8f}")
        for n in [3, 5, 8, 10]:
            Cpn = Cpn_optimize(n, p)
            fr  = flat_ratio(n, p)
            print(f"  n={n:2d}:  C_pn = {Cpn:.10f}  flat = {fr:.10f}  gap = {Cpn - fr:.2e}")

    # --- Conjecture: F_n maximised at x=1 (grid) ---
    print("\n" + "=" * 70)
    print("sup_{x>=1} F_n(x) = F_n(1)?   (grid search)")
    print("=" * 70)
    for p in [5, 6, 8]:
        print(f"\np = {p}:")
        for n in [5, 10, 20, 50]:
            xs = np.linspace(1.0, max(5*n, 50), 100_000)
            Fs = np.array([Fn(x, n, p) for x in xs])
            ix = np.argmax(Fs)
            F1 = Fn(1.0, n, p)
            print(f"  n={n:3d}:  F(1) = {F1:.10f},  max = {Fs[ix]:.10f}  "
                  f"at x = {xs[ix]:.3f},  gap = {Fs[ix] - F1:.2e}")

    # --- Prop. 4.1 cancellation ---
    print("\n" + "=" * 70)
    print("CANCELLATION (Prop. 4.1)  –  n*(gamma_p/gamma_4 - G_n(c/sqrt(n)))")
    print("=" * 70)
    for p in [5, 6, 8]:
        gp  = gamma_p(p)
        R0  = gp / gp4
        Lp  = (p - 4) * gp / (12 * gp4)
        print(f"\np = {p},  L_p = {Lp:.6f}")
        for n in [50, 200]:
            print(f"  n = {n}:")
            for c in [1.0, 2.0, 3.0, 5.0]:
                nd = n * (R0 - Gn_shifted(c, n, p))
                print(f"    c = {c:.1f}:  n*deficit = {nd:.6f}  (diff = {nd - Lp:+.6f})")
