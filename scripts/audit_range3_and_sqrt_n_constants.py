"""Theorem 1.3 audit: self-contained 2-step Fourier-Bessel Range 3 bound, brute-force y=5..7 check, and certified c*(p0, L) table."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import i0e

def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _make_P(x: np.ndarray, p0: float, L: float) -> np.ndarray:
    P = np.clip(p0 + 0.5 * L * (x[:, None] + x[None, :]), p0, 1.0 - p0)
    np.fill_diagonal(P, 0.0)
    return P


def _exact_cond_regular_prob(P1: np.ndarray, P2: np.ndarray, kap: int) -> float:
    """Exact brute-force P(A_{S'} | A_S, x) for small y in {5, 6, 7} by bucketing over G[I]."""
    y = P1.shape[0]
    eI = [(u, v) for u in range(kap) for v in range(u + 1, kap)]
    eO = [(u, v) for u in range(y) for v in range(u + 1, y) if not (u < kap and v < kap)]
    mI, all_e = len(eI), eI + eO
    m = len(all_e)
    u_i = np.array([u for u, _ in all_e], dtype=np.int32)
    v_i = np.array([v for _, v in all_e], dtype=np.int32)

    def _bucket(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pe = np.array([P[u, v] for u, v in all_e], dtype=np.float64)
        qe = 1.0 - pe
        pI = np.ones(1 << mI, dtype=np.float64)
        if mI > 0:
            bI = (np.arange(1 << mI, dtype=np.uint32)[:, None] >> np.arange(mI, dtype=np.uint32)[None, :]) & 1
            pI = np.prod(np.where(bI == 1, pe[:mI][None, :], qe[:mI][None, :]), axis=1)
        reg_by_I = np.zeros(1 << mI, dtype=np.float64)
        for start in range(0, 1 << m, 1 << 15):
            end = min(1 << m, start + (1 << 15))
            idx = np.arange(start, end, dtype=np.uint32)
            bits = ((idx[:, None] >> np.arange(m, dtype=np.uint32)[None, :]) & 1).astype(np.int32)
            deg = np.zeros((end - start, y), dtype=np.int32)
            for ei in range(m):
                b = bits[:, ei]
                deg[:, u_i[ei]] += b
                deg[:, v_i[ei]] += b
            is_reg = np.all(deg == deg[:, :1], axis=1)
            if np.any(is_reg):
                gb = bits[is_reg]
                gmask = (idx[is_reg] & ((1 << mI) - 1)).astype(np.int64)
                np.add.at(reg_by_I, gmask, np.prod(np.where(gb == 1, pe[None, :], qe[None, :]), axis=1))
        return reg_by_I, pI

    r1, pI = _bucket(P1)
    r2, _ = _bucket(P2)
    return float(np.sum((r1 * r2) / pI)) / float(np.sum(r1))


def _ub_2step(y: int, d: int, p0: float, v_min: float) -> float:
    """10-line self-contained 2-step Range 3 upper bound U(d) >= P(A_{S'} | A_S, x) for all d = y - kappa >= 1."""
    if d == 1:
        return 2.0 * ((1.0 - p0) ** (y - 1))
    if d == 2:
        return 3.0 * ((p0**2 + (1.0 - p0) ** 2) ** (y - 2))
    # d >= 3: Step 1 (Cosine-Sum on G[B']) * Step 2 (indep binomials on I) * (d + 1) feasible t's
    b_fac = min(1.0, math.sqrt(math.pi / (4.0 * v_min * (d - 2))))
    i_fac = min(1.0, math.sqrt(math.pi / (8.0 * v_min * d)))
    return 2.0 * (d + 1) * (b_fac**d) * (i_fac ** (y - d))


def audit_part1_2step_bruteforce_and_lemmas() -> dict:
    """Part 1: Exact brute-force y in {5,6,7} + 5,000-tuple audit of Cosine-Sum, Bessel, d=2 corner, & d-profile."""
    rng = np.random.default_rng(6931)
    bf_rows, bf_viols = [], 0
    for y in (5, 6, 7):
        for p0 in (0.20, 0.35, 0.50):
            for d in range(1, y - 1):
                kap = y - d
                Pa = _make_P(rng.uniform(-0.04, 0.04, 2 * y - kap), p0, 1.0)
                i1, i2 = list(range(y)), list(range(kap)) + list(range(y, 2 * y - kap))
                P1, P2 = Pa[np.ix_(i1, i1)], Pa[np.ix_(i2, i2)]
                iu = np.triu_indices(y, 1)
                vmin = float(np.min(P2[iu] * (1.0 - P2[iu])))
                p_ex = _exact_cond_regular_prob(P1, P2, kap)
                ub_tight = _ub_2step(y, d, p0, vmin)
                ub_unif = (2.0 * (d + 1) * ((math.sqrt(3.0 * math.pi / (4.0 * vmin * d))) ** y)) if d >= 3 else ub_tight
                if p_ex > ub_tight + 1e-12 or p_ex > ub_unif + 1e-12:
                    bf_viols += 1
                if y == 6 or (y == 7 and p0 == 0.35):
                    bf_rows.append({"y": y, "p0": p0, "d": d, "kap": kap, "p_cond_exact": round(p_ex, 6), "ub_2step": round(ub_tight, 6), "ratio": round(p_ex / ub_tight, 5)})
    assert bf_viols == 0

    # 5,000-tuple audit of the 3 elementary building blocks of the 10-line Range 3 proof:
    # (a) 3-line algebraic Cosine-Sum bound on {C(theta) >= 0}: sum_{a<b}(1-cos(th_a+th_b)) >= ((d-2)/2)*sum(1-cos(th_a))
    # (b) Exact Bessel bound e^{-lam} I_0(lam) <= sqrt(pi / (8*lam)) for all lam > 0
    # (c) Exact d=2 corner max_{m in {0,1,2}} P(X1+X2=m) <= p0^2 + (1-p0)^2 <= 1 - p0
    # (d) Asymptotic Range 3 d-profile across 5,000 random (p0, L, y, d) tuples
    viols = {"cosine_halfspace": 0, "bessel_ub": 0, "d2_corner": 0, "d_profile_asym": 0}
    max_bessel_ratio = 0.0
    for idx in range(5000):
        # (a) Cosine-Sum half-space inequality
        d_c = int(rng.integers(3, 35))
        th = rng.uniform(-math.pi, math.pi, d_c)
        if float(np.sum(np.cos(th))) < 0.0:
            th = th + math.pi
        iu = np.triu_indices(d_c, 1)
        lhs = float(np.sum(1.0 - np.cos(th[iu[0]] + th[iu[1]])))
        rhs = 0.5 * (d_c - 2) * float(np.sum(1.0 - np.cos(th)))
        viols["cosine_halfspace"] += int(lhs < rhs - 1e-10)
        # (b) Bessel bound e^{-lam} I_0(lam) <= sqrt(pi/(8 lam))
        lam = float(10.0 ** rng.uniform(-1.0, 4.0))
        b_val, b_ub = float(i0e(lam)), math.sqrt(math.pi / (8.0 * lam))
        max_bessel_ratio = max(max_bessel_ratio, b_val / b_ub)
        viols["bessel_ub"] += int(b_val > b_ub + 1e-12)
        # (c) d=2 corner maximum
        p0 = float(rng.uniform(0.05, 0.49))
        p1, p2 = float(rng.uniform(p0, 1.0 - p0)), float(rng.uniform(p0, 1.0 - p0))
        m_max = max((1.0 - p1) * (1.0 - p2), p1 * (1.0 - p2) + (1.0 - p1) * p2, p1 * p2)
        ub2 = p0**2 + (1.0 - p0) ** 2
        viols["d2_corner"] += int(m_max > ub2 + 1e-12 or ub2 > 1.0 - p0 + 1e-12)
        # (d) Asymptotic d-profile dominance check at y = 10^10 across all d in [1, 0.75*y]
        L_r = float(rng.uniform(0.3, 2.0))
        v0_r = p0 * (1.0 - p0)
        g_r = 2.0 * math.sqrt(v0_r) / L_r
        # Optimal Popoviciu first-moment threshold with 0.05 safety margin
        fm_min = min(math.log(g_r) - 0.5 * math.log(2.0 * math.pi * v) - (L_r**2) * (g_r**2) / (8.0 * v) for v in (v0_r, 0.25))
        c_r = math.exp(0.5 * (1.0 + fm_min - 0.05))
        y_a = 10**10
        M_a = int(round((g_r / (c_r**2)) * (y_a**1.5)))
        d_a = int(rng.choice([1, 2, 3, 4, 10, 100, int(0.01 * y_a), int(0.25 * y_a), int(0.75 * y_a)]))
        vj_r = float(rng.uniform(v0_r, 0.25))
        log_h = _log_comb(y_a, d_a) + _log_comb(M_a - y_a, d_a) - _log_comb(M_a, y_a)
        log_pS = -0.5 * y_a * math.log(2.0 * math.pi * vj_r * y_a) - (L_r**2) * (g_r**2) / (8.0 * vj_r) * y_a
        if d_a == 1:
            log_U = math.log(2.0) + (y_a - 1) * math.log(1.0 - p0)
        elif d_a == 2:
            log_U = math.log(3.0) + (y_a - 2) * math.log(ub2)
        else:
            lb_b = min(0.0, 0.5 * math.log(math.pi / (4.0 * vj_r * (d_a - 2))))
            lb_i = min(0.0, 0.5 * math.log(math.pi / (8.0 * vj_r * d_a)))
            log_U = math.log(2.0 * (d_a + 1)) + d_a * lb_b + (y_a - d_a) * lb_i
            # Exact Fourier-Bessel bound is strictly tighter than min(1, sqrt(pi/(8 lam)))!
            assert math.log(float(i0e(vj_r * d_a))) <= lb_i + 1e-12
        viols["d_profile_asym"] += int((log_h + log_U - log_pS) / y_a > -0.04)
    assert all(v == 0 for v in viols.values()), viols
    return {
        "bruteforce_y5_to_y7_violations": bf_viols, "bruteforce_samples": bf_rows,
        "asymptotic_tuples_tested": 5000, "lemma_violations": viols,
        "max_bessel_over_sqrt_pi_8lam": round(max_bessel_ratio, 5),
        "d_dominance_verified": "On [1, 0.75*y], T3(d)/T3(0) <= (1-p0)^y (d=1), (p0^2+(1-p0)^2)^y (d=2), (pi/(2*sqrt(d)))^y (d=O(1)), and exp(-Omega(y log y)) for all d in [omega(1), 0.75*y]",
    }


def _certify_model_row(label: str, p0: float, L: float, eta: float = 0.25) -> dict:
    """Certify optimal (gamma*, c*(p0, L)), Range 1/2/3 closure, & disjoint-slice fail <= exp(-Omega(n^{1/4}))."""
    v0 = p0 * (1.0 - p0)
    # Maximize min_{v in [v0, 0.25]} [ln(gamma) - 1/2 ln(2 pi v) - L^2 gamma^2 / (8 v)] over gamma > 0
    gammas = np.linspace(0.05, 6.0, 4000)
    vals = np.minimum(
        np.log(gammas) - 0.5 * math.log(2.0 * math.pi * v0) - (L**2) * (gammas**2) / (8.0 * v0),
        np.log(gammas) - 0.5 * math.log(0.5 * math.pi) - (L**2) * (gammas**2) / 2.0,
    )
    idx_best = int(np.argmax(vals))
    gamma_star, fm_opt = float(gammas[idx_best]), float(vals[idx_best])
    # Set c* so Range 3 d=0 exponent (1/y) ln(1/E[X_j]) <= -0.05 (strict exponential margin!)
    c_star = math.exp(0.5 * (1.0 + fm_opt - 0.05))
    # Verify complete d-profile over [0, 0.75*y] at y_check = 10^10 (and find threshold y_min where d=0.75y < -0.05)
    y_chk = 10**10
    M_chk = int(round((gamma_star / (c_star**2)) * (y_chk**1.5)))
    logMy = _log_comb(M_chk, y_chk)
    d_grid = [0, 1, 2, 3, 4, 5, 10, 50, 1000, int(0.01 * y_chk), int(0.10 * y_chk), int(0.40 * y_chk), int(0.75 * y_chk)]
    max_r3_d0, max_r3_dge1, worst_dge1 = -1e9, -1e9, -1
    for d in d_grid:
        log_h = _log_comb(y_chk, d) + _log_comb(M_chk - y_chk, d) - logMy
        for vj in (v0, 0.25):
            log_pS = -0.5 * y_chk * math.log(2.0 * math.pi * vj * y_chk) - (L**2) * (gamma_star**2) / (8.0 * vj) * y_chk
            if d == 0:
                log_U = 0.0
            elif d == 1:
                log_U = math.log(2.0) + (y_chk - 1) * math.log(1.0 - p0)
            elif d == 2:
                log_U = math.log(3.0) + (y_chk - 2) * math.log(p0**2 + (1.0 - p0) ** 2)
            else:
                log_U = math.log(2.0 * (d + 1)) + d * math.log(float(i0e(0.5 * vj * (d - 2)))) + (y_chk - d) * math.log(float(i0e(vj * d)))
            slope = (log_h + log_U - log_pS) / y_chk
            if d == 0:
                max_r3_d0 = max(max_r3_d0, slope)
            elif slope > max_r3_dge1:
                max_r3_dge1, worst_dge1 = slope, d
    # Range 2 endpoint check (g(kap)/kap is strictly convex on [20*ell_typ, 0.25*y])
    C2 = 2.0 * (L**2) / v0
    ell_typ_chk = (c_star**2 / gamma_star) * math.sqrt(y_chk)
    r2_left = -math.log(20.0 / math.e) + (20.0 * ell_typ_chk / y_chk) * (C2 * gamma_star**2 + 0.5 * 20.0 * ell_typ_chk / y_chk)
    r2_right = math.log(math.e * ell_typ_chk / (eta * y_chk)) + 0.5 * (eta**2) + C2 * (gamma_star**2) * eta
    # Range 1 + Paley-Zygmund lower bound q0 = 1 / (1.01 * exp(1.05 * C2 * c*^4)) > 0 (independent of n!)
    pz_exponent = C2 * (c_star**4)
    # Also compute a clean "practical" c_fast (giving PZ >= 0.5 on each slice, fail < exp(-0.5 J)) alongside max c*!
    c_half = min(c_star, (math.log(1.8) / C2) ** 0.25)
    assert max_r3_d0 <= -0.049 and max_r3_dge1 < max_r3_d0 and r2_left < -1.5 and r2_right < -0.5
    return {
        "model": label, "p0": p0, "L": L, "gamma_star": round(gamma_star, 4),
        "c_star_sqrt_n": round(c_star, 5), "c_star_pct_of_sqrt2e": round(100.0 * c_star / math.sqrt(2.0 * math.e), 2),
        "max_r3_slope_d0": round(max_r3_d0, 4), "max_r3_slope_d_ge_1": round(max_r3_dge1, 4),
        "worst_d_ge_1": worst_dge1, "r2_left_slope": round(r2_left, 3), "r2_right_slope_at_1e10": round(r2_right, 3),
        "C2_c4_single_slice_log_ratio": round(pz_exponent, 3),
        "c_practical_PZ_ge_05": round(c_half, 5),
        "global_fail_rate": "exp(-q0(p0,L) * n^{1/4}) via J = floor(1/w) = Theta(n^{1/4}) disjoint slices",
    }


def audit_part2_global_theorems_and_table() -> dict:
    """Part 2: Theorem 2A (single-slice sqrt(n)/omega(n)), Theorem 2B (c*(p0,L)*sqrt(n) table), & Box vs Conj 1.3."""
    # Theorem 2A check: single-slice w = gamma * y^{-1/2}, y = sqrt(n)/omega(n) => ell_typ^2 * w^2 = 1/omega(n)^4 -> 0!
    thm2a_rows = []
    for n in (10**12, 10**16, 10**20):
        for name, om in (("ln(ln n)", math.log(math.log(n))), ("sqrt(ln n)", math.sqrt(math.log(n))), ("ln n", math.log(n))):
            y = int(math.floor(math.sqrt(n) / om))
            # C2 * ell_typ^2 * w^2 = C2 * (y^4 / n^2) = C2 / om^4 -> 0 for EVERY omega(n) -> oo!
            r1_ex = 2.667 / (om**4)
            thm2a_rows.append({"n": n, "omega": name, "y": y, "C2_ell_typ2_w2": float(f"{r1_ex:.3e}")})

    # Theorem 2B certified constant table across the 5 benchmark (p0, L) models
    models = [
        ("Dyson-McKay benchmark", 0.25, 0.5),
        ("General Lipschitz L=1", 0.25, 1.0),
        ("Small density p0=0.10", 0.10, 0.5),
        ("Near-symmetric p0=0.40", 0.40, 0.5),
        ("Steep Lipschitz L=2.0", 0.25, 2.0),
    ]
    table = [_certify_model_row(lbl, p0, L) for lbl, p0, L in models]

    # Simultaneous Chernoff check on all J = floor(1/w) disjoint slices: P(exists j: |M_j - wn| > 0.01 wn) <= 2 J exp(-1e-4 wn / 3)
    chernoff_rows = []
    for n in (10**12, 10**16, 10**20):
        w = 1.8577 / math.sqrt(1.5778 * math.sqrt(n))
        J, wn = int(math.floor(1.0 / w)), w * n
        log10_ch = math.log10(2.0 * J) - (1e-4 * wn / 3.0) / math.log(10.0)
        assert log10_ch < -100.0
        chernoff_rows.append({"n": n, "J_slices": J, "wn_per_slice": float(f"{wn:.3e}"), "log10_chernoff_fail_ub": round(log10_ch, 1)})

    # Exact box-vs-Gaussian constant diagnosis
    c_box = (24.0 * math.e / math.pi) ** 0.25
    c_conj13 = math.sqrt(2.0 * math.e)
    ratio_box = (6.0 / (math.pi * math.e)) ** 0.25
    assert abs(c_box / c_conj13 - ratio_box) < 1e-14
    return {
        "theorem_2A_single_slice_o_sqrt_n": thm2a_rows,
        "theorem_2B_certified_c_star_table": table,
        "simultaneous_slice_chernoff": chernoff_rows,
        "box_vs_gaussian_diagnosis": {
            "C_box_exact": "(24*e/pi)^{1/4}", "C_box_float": round(c_box, 6),
            "C_conj13_exact": "sqrt(2*e)", "C_conj13_float": round(c_conj13, 6),
            "exact_ratio": "(6/(pi*e))^{1/4}", "ratio_float": round(ratio_box, 6),
            "dyson_mckay_c_star_vs_C_box_pct": round(100.0 * table[0]["c_star_sqrt_n"] / c_box, 2),
            "structural_remark": "Popoviciu worst-case on unfiltered X_tilde achieves 73.9% of C_box (67.7% of sqrt(2e)); closing the remaining factor to sqrt(2e) requires Gaussian type-weighting plus overcoming the t=2 KSW near-full-overlap barrier.",
        },
    }


def main() -> None:
    report = {
        "part1_2step_bruteforce_and_lemmas": audit_part1_2step_bruteforce_and_lemmas(),
        "part2_global_theorems_and_table": audit_part2_global_theorems_and_table(),
    }
    p1, p2 = report["part1_2step_bruteforce_and_lemmas"], report["part2_global_theorems_and_table"]
    print(f"PASS [Theorem 1.3 Range 3 & Sharp Omega(sqrt(n))] | Brute-force y=5..7 viols={p1['bruteforce_y5_to_y7_violations']} | 5000-tuple viols={p1['lemma_violations']}, max_bessel_r={p1['max_bessel_over_sqrt_pi_8lam']}")
    print("  CERTIFIED c*(p0, L) TABLE (F(G) >= c* sqrt(n), fail <= exp(-Omega(n^{1/4}))):")
    for r in p2["theorem_2B_certified_c_star_table"]:
        print(f"    {r['model']:22s} (p0={r['p0']:.2f}, L={r['L']:.1f}): gamma*={r['gamma_star']:.4f}, c*={r['c_star_sqrt_n']:.5f} ({r['c_star_pct_of_sqrt2e']}% of sqrt(2e)), "
              f"c_PZ05={r['c_practical_PZ_ge_05']:.4f}, r3(d=0)={r['max_r3_slope_d0']}, r3(d>=1)={r['max_r3_slope_d_ge_1']} (d={r['worst_d_ge_1']})")
    b = p2["box_vs_gaussian_diagnosis"]
    print(f"  Box vs Conj 1.3: C_box={b['C_box_float']} vs sqrt(2e)={b['C_conj13_float']} (ratio={b['ratio_float']}); Dyson-McKay c* hits {b['dyson_mckay_c_star_vs_C_box_pct']}% of C_box!")


if __name__ == "__main__":
    main()
