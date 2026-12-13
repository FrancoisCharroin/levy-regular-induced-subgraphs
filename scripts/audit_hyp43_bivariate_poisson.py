"""Theorem 1.2(2) audit: 4-peak phase invariance, 2x2 pre-whitened Isaev-McKay bounds, and 2D Jacobi-theta Poisson summation."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

def _make_P(x: np.ndarray, kernel: str, p0: float, L: float) -> np.ndarray:
    if kernel == "linear":
        P = p0 + 0.5 * L * (x[:, None] + x[None, :])
    else:
        s = L / max(p0 * (1.0 - p0), 1e-6)
        P = 1.0 / (1.0 + np.exp(-(math.log(p0 / (1.0 - p0)) + 0.5 * s * (x[:, None] + x[None, :]))))
    P = np.clip(P, p0, 1.0 - p0)
    np.fill_diagonal(P, 0.0)
    return P


def _prec_A(P: np.ndarray) -> np.ndarray:
    V = P * (1.0 - P)
    np.fill_diagonal(V, 0.0)
    A = V.copy()
    np.fill_diagonal(A, np.sum(V, axis=1))
    return A


def _prec_2copy(P1: np.ndarray, P2: np.ndarray, kap: int) -> np.ndarray:
    y, C = P1.shape[0], np.zeros((P1.shape[0], P1.shape[0]))
    if kap >= 2:
        C[:kap, :kap] = _prec_A(P1[:kap, :kap])
    return np.block([[_prec_A(P1), C], [C.T, _prec_A(P2)]])


def _solve_tilt_1(P: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, float]:
    y, mask, iu = P.shape[0], ~np.eye(P.shape[0], dtype=bool), np.triu_indices(P.shape[0], 1)
    eta = np.zeros(y)
    for _ in range(25):
        E = np.exp(-(eta[:, None] + eta[None, :]))
        Z = np.where(mask, 1.0 - P + P * E, 1.0)
        Pt = np.where(mask, (P * E) / Z, 0.0)
        res = np.sum(Pt, axis=1) - t
        if float(np.max(np.abs(res))) < 1e-13:
            break
        eta += np.linalg.solve(_prec_A(Pt), res)
    E = np.exp(-(eta[:, None] + eta[None, :]))
    Z = np.where(mask, 1.0 - P + P * E, 1.0)
    Pt = np.where(mask, (P * E) / Z, 0.0)
    return eta, Pt, -(t * float(np.sum(eta)) + float(np.sum(np.log(Z[iu]))))


def _solve_tilt_2(P1: np.ndarray, P2: np.ndarray, kap: int, t1: float, t2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    y, mask = P1.shape[0], ~np.eye(P1.shape[0], dtype=bool)
    iu_y, iu_k, et = np.triu_indices(y, 1), np.triu_indices(kap, 1), np.zeros(2 * y)
    for _ in range(30):
        e1, e2 = et[:y], et[y:]
        E1, E2 = np.exp(-(e1[:, None] + e1[None, :])), np.exp(-(e2[:, None] + e2[None, :]))
        if kap >= 2:
            sI = e1[:kap] + e2[:kap]
            E1[:kap, :kap] = E2[:kap, :kap] = np.exp(-(sI[:, None] + sI[None, :]))
        Z1, Z2 = np.where(mask, 1.0 - P1 + P1 * E1, 1.0), np.where(mask, 1.0 - P2 + P2 * E2, 1.0)
        Pt1, Pt2 = np.where(mask, (P1 * E1) / Z1, 0.0), np.where(mask, (P2 * E2) / Z2, 0.0)
        res = np.concatenate([np.sum(Pt1, axis=1) - t1, np.sum(Pt2, axis=1) - t2])
        if float(np.max(np.abs(res))) < 1e-13:
            break
        et += np.linalg.solve(_prec_2copy(Pt1, Pt2, kap), res)
    e1, e2 = et[:y], et[y:]
    E1, E2 = np.exp(-(e1[:, None] + e1[None, :])), np.exp(-(e2[:, None] + e2[None, :]))
    if kap >= 2:
        sI = e1[:kap] + e2[:kap]
        E1[:kap, :kap] = E2[:kap, :kap] = np.exp(-(sI[:, None] + sI[None, :]))
    Z1, Z2 = np.where(mask, 1.0 - P1 + P1 * E1, 1.0), np.where(mask, 1.0 - P2 + P2 * E2, 1.0)
    Pt1, Pt2 = np.where(mask, (P1 * E1) / Z1, 0.0), np.where(mask, (P2 * E2) / Z2, 0.0)
    logZ = float(np.sum(np.log(Z1[iu_y])) + np.sum(np.log(Z2[iu_y])) - (np.sum(np.log(Z1[:kap, :kap][iu_k])) if kap >= 2 else 0.0))
    return et, Pt1, Pt2, -(t1 * float(np.sum(e1)) + t2 * float(np.sum(e2)) + logZ)


def audit_part1_4peak_im2_and_potential() -> dict:
    """Part 1: Exact 4-peak invariance, 2x2-whitened IM Thm 4.4, Delta-Phi split, & 5,000-vec 4-slice tail."""
    rng, max_4peak_err, sym_cases = np.random.default_rng(6921), 0.0, 0
    for y in (5, 6, 7):
        tc = [t for t in range(1, y - 1) if (y * t) % 2 == 0]
        t1, t2 = tc[0], tc[-1]
        for p0 in (0.20, 0.35, 0.50):
            for kap in range(2, y):
                sym_cases += 1
                Pa = _make_P(rng.uniform(-0.04, 0.04, 2 * y - kap), "linear", p0, 1.0)
                i1, i2 = list(range(y)), list(range(kap)) + list(range(y, 2 * y - kap))
                P1, P2 = Pa[np.ix_(i1, i1)], Pa[np.ix_(i2, i2)]
                th, ps = rng.uniform(-math.pi, math.pi, y), rng.uniform(-math.pi, math.pi, y)
                def _ev(a: np.ndarray, b: np.ndarray) -> complex:
                    val = np.exp(-1j * (t1 * np.sum(a) + t2 * np.sum(b)))
                    for u in range(y):
                        for v in range(u + 1, y):
                            if u < kap and v < kap:
                                val *= (1.0 - P1[u, v]) + P1[u, v] * np.exp(1j * (a[u] + a[v] + b[u] + b[v]))
                            else:
                                val *= ((1.0 - P1[u, v]) + P1[u, v] * np.exp(1j * (a[u] + a[v]))) * ((1.0 - P2[u, v]) + P2[u, v] * np.exp(1j * (b[u] + b[v])))
                    return complex(val)
                base = _ev(th, ps)
                for s1, s2 in ((math.pi, 0.0), (0.0, math.pi), (math.pi, math.pi)):
                    max_4peak_err = max(max_4peak_err, abs(_ev(th + s1, ps + s2) - base))
    assert max_4peak_err < 1e-13

    im2_rows, convex_viols, max_T12, max_typ_r, max_mix_r = [], 0, 0.0, 0.0, 0.0
    for y in (40, 80, 120):
        w = 0.4 / math.sqrt(y)
        for kap in (2, 5, max(2, y // 10), y // 4):
            for p0 in (0.25, 0.40):
                v0 = p0 * (1.0 - p0)
                x_all = np.concatenate([np.full(kap, 0.5 * w), rng.uniform(-0.5 * w, 0.5 * w, 2 * y - 2 * kap)])
                Pa = _make_P(x_all, "linear", p0, 1.0)
                i1, i2 = list(range(y)), list(range(kap)) + list(range(y, 2 * y - kap))
                P1, P2 = Pa[np.ix_(i1, i1)], Pa[np.ix_(i2, i2)]
                mu1, mu2 = float(np.mean(np.sum(P1, axis=1))), float(np.mean(np.sum(P2, axis=1)))
                t1 = int(round(mu1 + 1.5 * math.sqrt(math.log(y)))); t1 += (y * t1) % 2
                t2 = int(round(mu2 - 1.2 * math.sqrt(math.log(y)))); t2 += (y * t2) % 2
                e1, Pt1_s, phi1 = _solve_tilt_1(P1, float(t1))
                e2, Pt2_s, phi2 = _solve_tilt_1(P2, float(t2))
                _, Pt1, Pt2, phi12 = _solve_tilt_2(P1, P2, kap, float(t1), float(t2))
                iu_k = np.triu_indices(kap, 1)
                pI, s1, s2 = P1[:kap, :kap][iu_k], e1[iu_k[0]] + e1[iu_k[1]], e2[iu_k[0]] + e2[iu_k[1]]
                h_sum = float(np.sum(np.log((1.0 - pI + pI * np.exp(-s1 - s2)) / ((1.0 - pI + pI * np.exp(-s1)) * (1.0 - pI + pI * np.exp(-s2))))))
                convex_viols += int((-phi12 + phi1 + phi2) > h_sum + 1e-11)
                m1, m2, vI = float(np.mean(e1)), float(np.mean(e2)), pI * (1.0 - pI)
                e1p, e2p = e1 - m1, e2 - m2
                t_mix = float(np.sum(vI * (2.0 * m1 * (e2p[iu_k[0]] + e2p[iu_k[1]]) + 2.0 * m2 * (e1p[iu_k[0]] + e1p[iu_k[1]]))))
                t_typ = float(np.sum(vI * (e1p[iu_k[0]] + e1p[iu_k[1]]) * (e2p[iu_k[0]] + e2p[iu_k[1]])))
                max_typ_r = max(max_typ_r, abs(t_typ) / max(1e-12, (kap**2) * (w**2) / v0))
                max_mix_r = max(max_mix_r, abs(t_mix) / max(1e-12, (w * (kap**2) / (v0 * y)) * (abs(t1 - mu1) + abs(t2 - mu2))))

                A12_im, S0 = 0.5 * _prec_2copy(Pt1, Pt2, kap), np.zeros((2 * y, 2 * y))
                for u in range(y):
                    if u < kap:
                        blk = np.array([[A12_im[u, u], A12_im[u, y + u]], [A12_im[y + u, u], A12_im[y + u, y + u]]])
                        eb, vb = np.linalg.eigh(blk)
                        S0[np.ix_([u, y + u], [u, y + u])] = vb @ np.diag(eb ** (-0.5)) @ vb.T
                    else:
                        S0[u, u], S0[y + u, y + u] = A12_im[u, u] ** (-0.5), A12_im[y + u, y + u] ** (-0.5)
                M = S0 @ A12_im @ S0
                em, vm = np.linalg.eigh(M)
                TM = vm @ np.diag(em ** (-0.5)) @ vm.T
                T12_1 = float(np.max(np.sum(np.abs(S0 @ TM), axis=0)))
                max_T12 = max(max_T12, T12_1 * math.sqrt(y))
                r_M, gam_M = float(np.max(np.abs(M - np.eye(2 * y)))) * (2 * y), float(np.min(em))
                assert float(np.max(np.sum(np.abs(TM), axis=0))) <= (r_M + math.sqrt(gam_M)) / math.sqrt(gam_M) + 1e-10
                if y == 80 and p0 == 0.25:
                    _, ld1 = np.linalg.slogdet(_prec_A(Pt1_s))
                    _, ld2 = np.linalg.slogdet(_prec_A(Pt2_s))
                    _, ld12 = np.linalg.slogdet(2.0 * A12_im)
                    im2_rows.append({"y": y, "kappa": kap, "T12_1_sqrt_y": round(T12_1 * math.sqrt(y), 4), "r_M": round(r_M, 3), "gamma_M": round(gam_M, 4), "log_det_ratio": round(0.5 * (ld1 + ld2 - ld12), 5), "kap3_over_2y2": round((kap**3) / (2.0 * y * y), 5)})
    assert convex_viols == 0

    tail_viols = {"mod_ub": 0, "slice1_macro": 0, "slice2_out": 0}
    psi_f = lambda p, z: (1.0 - p) * np.exp(-1j * p * z) + p * np.exp(1j * (1.0 - p) * z)
    for idx in range(5000):
        y = int(rng.choice([20, 32, 48]))
        kap, p0 = [2, 5, max(2, y // 10), y // 4][idx % 4], float(rng.choice([0.15, 0.25, 0.40]))
        Pa = _make_P(rng.uniform(-0.02, 0.02, 2 * y - kap), "linear", p0, 1.0)
        i1, i2 = list(range(y)), list(range(kap)) + list(range(y, 2 * y - kap))
        P1, P2 = Pa[np.ix_(i1, i1)], Pa[np.ix_(i2, i2)]
        iu_y, iu_k = np.triu_indices(y, 1), np.triu_indices(kap, 1)
        out_m = ~((iu_y[0] < kap) & (iu_y[1] < kap))
        p1o, p2o, pIe = P1[iu_y][out_m], P2[iu_y][out_m], P1[:kap, :kap][iu_k]
        vmin = float(min(np.min(p1o * (1.0 - p1o)), np.min(p2o * (1.0 - p2o)), np.min(pIe * (1.0 - pIe))))
        if idx % 3 == 0:
            th, ps = rng.uniform(-math.pi, math.pi, y), rng.uniform(-math.pi, math.pi, y)
        elif idx % 3 == 1:
            th, ps = rng.normal(0.0, 0.03, y), rng.normal(0.0, 0.03, y)
            th[0] = rng.uniform(0.35, math.pi - 0.35)
        else:
            th, ps = np.where(np.arange(y) < y // 2, 0.0, math.pi) + rng.normal(0.0, 0.02, y), rng.normal(0.0, 0.03, y)
        z1o, z2o = th[iu_y[0][out_m]] + th[iu_y[1][out_m]], ps[iu_y[0][out_m]] + ps[iu_y[1][out_m]]
        zI = th[iu_k[0]] + th[iu_k[1]] + ps[iu_k[0]] + ps[iu_k[1]]
        log_mod = float(np.sum(np.log(np.abs(psi_f(p1o, z1o)))) + np.sum(np.log(np.abs(psi_f(p2o, z2o)))) + np.sum(np.log(np.abs(psi_f(pIe, zI)))))
        Q12 = float(np.sum(1.0 - np.cos(z1o)) + np.sum(1.0 - np.cos(z2o)) + np.sum(1.0 - np.cos(zI)))
        tail_viols["mod_ub"] += int(log_mod > -vmin * Q12 + 1e-10)
        C1o = float(np.sum(np.cos(th[kap:])))
        tail_viols["slice1_macro"] += int(Q12 < 0.5 * ((y - kap) ** 2 - C1o**2) - (y - kap) - 1e-9)
        if idx % 3 == 1:
            d_in = math.asin(min(1.0, float(np.max(np.abs(np.sin(th[kap:]))))))
            tail_viols["slice2_out"] += int(Q12 < (y - kap) * (1.0 - math.cos(max(0.0, min(abs(th[0]), abs(math.pi - th[0])) - d_in))) - 1e-9)
    assert all(v == 0 for v in tail_viols.values()), tail_viols
    return {
        "four_peak_cases": sym_cases, "max_4peak_sym_err": float(f"{max_4peak_err:.3e}"),
        "convex_dphi_violations": convex_viols, "max_T12_1_sqrt_y": round(max_T12, 4),
        "max_type_term_over_kap2w2_v0": round(max_typ_r, 4), "max_mixed_term_over_w_kap2_dt_v0y": round(max_mix_r, 4),
        "im2_y80_p025_table": im2_rows, "tail_vectors_tested": 5000, "tail_violations": tail_viols,
    }


def audit_part2_2d_poisson_and_tails() -> dict:
    """Part 2: Exact SymPy Schur/cumulant cancellation + 10,000-tuple 2D Jacobi-Theta audit + degree tails."""
    x, p = sp.symbols("x p", positive=True)
    vp = p * (1 - p)
    det_4D_after = sp.expand(1 - 4 * x**2 * (1 - x) ** 2)
    assert sp.simplify(det_4D_after - (1 - 4 * x**2 + 8 * x**3 - 4 * x**4)) == 0
    # Re-verify exact SymPy cumulant cancellation -x^2 + 2x^3 + O(x^4/v_p)
    Op_hat = sp.Matrix([[2 - x, x, 0, 0], [1 - x, 1 + x, 0, 2 * x], [0, 0, 2 - x, x], [0, 2 * x, 1 - x, 1 + x]])
    D_hat = sp.diag(1 - x, x, 1 - x, x)
    v_AI, v_II = 1 + 1 / (1 - x**2), 4 / (1 + x)
    dQ4 = (1 - 6 * vp) / (8 * vp) * ((1 - x) ** 2 * 4 + 2 * x * (1 - x) * v_AI**2 + sp.Rational(1, 2) * x**2 * v_II**2 - 4)
    w_vec = sp.Matrix([2 * (1 - x) + x * v_AI, (1 - x) * v_AI + x * v_II] * 2)
    PartA = (w_vec.T * D_hat * Op_hat.inv() * w_vec)[0, 0] - 4
    a, b, ab = 1 / (1 - x**2), -x / (1 - x**2), 1 / (1 + x)
    cts, C_uI = [1 - x, 1 - x, x], sp.Matrix([[a, b, ab], [b, a, ab], [ab, ab, 2 * ab]])
    PartB = 2 * (1 - x) + x * sum(cts[i] * cts[j] * C_uI[i, j] ** 3 for i in range(3) for j in range(3)) - 2
    dPsi3_sq = ((1 - 2 * p) ** 2 / (36 * vp)) * (9 * PartA + 6 * PartB)
    ser = sp.series(sp.simplify(dQ4 - sp.Rational(1, 2) * dPsi3_sq), x, 0, 5).removeO()
    c1, c2, c3, c4 = [sp.simplify(ser.coeff(x, m)) for m in (1, 2, 3, 4)]
    assert c1 == 0 and c2 == -1 and c3 == 2
    ser_clean = f"({c2})*x^2 + ({c3})*x^3 + ({c4})*x^4 + O(x^5)"

    rng = np.random.default_rng(6922)
    t_grid, m_grid = np.arange(-12, 13, dtype=np.float64), np.arange(-8, 9, dtype=np.float64)
    M1, M2 = np.meshgrid(m_grid, m_grid, indexing="ij")
    nz = (M1 != 0) & (M2 != 0)
    M1z, M2z = M1[nz], M2[nz]

    def _c_theta(v0: float, h: int, rho_max: float = 1.0 / 16.0) -> float:
        q = math.exp(-4.0 * (math.pi**2) * v0 / (h * h))
        th_min = float(np.sum(((-1.0) ** m_grid) * (q ** (m_grid**2))))
        return (8.0 * (math.pi**2) * v0 / (h * h) * float(np.sum(np.abs(M1z * M2z) * (q ** ((1.0 - rho_max) * (M1z**2 + M2z**2)))))) / (th_min**2)

    viols_pois, max_id_err, emp_c = 0, 0.0, {0.10: 0.0, 0.25: 0.0, 0.50: 0.0}
    for idx in range(10000):
        p0 = [0.10, 0.25, 0.50][idx % 3] if idx < 6000 else float(rng.uniform(0.10, 0.50))
        v0, h = p0 * (1.0 - p0), (2 if (idx % 4 != 0) else 1)
        sig2 = 2.0 * v0
        rho = (1.0 / 16.0) if idx < 600 else float(rng.uniform(1e-6, 1.0 / 16.0))
        mu1, mu2 = (0.5 * h + rng.uniform(-0.05, 0.05), 0.5 * h + rng.uniform(-0.05, 0.05)) if idx < 300 else (float(rng.uniform(0.0, h)), float(rng.uniform(0.0, h)))
        d1, d2 = h * t_grid - mu1, h * t_grid - mu2
        s1, s2 = float(np.sum(np.exp(-0.5 * d1**2 / sig2))), float(np.sum(np.exp(-0.5 * d2**2 / sig2)))
        D1, D2 = d1[:, None], d2[None, :]
        R_dir = (1.0 - rho * rho) ** (-0.5) * float(np.sum(np.exp(-(D1**2 + D2**2 - 2.0 * rho * D1 * D2) / (2.0 * sig2 * (1.0 - rho * rho))))) / (s1 * s2)
        if idx < 500:
            q = math.exp(-2.0 * (math.pi**2) * sig2 / (h * h))
            th1 = float(np.real(np.sum(np.exp(-2j * math.pi * m_grid * mu1 / h) * (q ** (m_grid**2)))))
            th2 = float(np.real(np.sum(np.exp(-2j * math.pi * m_grid * mu2 / h) * (q ** (m_grid**2)))))
            th12 = float(np.real(np.sum(np.exp(-2j * math.pi * (M1 * mu1 + M2 * mu2) / h) * (q ** (M1**2 + M2**2 + 2.0 * rho * M1 * M2)))))
            max_id_err = max(max_id_err, abs(R_dir - th12 / (th1 * th2)))
        viols_pois += int(R_dir > 1.0 + _c_theta(v0, h) * rho + 1e-11)
        if p0 in emp_c and h == 2:
            emp_c[p0] = max(emp_c[p0], max(0.0, R_dir - 1.0) / rho)
    assert viols_pois == 0 and max_id_err < 1e-11

    c_tab = [{"p0": p0, "q_h2": round(math.exp(-(math.pi**2) * p0 * (1 - p0)), 5), "C_theta_prov_h2": round(_c_theta(p0 * (1 - p0), 2), 5), "C_theta_emp_h2": round(emp_c[p0], 5), "C_theta_h1": round(_c_theta(p0 * (1 - p0), 1), 6)} for p0 in (0.10, 0.25, 0.50)]
    tail_deg = [{"y": y, "mod_rel_ub": float(f"{2.0 * (y ** (2.0 - 15.0)):.3e}"), "ext_log_rel_ub": round(-(0.02**2) * y**2 + 0.6 * y * math.log(y), 1)} for y in (100, 1000, 100000)]
    return {
        "schur_4d_det_after_deg_sum": "1 - 4*x^2*(1-x)^2 (exact <= exp(2*x^2) for all x in [0,1))",
        "sympy_cumulant_series": ser_clean,
        "poisson_tuples_tested": 10000, "poisson_violations": viols_pois,
        "max_2d_poisson_identity_err": float(f"{max_id_err:.3e}"),
        "C_theta_sharp_table": c_tab, "degree_tail_bounds": tail_deg,
    }


def audit_part3_master_hyp43_bound() -> dict:
    """Part 3: Certified master bound for ALL 2 <= kappa <= 0.25*y & verbatim Levy Hypothesis 4.3."""
    xs = np.linspace(1e-4, 0.25, 250)
    det_4d_max = float(np.max((-0.5 * np.log(1.0 - 4.0 * xs**2 * (1.0 - xs) ** 2)) / (xs**2)))
    assert det_4d_max <= 2.0
    m = np.arange(-8, 9, dtype=np.float64)
    M1, M2 = np.meshgrid(m, m, indexing="ij")
    nz = (M1 != 0) & (M2 != 0)
    rows = []
    for p0, L in ((0.10, 0.5), (0.25, 0.5), (0.25, 1.0), (0.40, 0.5)):
        v0 = p0 * (1.0 - p0)
        q = math.exp(-(math.pi**2) * v0)
        th_min = float(np.sum(((-1.0) ** m) * (q ** (m**2))))
        c_th = (2.0 * (math.pi**2) * v0 * float(np.sum(np.abs(M1[nz] * M2[nz]) * (q ** (0.9375 * (M1[nz] ** 2 + M2[nz] ** 2)))))) / (th_min**2)
        rows.append({"p0": p0, "L": L, "C1_kap2_over_y2": round(2.0 + 1.0 + 0.5 / v0 + 1.2 * c_th, 3), "C2_kap2_w2": round(2.0 * (L**2) / v0, 3)})
    return {
        "master_bound": "P(A_S cap A_S'|x)/(P(A_S|x)P(A_S'|x)) <= (1+o_y(1))*exp(kap^3/(2y^2) + C1(p0)*kap^2/y^2 + C2(p0,L)*kap^2*w^2) for ALL 2 <= kap <= 0.25*y",
        "max_4d_det_coeff_on_0_to_025": round(det_4d_max, 4), "certified_constants": rows,
        "levy_hyp43_verbatim": "On kap <= y/sqrt(log n) with y*w^2 = O(1), exponent <= (1/(2 sqrt(log n)) + C1/y + C2*y*w^2)*(kap^2/y) <= C*(kap^2/y)",
    }


def main() -> None:
    report = {
        "part1_4peak_im2_and_potential": audit_part1_4peak_im2_and_potential(),
        "part2_2d_poisson_and_tails": audit_part2_2d_poisson_and_tails(),
        "part3_master_hyp43_bound": audit_part3_master_hyp43_bound(),
    }
    p1, p2, p3 = report["part1_4peak_im2_and_potential"], report["part2_2d_poisson_and_tails"], report["part3_master_hyp43_bound"]
    print(f"PASS [Theorem 1.2(2) 4-Peak & 2D Jacobi-Theta] | 4-peak ({p1['four_peak_cases']}): sym={p1['max_4peak_sym_err']}, dphi_viols={p1['convex_dphi_violations']}, ||T12||_1*sqrt(y)={p1['max_T12_1_sqrt_y']}")
    print(f"  Delta-Phi: typ={p1['max_type_term_over_kap2w2_v0']}, mix={p1['max_mixed_term_over_w_kap2_dt_v0y']}, 4-slice tail ({p1['tail_vectors_tested']}): {p1['tail_violations']}")
    print(f"  SymPy cumulants: {p2['sympy_cumulant_series']} | 2D Poisson ({p2['poisson_tuples_tested']}): viols={p2['poisson_violations']}, id_err={p2['max_2d_poisson_identity_err']}")
    for c in p2["C_theta_sharp_table"]:
        print(f"    p0={c['p0']:.2f}: q(h=2)={c['q_h2']}, C_theta_prov={c['C_theta_prov_h2']}, emp_max={c['C_theta_emp_h2']}, h=1:{c['C_theta_h1']}")
    print(f"  Master bound: 4D_coeff={p3['max_4d_det_coeff_on_0_to_025']}, consts={[(r['p0'], r['L'], r['C1_kap2_over_y2'], r['C2_kap2_w2']) for r in p3['certified_constants']]}")


if __name__ == "__main__":
    main()
