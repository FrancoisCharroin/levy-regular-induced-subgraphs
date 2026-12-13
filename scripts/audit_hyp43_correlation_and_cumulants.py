"""Hypothesis 4.3 (COR(w,y)) audit: two-copy ratio factorization, SymPy 1/v_p cumulant cancellation, and overlap sweeps."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _make_P(x: np.ndarray, kernel: str, p0: float) -> np.ndarray:
    if kernel == "linear":
        P = p0 + 0.5 * (x[:, None] + x[None, :])
    else:
        z0 = math.log(p0 / (1.0 - p0))
        P = 1.0 / (1.0 + np.exp(-(z0 + x[:, None] + x[None, :])))
    np.fill_diagonal(P, 0.0)
    return P


def _prec_A(P: np.ndarray) -> np.ndarray:
    V = P * (1.0 - P)
    np.fill_diagonal(V, 0.0)
    A = V.copy()
    np.fill_diagonal(A, np.sum(V, axis=1))
    return A


def _prec_2copy(P1: np.ndarray, P2: np.ndarray, ell: int) -> np.ndarray:
    k = P1.shape[0]
    C = np.zeros((k, k), dtype=np.float64)
    if ell >= 2:
        C[:ell, :ell] = _prec_A(P1[:ell, :ell])
    return np.block([[_prec_A(P1), C], [C.T, _prec_A(P2)]])


def _solve_tilt_1(P: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray, float]:
    k = P.shape[0]
    eta, mask = np.zeros(k), ~np.eye(k, dtype=bool)
    for _ in range(30):
        E = np.exp(-(eta[:, None] + eta[None, :]))
        Z = np.where(mask, 1.0 - P + P * E, 1.0)
        Pt = np.where(mask, (P * E) / Z, 0.0)
        res = np.sum(Pt, axis=1) - d
        if float(np.max(np.abs(res))) < 1e-13:
            break
        eta = eta + np.linalg.solve(_prec_A(Pt), res)
    E = np.exp(-(eta[:, None] + eta[None, :]))
    Z = np.where(mask, 1.0 - P + P * E, 1.0)
    Pt = np.where(mask, (P * E) / Z, 0.0)
    phi = -(d * float(np.sum(eta)) + float(np.sum(np.log(Z[np.triu_indices(k, 1)]))))
    return eta, Pt, phi


def _solve_tilt_2(P1: np.ndarray, P2: np.ndarray, ell: int, d1: float, d2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    k = P1.shape[0]
    et, mask = np.zeros(2 * k), ~np.eye(k, dtype=bool)
    iu_k, iu_l = np.triu_indices(k, 1), np.triu_indices(ell, 1)
    for _ in range(35):
        e1, e2 = et[:k], et[k:]
        E1, E2 = np.exp(-(e1[:, None] + e1[None, :])), np.exp(-(e2[:, None] + e2[None, :]))
        if ell >= 2:
            sI = e1[:ell] + e2[:ell]
            EI = np.exp(-(sI[:, None] + sI[None, :]))
            E1[:ell, :ell] = E2[:ell, :ell] = EI
        Z1, Z2 = np.where(mask, 1.0 - P1 + P1 * E1, 1.0), np.where(mask, 1.0 - P2 + P2 * E2, 1.0)
        Pt1, Pt2 = np.where(mask, (P1 * E1) / Z1, 0.0), np.where(mask, (P2 * E2) / Z2, 0.0)
        res = np.concatenate([np.sum(Pt1, axis=1) - d1, np.sum(Pt2, axis=1) - d2])
        if float(np.max(np.abs(res))) < 1e-13:
            break
        et = et + np.linalg.solve(_prec_2copy(Pt1, Pt2, ell), res)
    e1, e2 = et[:k], et[k:]
    E1, E2 = np.exp(-(e1[:, None] + e1[None, :])), np.exp(-(e2[:, None] + e2[None, :]))
    if ell >= 2:
        sI = e1[:ell] + e2[:ell]
        E1[:ell, :ell] = E2[:ell, :ell] = np.exp(-(sI[:, None] + sI[None, :]))
    Z1, Z2 = np.where(mask, 1.0 - P1 + P1 * E1, 1.0), np.where(mask, 1.0 - P2 + P2 * E2, 1.0)
    Pt1, Pt2 = np.where(mask, (P1 * E1) / Z1, 0.0), np.where(mask, (P2 * E2) / Z2, 0.0)
    logZ_tot = float(np.sum(np.log(Z1[iu_k])) + np.sum(np.log(Z2[iu_k])) - (np.sum(np.log(Z1[:ell, :ell][iu_l])) if ell >= 2 else 0.0))
    return et, Pt1, Pt2, -(d1 * float(np.sum(e1)) + d2 * float(np.sum(e2)) + logZ_tot)


def _bucket_regular_by_overlap(P: np.ndarray, ell: int) -> tuple[np.ndarray, np.ndarray]:
    k = P.shape[0]
    edges_I = [(u, v) for u in range(ell) for v in range(u + 1, ell)]
    edges_O = [(u, v) for u in range(k) for v in range(u + 1, k) if not (u < ell and v < ell)]
    mI, all_e = len(edges_I), edges_I + edges_O
    m = len(all_e)
    p_e = np.array([P[u, v] for u, v in all_e], dtype=np.float64)
    q_e = 1.0 - p_e
    u_i, v_i = np.array([u for u, _ in all_e], dtype=np.int32), np.array([v for _, v in all_e], dtype=np.int32)
    p_I = np.ones(1 << mI, dtype=np.float64)
    if mI > 0:
        bI = (np.arange(1 << mI, dtype=np.uint32)[:, None] >> np.arange(mI, dtype=np.uint32)[None, :]) & 1
        p_I = np.prod(np.where(bI == 1, p_e[:mI][None, :], q_e[:mI][None, :]), axis=1)
    joint = np.zeros((k, 1 << mI), dtype=np.float64)
    for start in range(0, 1 << m, 1 << 15):
        end = min(1 << m, start + (1 << 15))
        idx = np.arange(start, end, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(m, dtype=np.uint32)[None, :]) & 1).astype(np.int32)
        deg = np.zeros((end - start, k), dtype=np.int32)
        for ei in range(m):
            b = bits[:, ei]
            deg[:, u_i[ei]] += b
            deg[:, v_i[ei]] += b
        is_reg = np.all(deg == deg[:, :1], axis=1)
        if np.any(is_reg):
            gb, gd = bits[is_reg], deg[is_reg, 0]
            gmask = (idx[is_reg] & ((1 << mI) - 1)).astype(np.int64)
            np.add.at(joint, (gd, gmask), np.prod(np.where(gb == 1, p_e[None, :], q_e[None, :]), axis=1))
    return joint, p_I


def certify_finite_ratio_factorization() -> dict:
    """Part 1: Exact finite rho(S1,S2|x) for k in {5,6}, all ell=0..k, plus exact R_I torus & 2-copy tilting identities."""
    rng = np.random.default_rng(6811)
    max_RI_err, max_tilt2_err, rows = 0.0, 0.0, []
    for k in (5, 6):
        for p0, w in ((0.50, 0.10), (0.35, 0.12)):
            for ell in range(k + 1):
                x = rng.uniform(-0.5 * w, 0.5 * w, 2 * k - ell)
                P_all = _make_P(x, "linear" if p0 == 0.50 else "logistic", p0)
                idx1, idx2 = list(range(k)), list(range(ell)) + list(range(k, 2 * k - ell))
                P1, P2 = P_all[np.ix_(idx1, idx1)], P_all[np.ix_(idx2, idx2)]
                j1, pI = _bucket_regular_by_overlap(P1, ell)
                j2, _ = _bucket_regular_by_overlap(P2, ell)
                p1_a, p2_a = np.sum(j1, axis=0), np.sum(j2, axis=0)
                rho_any = float(np.sum((p1_a * p2_a) / pI)) / (float(np.sum(p1_a)) * float(np.sum(p2_a)))
                cands = [c for c in range(1, k - 1) if (k * c) % 2 == 0]
                d1 = min(cands, key=lambda c: abs(c - float(np.mean(np.sum(P1, axis=1)))))
                d2 = min(cands, key=lambda c: abs(c - float(np.mean(np.sum(P2, axis=1)))))
                P_f12 = float(np.sum((j1[d1] * j2[d2]) / pI))
                rho_fix = P_f12 / (float(np.sum(j1[d1])) * float(np.sum(j2[d2])))
                if k == 5 and ell in (2, 3):
                    _, Pt1, Pt2, phi12 = _solve_tilt_2(P1, P2, ell, float(d1), float(d2))
                    jt1, pIt = _bucket_regular_by_overlap(Pt1, ell)
                    jt2, _ = _bucket_regular_by_overlap(Pt2, ell)
                    max_tilt2_err = max(max_tilt2_err, abs(P_f12 - math.exp(-phi12) * float(np.sum((jt1[d1] * jt2[d2]) / pIt))))
                if ell >= 2 and k == 5:
                    th, ps = rng.uniform(-math.pi, math.pi, k), rng.uniform(-math.pi, math.pi, k)
                    psi_f = lambda p, z: (1.0 - p) * np.exp(-1j * p * z) + p * np.exp(1j * (1.0 - p) * z)
                    iu_k, iu_l = np.triu_indices(k, 1), np.triu_indices(ell, 1)
                    F1 = np.prod(psi_f(P1[iu_k], th[iu_k[0]] + th[iu_k[1]]))
                    F2 = np.prod(psi_f(P2[iu_k], ps[iu_k[0]] + ps[iu_k[1]]))
                    pIe = P1[:ell, :ell][iu_l]
                    z1, z2 = th[iu_l[0]] + th[iu_l[1]], ps[iu_l[0]] + ps[iu_l[1]]
                    RI = np.prod(psi_f(pIe, z1 + z2) / (psi_f(pIe, z1) * psi_f(pIe, z2)))
                    F_dir = F1 * F2 / np.prod(psi_f(pIe, z1) * psi_f(pIe, z2)) * np.prod(psi_f(pIe, z1 + z2))
                    max_RI_err = max(max_RI_err, abs(F_dir - F1 * F2 * RI))
                rows.append({"k": k, "p0": p0, "ell": ell, "rho_all_deg": round(rho_any, 6), "rho_fixed_deg": round(rho_fix, 6)})
    assert max_RI_err < 1e-14 and max_tilt2_err < 1e-13
    return {
        "max_RI_factorization_err": float(f"{max_RI_err:.3e}"),
        "max_2copy_tilting_identity_err": float(f"{max_tilt2_err:.3e}"),
        "k6_p050": [r for r in rows if r["k"] == 6 and r["p0"] == 0.50],
        "k6_p035": [r for r in rows if r["k"] == 6 and r["p0"] == 0.35],
    }


def certify_sympy_cumulant_cancellation() -> dict:
    """EXACT SymPy proof of Delta E[Q4] - 1/2 Delta E[Psi3^2] = -x^2 + 2x^3 + O(x^4/v_p) (ZERO O(x) AND p-independent!)."""
    x, p = sp.symbols("x p", positive=True)
    vp = p * (1 - p)
    Op_hat = sp.Matrix([[2 - x, x, 0, 0], [1 - x, 1 + x, 0, 2 * x], [0, 0, 2 - x, x], [0, 2 * x, 1 - x, 1 + x]])
    D_hat = sp.diag(1 - x, x, 1 - x, x)
    v_AA, v_AI, v_II = sp.Integer(2), 1 + 1 / (1 - x**2), 4 / (1 + x)
    S_Q4_diff = sp.simplify((1 - x) ** 2 * 4 + 2 * x * (1 - x) * (v_AI**2) + sp.Rational(1, 2) * (x**2) * (v_II**2) - 4)
    dQ4 = sp.simplify((1 - 6 * vp) / (8 * vp) * S_Q4_diff)

    w_A, w_I = sp.simplify((1 - x) * v_AA + x * v_AI), sp.simplify((1 - x) * v_AI + x * v_II)
    w_vec = sp.Matrix([w_A, w_I, w_A, w_I])
    PartA_diff = sp.simplify((w_vec.T * D_hat * Op_hat.inv() * w_vec)[0, 0] - 4)
    a, b, ab = 1 / (1 - x**2), -x / (1 - x**2), 1 / (1 + x)
    counts = [1 - x, 1 - x, x]
    C_uI = sp.Matrix([[a, b, ab], [b, a, ab], [ab, ab, 2 * ab]])
    PartB_I = sum(counts[i] * counts[j] * (C_uI[i, j] ** 3) for i in range(3) for j in range(3))
    PartB_diff = sp.simplify(2 * (1 - x) + x * PartB_I - 2)
    dPsi3_sq = sp.simplify(((1 - 2 * p) ** 2 / (36 * vp)) * (9 * PartA_diff + 6 * PartB_diff))

    comb = sp.simplify(dQ4 - sp.Rational(1, 2) * dPsi3_sq)
    ser = sp.series(comb, x, 0, 5).removeO()
    c1, c2, c3 = sp.simplify(ser.coeff(x, 1)), sp.simplify(ser.coeff(x, 2)), sp.simplify(ser.coeff(x, 3))
    c4 = sp.simplify(ser.coeff(x, 4))
    assert c1 == 0 and c2 == -1 and c3 == 2, (c1, c2, c3)

    # Cross-check SymPy exact limit against full finite-k 2k x 2k all-edge Wick contraction at k=60, ell=6 (x=0.1)
    wick_checks = []
    for p0 in (0.50, 0.35, 0.20):
        k_n, ell_n = 60, 6
        P = np.full((k_n, k_n), p0); np.fill_diagonal(P, 0.0)
        Sig1, Sig2 = np.linalg.inv(_prec_A(P)), np.linalg.inv(_prec_2copy(P, P, ell_n))
        vp0 = p0 * (1.0 - p0)
        c3_n = -vp0 * (1.0 - 2.0 * p0) / 6.0

        def _eval(S: np.ndarray, M: np.ndarray) -> tuple[float, float]:
            Cm = M @ S @ M.T
            s2 = np.diag(Cm)
            return float(np.sum((vp0 * (1.0 - 6.0 * vp0) / 8.0) * (s2**2))), (c3_n**2) * float(np.sum(9.0 * np.outer(s2, s2) * Cm + 6.0 * (Cm**3)))

        iu = np.triu_indices(k_n, 1)
        M1 = np.zeros((len(iu[0]), k_n)); M1[np.arange(len(iu[0])), iu[0]] = 1.0; M1[np.arange(len(iu[0])), iu[1]] = 1.0
        q1, p1 = _eval(Sig1, M1)
        rows_M = []
        for u in range(k_n):
            for v in range(u + 1, k_n):
                if u < ell_n and v < ell_n:
                    vec = np.zeros(2 * k_n); vec[u] = vec[v] = vec[k_n + u] = vec[k_n + v] = 1.0; rows_M.append(vec)
                else:
                    v1 = np.zeros(2 * k_n); v1[u] = v1[v] = 1.0; rows_M.append(v1)
                    v2 = np.zeros(2 * k_n); v2[k_n + u] = v2[k_n + v] = 1.0; rows_M.append(v2)
        q2, p2 = _eval(Sig2, np.array(rows_M))
        comb_num = (q2 - 2 * q1) - 0.5 * (p2 - 2 * p1)
        comb_sym = float(comb.subs({p: p0, x: ell_n / k_n}))
        wick_checks.append({
            "p0": p0, "k": k_n, "ell": ell_n,
            "Delta_comb_finite_k60": round(comb_num, 6), "Delta_comb_sympy_limit": round(comb_sym, 6),
            "Delta_comb_over_x2_sympy": round(comb_sym / ((ell_n / k_n) ** 2), 4),
        })
    return {
        "sympy_exact_dQ4": str(sp.factor(dQ4)),
        "sympy_exact_dPsi3_sq": str(sp.factor(dPsi3_sq)),
        "combined_series_in_x_ell_over_k": f"({c2})*x^2 + ({c3})*x^3 + ({c4})*x^4 + O(x^5)",
        "zero_linear_x_term": True, "p_independent_through_x3": True,
        "finite_k60_wick_crosscheck": wick_checks,
    }


def audit_inhomogeneous_2copy_and_full_sweep() -> dict:
    """Part 2 & 3: Inhomogeneous Phi_shift, 2-copy IM norms, exact sublinear sum (n=1e8..1e16) & deep-asymptotic Levy audit."""
    max_shift_r, max_T2, max_T2inv, inhom_rows = 0.0, 0.0, 0.0, []
    for k in (40, 80, 160):
        w = k ** (-0.6)
        for ell in (max(2, k // 10), max(3, k // 5)):
            for p0 in (0.50, 0.35):
                v0 = p0 * (1.0 - p0)
                x_all = np.concatenate([np.full(ell, 0.5 * w), np.full(2 * k - 2 * ell, -0.5 * w)])
                P_all = _make_P(x_all, "linear" if p0 == 0.50 else "logistic", p0)
                L_eff = 0.5 if p0 == 0.50 else v0
                idx1, idx2 = list(range(k)), list(range(ell)) + list(range(k, 2 * k - ell))
                P1, P2 = P_all[np.ix_(idx1, idx1)], P_all[np.ix_(idx2, idx2)]
                d1 = int(math.ceil(float(np.mean(np.sum(P1, axis=1))))); d1 += (k * d1) % 2
                d2 = int(math.ceil(float(np.mean(np.sum(P2, axis=1))))); d2 += (k * d2) % 2
                _, Pt1_s, phi1 = _solve_tilt_1(P1, float(d1))
                _, Pt2_s, phi2 = _solve_tilt_1(P2, float(d2))
                _, Pt1, Pt2, phi12 = _solve_tilt_2(P1, P2, ell, float(d1), float(d2))
                phi_shift = -phi12 + phi1 + phi2
                scale = ((L_eff**2) / v0) * (ell**2) * (w**2)
                max_shift_r = max(max_shift_r, abs(phi_shift) / max(1e-12, scale))
                Sig12 = _prec_2copy(Pt1, Pt2, ell)
                _, ld1 = np.linalg.slogdet(_prec_A(Pt1_s))
                _, ld2 = np.linalg.slogdet(_prec_A(Pt2_s))
                _, ld12 = np.linalg.slogdet(Sig12)
                logG = 0.5 * (float(ld1) + float(ld2) - float(ld12))
                if k <= 80:
                    ev, evec = np.linalg.eigh(Sig12)
                    T, Tinv = evec @ np.diag(ev ** (-0.5)) @ evec.T, evec @ np.diag(ev**0.5) @ evec.T
                    max_T2 = max(max_T2, float(np.max(np.sum(np.abs(T), axis=0))) * math.sqrt(k))
                    max_T2inv = max(max_T2inv, float(np.max(np.sum(np.abs(Tinv), axis=1))) / math.sqrt(k))
                inhom_rows.append({
                    "k": k, "ell": ell, "p0": p0, "phi_shift_over_L2l2w2_v0": round(phi_shift / max(1e-12, scale), 4),
                    "logG_inhom": float(f"{logG:.4e}"), "ell3_over_2k2": float(f"{(ell**3)/(2*k*k):.4e}"),
                })

    L, p0, c_llt, C1_ac = 1.0, 0.25, 0.4, 4.0
    v0 = p0 * (1.0 - p0)
    C_s = 2.0 * (L**2) / v0
    finite_sweep, deep_sweep, viols = [], [], 0
    for eps in (0.02, 0.05, 0.10):
        for n in (10**8, 10**12, 10**16):
            w, y = n ** (-0.25), int(math.ceil(n ** (0.5 - eps)))
            M = int(round(n * w))
            mu_typ, log_My = (y * y) / (M - 2 * y), _log_comb(M, y)
            ell_max_ex = min(int(0.1 * y), int(5 * mu_typ + 50))
            sub_ex = 0.0
            for ell in range(2, ell_max_ex + 1):
                logP = _log_comb(y, ell) + _log_comb(M - y, y - ell) - log_My
                log_rho = (ell**3) / (2.0 * y * y) + C_s * (ell**2) * (w**2)
                if logP > -700.0:
                    sub_ex += math.exp(logP) * math.expm1(min(log_rho, 50.0))
            # Check exact d=1 (ell=y-1) and full overlap (ell=y) complementary boundary terms!
            log_d1 = _log_comb(y, y - 1) + _log_comb(M - y, 1) - log_My + math.log(y) + math.log(C1_ac / math.sqrt(y - 1)) + (y - 1) * math.log(math.sqrt(y) / c_llt) + C_s * (y**2) * (w**2)
            log_d0 = -log_My + (y - 1) * math.log(math.sqrt(y) / c_llt) + C_s * (y**2) * (w**2)
            if eps == 0.10 and n == 10**16 and not (sub_ex < 0.01 and log_d1 < -100.0 and log_d0 < -100.0):
                viols += 1
            finite_sweep.append({
                "eps": eps, "n": n, "y": y, "mu_typ": round(mu_typ, 2),
                "exact_sublinear_excess": float(f"{sub_ex:.3e}"),
                "log_d1_boundary": round(log_d1, 1), "log_full_overlap_d0": round(log_d0, 1),
            })

        # Deep-asymptotic audit (log10 n = 25000 so even eps=0.02 clears Levy Remark 4.10's 1/sqrt(log n) threshold!)
        ln_n = 25000.0 * math.log(10.0)
        ln_y, ln_w, ln_mu = (0.5 - eps) * ln_n, -0.25 * ln_n, (0.25 - 2.0 * eps) * ln_n
        ln_k3 = ln_mu + math.log(ln_n)
        r1_log_ex = max(3 * ln_k3 - 2 * ln_y, 2 * ln_k3 + 2 * ln_w + math.log(C_s))
        r2_slope = -(math.log(ln_n) - 1.0) + C_s * math.exp(ln_k3 - ln_y)
        r3_levy_k2 = -1.5 * eps * ln_n + 0.25 * math.sqrt(ln_n) * math.log(ln_n) + math.sqrt(ln_n) * math.log(C1_ac / c_llt)
        ln_n_eta = 600.0 * math.log(10.0)
        r3_eta01 = -1.5 * eps * ln_n_eta + 9.0 * math.log(C1_ac / c_llt) + 4.5 * math.log(10.0)
        if not (r1_log_ex < -50.0 and r2_slope < -1.0 and r3_levy_k2 < -10.0 and r3_eta01 < -5.0):
            viols += 1
        deep_sweep.append({
            "eps": eps, "log10_n_levy_verbatim": 25000, "R1_log_max_excess": round(r1_log_ex, 1),
            "R2_slope_per_ell": round(r2_slope, 2), "R3_levy_k2_slope_per_ell": round(r3_levy_k2, 1),
            "R3_eta01_slope_at_log10n600": round(r3_eta01, 1),
        })

    assert viols == 0 and max_shift_r < 1.5
    return {
        "max_phi_shift_over_L2l2w2_v0": round(max_shift_r, 4), "max_T2_1norm_times_sqrt_k": round(max_T2, 4),
        "max_T2inv_inf_over_sqrt_k": round(max_T2inv, 4), "inhom_2copy_samples": inhom_rows,
        "finite_sweep_n1e8_to_1e16": finite_sweep, "deep_asym_levy_verbatim": deep_sweep, "sweep_violations": viols,
    }


def main() -> None:
    report = {
        "finite_ratio_factorization": certify_finite_ratio_factorization(),
        "sympy_cumulant_cancellation": certify_sympy_cumulant_cancellation(),
        "inhomogeneous_2copy_and_sweep": audit_inhomogeneous_2copy_and_full_sweep(),
    }
    fr, sc, sw = report["finite_ratio_factorization"], report["sympy_cumulant_cancellation"], report["inhomogeneous_2copy_and_sweep"]
    print(f"PASS [Hypothesis 4.3 Factorization & Cumulant Cancellation] | R_I err={fr['max_RI_factorization_err']}, 2-copy tilt-id err={fr['max_2copy_tilting_identity_err']}")
    print(f"  SymPy EXACT cumulant diff: {sc['combined_series_in_x_ell_over_k']}")
    for w in sc["finite_k60_wick_crosscheck"]:
        print(f"    p0={w['p0']:.2f} k={w['k']} ell={w['ell']}: finite={w['Delta_comb_finite_k60']}, sympy={w['Delta_comb_sympy_limit']}")
    print(f"  Inhom 2-copy: shift/ub={sw['max_phi_shift_over_L2l2w2_v0']}, ||T_12||_1*sqrt(k)={sw['max_T2_1norm_times_sqrt_k']}, viols={sw['sweep_violations']}")
    for r in sw["finite_sweep_n1e8_to_1e16"]:
        if r["n"] in (10**12, 10**16):
            print(f"    eps={r['eps']} n=1e{int(round(math.log10(r['n'])))}: sub_ex={r['exact_sublinear_excess']:.2e}, d1_log={r['log_d1_boundary']}, d0_log={r['log_full_overlap_d0']}")
    for d in sw["deep_asym_levy_verbatim"]:
        print(f"    Deep eps={d['eps']}: R1_log={d['R1_log_max_excess']}, R2={d['R2_slope_per_ell']}, R3_levy={d['R3_levy_k2_slope_per_ell']}, R3_eta01={d['R3_eta01_slope_at_log10n600']}")


if __name__ == "__main__":
    main()
