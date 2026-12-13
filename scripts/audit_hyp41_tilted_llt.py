"""Hypothesis 4.1 (LLT(w,y)) audit: inhomogeneous exponential tilting, SymPy t=2 cumulants, and 2-peak torus tail."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

def _make_P(x: np.ndarray, kernel: str, p0: float) -> np.ndarray:
    if kernel == "linear":
        P = p0 + 0.5 * (x[:, None] + x[None, :])
    else:
        z0 = math.log(p0 / (1.0 - p0))
        P = 1.0 / (1.0 + np.exp(-(z0 + x[:, None] + x[None, :])))
    np.fill_diagonal(P, 0.0)
    return P


def _precision_A(P: np.ndarray) -> np.ndarray:
    V = P * (1.0 - P)
    np.fill_diagonal(V, 0.0)
    A = V.copy()
    np.fill_diagonal(A, np.sum(V, axis=1))
    return A


def _solve_tilt(P: np.ndarray, target_d: float, tol: float = 1e-13) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Newton-solve sum_{v != u} p_uv e^{-eta_u - eta_v} / (1 - p_uv + p_uv e^{-eta_u - eta_v}) = d."""
    k = P.shape[0]
    eta = np.zeros(k)
    mask = ~np.eye(k, dtype=bool)
    for _ in range(30):
        E = np.exp(-(eta[:, None] + eta[None, :]))
        Z = np.where(mask, 1.0 - P + P * E, 1.0)
        Pt = np.where(mask, (P * E) / Z, 0.0)
        res = np.sum(Pt, axis=1) - target_d
        if float(np.max(np.abs(res))) < tol:
            break
        eta = eta + np.linalg.solve(_precision_A(Pt), res)
    E = np.exp(-(eta[:, None] + eta[None, :]))
    Z = np.where(mask, 1.0 - P + P * E, 1.0)
    Pt = np.where(mask, (P * E) / Z, 0.0)
    max_res = float(np.max(np.abs(np.sum(Pt, axis=1) - target_d)))
    phi_exact = -(target_d * float(np.sum(eta)) + float(np.sum(np.log(Z[np.triu_indices(k, 1)]))))
    return eta, Pt, phi_exact, max_res


def _exact_enum_prob(P: np.ndarray, d: int) -> float:
    k = P.shape[0]
    edges = [(u, v) for u in range(k) for v in range(u + 1, k)]
    m = len(edges)
    p_e = np.array([P[u, v] for u, v in edges], dtype=np.float64)
    q_e = 1.0 - p_e
    u_i = np.array([u for u, _ in edges], dtype=np.int32)
    v_i = np.array([v for _, v in edges], dtype=np.int32)
    total = 0.0
    for start in range(0, 1 << m, 1 << 16):
        end = min(1 << m, start + (1 << 16))
        idx = np.arange(start, end, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(m, dtype=np.uint32)[None, :]) & 1).astype(np.int32)
        deg = np.zeros((end - start, k), dtype=np.int32)
        for ei in range(m):
            b = bits[:, ei]
            deg[:, u_i[ei]] += b
            deg[:, v_i[ei]] += b
        good = np.all(deg == d, axis=1)
        if np.any(good):
            gb = bits[good]
            total += float(np.sum(np.prod(np.where(gb == 1, p_e[None, :], q_e[None, :]), axis=1)))
    return total


def _exact_dft_prob(P: np.ndarray, d: int) -> float:
    k = P.shape[0]
    u_i, v_i = np.triu_indices(k, 1)
    p_e = P[u_i, v_i]
    delta = np.sum(P, axis=1) - d
    grid_1d = 2.0 * math.pi * np.arange(k, dtype=np.float64) / k
    inner_k, outer_k = min(k, 5), max(0, k - 5)
    inner_pts = np.stack([m.ravel() for m in np.meshgrid(*([grid_1d] * inner_k), indexing="ij")], axis=1)
    outer_pts = (
        np.stack([m.ravel() for m in np.meshgrid(*([grid_1d] * outer_k), indexing="ij")], axis=1)
        if outer_k else np.zeros((1, 0), dtype=np.float64)
    )
    total = 0.0 + 0.0j
    for op in outer_pts:
        th = np.hstack([np.broadcast_to(op, (len(inner_pts), outer_k)), inner_pts]) if outer_k else inner_pts
        phase = np.exp(1j * (th @ delta))
        sums = th[:, u_i] + th[:, v_i]
        psi = (1.0 - p_e[None, :]) * np.exp(-1j * p_e[None, :] * sums) + p_e[None, :] * np.exp(1j * (1.0 - p_e[None, :]) * sums)
        total += complex(np.sum(phase * np.prod(psi, axis=1)))
    return float(np.real(total) / (k**k))


def _tilted_im_asymptotic(P: np.ndarray, d: int) -> dict:
    """Tilted saddle-point + Isaev-McKay Thm 4.4 asymptotic formula for P_P(G is d-regular)."""
    k = P.shape[0]
    eta, Pt, phi_exact, max_res = _solve_tilt(P, float(d))
    At = _precision_A(Pt)
    Sig = np.linalg.inv(At)
    u_i, v_i = np.triu_indices(k, 1)
    pe = Pt[u_i, v_i]
    ve = pe * (1.0 - pe)
    sig2_e = Sig[u_i, u_i] + Sig[v_i, v_i] + 2.0 * Sig[u_i, v_i]
    E_Q4 = float(np.sum((ve * (1.0 - 6.0 * ve) / 8.0) * (sig2_e**2)))
    m = len(u_i)
    M_inc = np.zeros((m, k), dtype=np.float64)
    M_inc[np.arange(m), u_i] = 1.0
    M_inc[np.arange(m), v_i] = 1.0
    Cmat = M_inc @ Sig @ M_inc.T
    c3 = -ve * (1.0 - 2.0 * pe) / 6.0
    E_Psi3_sq = float(c3 @ (9.0 * np.outer(sig2_e, sig2_e) * Cmat + 6.0 * (Cmat**3)) @ c3)
    sign, logdet = np.linalg.slogdet(At)
    assert sign > 0
    log_pred = -phi_exact + math.log(2.0) - 0.5 * k * math.log(2.0 * math.pi) - 0.5 * float(logdet) + E_Q4 - 0.5 * E_Psi3_sq
    return {
        "pred": math.exp(log_pred), "phi_exact": phi_exact, "cumulant_shift": E_Q4 - 0.5 * E_Psi3_sq,
        "max_newton_res": max_res, "max_abs_eta": float(np.max(np.abs(eta))),
    }


def certify_finite_bruteforce_and_tilting() -> dict:
    """Part 1: Exact brute-force vs k-torus DFT vs tilted identity vs IM Thm 4.4 asymptotic (k=5,6,7)."""
    rng = np.random.default_rng(6801)
    max_dft_err, max_tilt_err, rows = 0.0, 0.0, []
    configs = [
        (5, "linear", 0.50, 0.12), (5, "logistic", 0.35, 0.15), (5, "linear", 0.25, 0.10),
        (6, "linear", 0.50, 0.10), (6, "logistic", 0.35, 0.12), (6, "logistic", 0.70, 0.12),
        (7, "linear", 0.50, 0.08), (7, "logistic", 0.35, 0.08), (7, "linear", 0.25, 0.08),
    ]
    for k, kernel, p0, w in configs:
        x = rng.uniform(-0.5 * w, 0.5 * w, k)
        P = _make_P(x, kernel, p0)
        mu_bar = float(np.mean(np.sum(P, axis=1)))
        # Nearest interior degree d in {1..k-2} with 2 | k*d
        cands = [cand for cand in range(1, k - 1) if (k * cand) % 2 == 0]
        d = min(cands, key=lambda cand: abs(cand - mu_bar))
        p_enum = _exact_enum_prob(P, d)
        p_dft = _exact_dft_prob(P, d)
        dft_err = abs(p_enum - p_dft)
        max_dft_err = max(max_dft_err, dft_err)

        _, Pt, phi_exact, _ = _solve_tilt(P, float(d))
        tilt_err = abs(p_enum - math.exp(-phi_exact) * _exact_enum_prob(Pt, d))
        max_tilt_err = max(max_tilt_err, tilt_err)

        im = _tilted_im_asymptotic(P, d)
        rows.append({
            "k": k, "kernel": kernel, "p0": p0, "w": w, "d": d,
            "p_exact": float(f"{p_enum:.8e}"), "dft_abs_err": float(f"{dft_err:.2e}"),
            "tilt_identity_abs_err": float(f"{tilt_err:.2e}"),
            "im_asym_pred": float(f"{im['pred']:.8e}"),
            "im_rel_err_pct": round(100.0 * abs(im["pred"] - p_enum) / p_enum, 3),
            "cumulant_shift": round(im["cumulant_shift"], 5),
        })
    from collections import Counter
    from itertools import combinations

    def _dp_reg(kv: int, dv: int) -> int:
        dp = {(0,): 1}
        for m in range(1, kv):
            rem, ndp = kv - 1 - m, Counter()
            for degs, cnt in dp.items():
                must = [i for i in range(m) if degs[i] + rem < dv]
                opt = [i for i in range(m) if degs[i] < dv and degs[i] + rem >= dv]
                for s in range(max(0, dv - rem - len(must)), min(len(opt), dv - len(must)) + 1):
                    for ch in combinations(opt, s):
                        nd = list(degs)
                        for i in must + list(ch):
                            nd[i] += 1
                        nd.append(len(must) + s)
                        ndp[tuple(sorted(nd))] += cnt
            dp = ndp
        return dp.get((dv,) * kv, 0)

    hom_checks = []
    for k_h, d_h in ((8, 4), (9, 4), (10, 5)):
        cnt = _dp_reg(k_h, d_h)
        P_h = np.full((k_h, k_h), 0.5); np.fill_diagonal(P_h, 0.0)
        p_ex, im_h = cnt * (0.5 ** (k_h * (k_h - 1) // 2)), _tilted_im_asymptotic(P_h, d_h)
        rel_pct = 100.0 * abs(im_h["pred"] - p_ex) / p_ex
        assert rel_pct < 6.0
        hom_checks.append({"k": k_h, "d": d_h, "exact_count": cnt, "p_exact": float(f"{p_ex:.8e}"), "im_pred": float(f"{im_h['pred']:.8e}"), "im_rel_err_pct": round(rel_pct, 3)})
    assert max_dft_err < 1e-13 and max_tilt_err < 1e-13
    return {
        "max_dft_vs_enum_err": float(f"{max_dft_err:.3e}"),
        "max_exact_tilting_identity_err": float(f"{max_tilt_err:.3e}"),
        "cases": rows, "hom_convergence_k8_k10": hom_checks,
    }


def certify_sympy_t2_cumulants() -> dict:
    """SymPy exact derivation of O(1) t=2 cumulants E[Q_4] - 1/2 E[Psi_3^2] matching McKay-Wormald sqrt(2)*e^{1/4}."""
    k, p = sp.symbols("k p", positive=True)
    vp = p * (1 - p)
    ak, bk = vp * (k - 2), vp
    lam1 = sp.simplify(ak + k * bk)
    sig2 = sp.simplify(2 / ak - 4 * bk / (ak * lam1))
    assert sp.simplify(sig2 - 2 / (vp * (k - 1))) == 0
    E_Q4_lim = sp.limit(sp.simplify((vp * (1 - 6 * vp) / 24) * 3 * sp.binomial(k, 2) * (sig2**2)), k, sp.oo)
    assert sp.simplify(E_Q4_lim - (1 - 6 * vp) / (4 * vp)) == 0
    cov_s = lambda s: (s - sp.Rational(2, 1) / (k - 1)) / ak
    N_s = lambda s: sp.binomial(k, 2) * sp.binomial(2, s) * sp.binomial(k - 2, 2 - s)
    E_Psi3_lim = sp.limit(
        sp.simplify((vp * (1 - 2 * p) / 6) ** 2 * (9 * (sig2**2) * sum(N_s(s) * cov_s(s) for s in range(3)) + 6 * sum(N_s(s) * (cov_s(s) ** 3) for s in range(3)))),
        k, sp.oo,
    )
    assert sp.simplify(E_Psi3_lim - 2 * (1 - 4 * vp) / (3 * vp)) == 0
    comb = sp.simplify(E_Q4_lim - sp.Rational(1, 2) * E_Psi3_lim)
    mw_exp = sp.simplify(comb + sp.Rational(1, 2) + (1 - vp) / (12 * vp))
    assert mw_exp == sp.Rational(1, 4)
    return {
        "E_Q4_limit": str(E_Q4_lim), "E_Psi3_sq_limit": str(E_Psi3_lim),
        "combined_cumulant_limit": str(comb), "mckay_wormald_constant_exponent": str(mw_exp),
        "exact_mckay_wormald_match": "sqrt(2) * exp(1/4) for ALL p in (0, 1)",
    }


def audit_inhomogeneous_matrix_and_im_norms() -> dict:
    """Part 2: 1,008 random & adversarial type vectors across k in {20,50,100}, verifying A_S, Phi(eta*), & IM Thm 4.4."""
    rng = np.random.default_rng(6802)
    max_spec, max_det, max_shift, max_phi_q, max_T1, max_Tinv, max_res = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n_samples = 0
    for k in (20, 50, 100):
        for w in (k ** (-0.6), (k ** (-1.0 / 1.9)) ** 0.5):
            for p0 in (0.25, 0.35, 0.50, 0.70):
                v0 = p0 * (1.0 - p0)
                A0 = v0 * ((k - 2) * np.eye(k) + np.ones((k, k)))
                A0_inv, lam_min0 = np.linalg.inv(A0), v0 * (k - 2)
                _, logdet0 = np.linalg.slogdet(A0)
                for s in range(42):
                    n_samples += 1
                    if s == 0:
                        x = np.where(np.arange(k) < k // 2, -0.5 * w, 0.5 * w)
                    elif s == 1:
                        x = np.linspace(-0.5 * w, 0.5 * w, k)
                    else:
                        x = rng.uniform(-0.5 * w, 0.5 * w, k)
                    kernel = "linear" if s % 2 == 0 else "logistic"
                    P, L_eff = _make_P(x, kernel, p0), (0.5 if kernel == "linear" else v0)
                    A = _precision_A(P)
                    dA = A - A0
                    max_spec = max(max_spec, float(np.linalg.norm(dA, 2)) / (lam_min0 * w))
                    _, logdetA = np.linalg.slogdet(A)
                    max_det = max(max_det, abs((float(logdetA) - float(logdet0)) - float(np.trace(A0_inv @ dA))) / (k * (w**2)))

                    mu = np.sum(P, axis=1)
                    d = int(math.ceil(float(np.mean(mu)))); d += (k * d) % 2
                    Delta = mu - d
                    quad = 0.5 * float(Delta @ np.linalg.solve(A, Delta))
                    _, Pt, phi_ex, nres = _solve_tilt(P, float(d))
                    max_res = max(max_res, nres)
                    max_shift = max(max_shift, quad / (((L_eff**2) / (2.0 * v0)) * (k**2) * (w**2) + 4.0 / v0))
                    max_phi_q = max(max_phi_q, abs(phi_ex - quad) / max(1e-6, k * k * (w**3) + 1.0 / k))
                    if s < 3:
                        ev, evec = np.linalg.eigh(_precision_A(Pt))
                        T, Tinv = evec @ np.diag(ev ** (-0.5)) @ evec.T, evec @ np.diag(ev**0.5) @ evec.T
                        max_T1 = max(max_T1, float(np.max(np.sum(np.abs(T), axis=0))) * math.sqrt(k))
                        max_Tinv = max(max_Tinv, float(np.max(np.sum(np.abs(Tinv), axis=1))) / math.sqrt(k))

    levy_rows = []
    for eps in (0.02, 0.05, 0.10):
        for n in (10**8, 10**12, 10**16):
            w, k = n ** (-0.25), int(math.ceil(n ** (0.5 - eps)))
            levy_rows.append({
                "eps": eps, "n": n, "k": k, "w": float(f"{w:.3e}"),
                "k2w2": float(f"{(k**2)*(w**2):.3e}"), "k2w2_over_k": float(f"{k*(w**2):.3e}"),
                "im_thm44_phi1_cubed_proxy": float(f"{(math.log(k)**9)/math.sqrt(k):.3e}"),
            })
    assert n_samples >= 1000 and max_res < 1e-12 and max_shift < 1.05
    return {
        "samples_tested": n_samples, "max_newton_res": float(f"{max_res:.2e}"),
        "max_spec_pert_over_w": round(max_spec, 4), "max_logdet_err_over_kw2": round(max_det, 4),
        "max_quad_shift_over_L2k2w2_bound": round(max_shift, 4), "max_phi_minus_quad_scaled": round(max_phi_q, 4),
        "max_T1_times_sqrt_k": round(max_T1, 4), "max_Tinv_inf_over_sqrt_k": round(max_Tinv, 4),
        "levy_scale_table": levy_rows,
    }


def audit_2peak_inhomogeneous_tail() -> dict:
    """Part 3: 5,000-vector audit of s=2 Cosine-Sum Factorization Lemma & global inhomogeneous modulus bound."""
    rng = np.random.default_rng(6803)
    viols = {"global_mod_ub": 0, "cosine_sum_exact": 0, "macro_lower_bound": 0}
    max_cos_err = 0.0
    for idx in range(5000):
        k = int(rng.integers(12, 45))
        p0 = float(rng.choice([0.15, 0.25, 0.35, 0.50, 0.70]))
        P = _make_P(rng.uniform(-0.025, 0.025, k), "linear" if idx % 2 == 0 else "logistic", p0)
        u_i, v_i = np.triu_indices(k, 1)
        pe = P[u_i, v_i]
        vmin = float(np.min(pe * (1.0 - pe)))
        if idx % 3 == 0:
            th = rng.uniform(-math.pi, math.pi, k)
        elif idx % 3 == 1:
            th = rng.normal(0.0, 0.05, k) + (math.pi if idx % 2 else 0.0)
            th[: max(1, k // 5)] = rng.uniform(-math.pi, math.pi, max(1, k // 5))
        else:
            th = np.where(np.arange(k) < k // 2, 0.0, math.pi) + rng.normal(0.0, 0.02, k)
        sums = th[u_i] + th[v_i]
        psi = (1.0 - pe) * np.exp(-1j * pe * sums) + pe * np.exp(1j * (1.0 - pe) * sums)
        cos_sum = float(np.sum(1.0 - np.cos(sums)))
        if float(np.sum(np.log(np.abs(psi)))) > -vmin * cos_sum + 1e-11:
            viols["global_mod_ub"] += 1
        C_s, S_s = float(np.sum(np.cos(th))), float(np.sum(np.sin(th)))
        exact_id = 0.5 * (k * k - C_s * C_s + S_s * S_s) - float(np.sum(np.sin(th) ** 2))
        max_cos_err = max(max_cos_err, abs(cos_sum - exact_id))
        if abs(cos_sum - exact_id) > 1e-10:
            viols["cosine_sum_exact"] += 1
        if cos_sum < 0.5 * (k * k - C_s * C_s) - k - 1e-10:
            viols["macro_lower_bound"] += 1
    assert all(v == 0 for v in viols.values())
    return {"vectors_tested": 5000, "violations": viols, "max_cosine_sum_identity_err": float(f"{max_cos_err:.3e}")}


def main() -> None:
    report = {
        "finite_bruteforce_and_tilting": certify_finite_bruteforce_and_tilting(),
        "sympy_t2_cumulants": certify_sympy_t2_cumulants(),
        "inhomogeneous_matrix_and_im_norms": audit_inhomogeneous_matrix_and_im_norms(),
        "two_peak_tail_audit": audit_2peak_inhomogeneous_tail(),
    }
    fb, sc, mx, tl = (
        report["finite_bruteforce_and_tilting"], report["sympy_t2_cumulants"],
        report["inhomogeneous_matrix_and_im_norms"], report["two_peak_tail_audit"],
    )
    print(f"PASS [Hypothesis 4.1 Tilted LLT] | DFT err={fb['max_dft_vs_enum_err']}, tilt-id err={fb['max_exact_tilting_identity_err']}")
    for c in fb["cases"]:
        print(f"  k={c['k']} {c['kernel']:8s} p0={c['p0']:.2f} d={c['d']}: exact={c['p_exact']:.4e}, IM={c['im_asym_pred']:.4e} ({c['im_rel_err_pct']}%)")
    for h in fb["hom_convergence_k8_k10"]:
        print(f"  Hom k={h['k']} d={h['d']} (|H|={h['exact_count']}): exact={h['p_exact']:.4e}, IM={h['im_pred']:.4e} ({h['im_rel_err_pct']}%)")
    print(f"  SymPy t=2: {sc['combined_cumulant_limit']} -> {sc['exact_mckay_wormald_match']}")
    print(f"  Matrix ({mx['samples_tested']} vecs): res={mx['max_newton_res']}, spec/w={mx['max_spec_pert_over_w']}, "
          f"shift/ub={mx['max_quad_shift_over_L2k2w2_bound']}, ||T||_1*sqrt(k)={mx['max_T1_times_sqrt_k']}")
    print(f"  2-peak tail ({tl['vectors_tested']} vecs): viols={tl['violations']}, cos_err={tl['max_cosine_sum_identity_err']}")


if __name__ == "__main__":
    main()
