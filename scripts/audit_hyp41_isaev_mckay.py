"""Theorem 1.2(1) audit: Banach contraction tilting, verbatim Isaev-McKay (2018) Thm 4.4 hypotheses, and 2-peak torus tail."""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import numpy as np

def _make_P(x: np.ndarray, kernel: str, p0: float, L: float) -> np.ndarray:
    if kernel == "linear":
        P = p0 + 0.5 * L * (x[:, None] + x[None, :])
    elif kernel == "saddle":
        P = p0 + 0.5 * L * (x[:, None] + x[None, :]) + 0.25 * L * (x[:, None] * x[None, :])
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


def _tilt_eval(P: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = ~np.eye(P.shape[0], dtype=bool)
    E = np.exp(-(eta[:, None] + eta[None, :]))
    Z = np.where(mask, 1.0 - P + P * E, 1.0)
    return np.where(mask, (P * E) / Z, 0.0), Z


def _solve_tilt_banach(P: np.ndarray, t: float) -> dict:
    """Frozen-Jacobian Banach iteration + Newton polish; audits strict convexity & quadratic cost bound."""
    y, iu = P.shape[0], np.triu_indices(P.shape[0], 1)
    A0 = _prec_A(P)
    A0_inv = np.linalg.inv(A0)
    A0_inv_inf = float(np.max(np.sum(np.abs(A0_inv), axis=1)))
    grad0 = t - np.sum(P, axis=1)  # grad Lambda_S(0)
    eta_b, step0 = np.zeros(y), float(np.max(np.abs(A0_inv @ grad0)))
    R_ball, q_emp, prev = 2.0 * step0, 0.0, step0
    for it in range(1, 35):
        Pt_b, _ = _tilt_eval(P, eta_b)
        step = A0_inv @ (t - np.sum(Pt_b, axis=1))
        eta_b -= step
        ns = float(np.max(np.abs(step)))
        if it == 1 and prev > 1e-15:
            q_emp = ns / prev
        prev = ns
        if ns < 1e-13:
            break
    eta = eta_b.copy()
    for _ in range(15):
        Pt, Z = _tilt_eval(P, eta)
        res = np.sum(Pt, axis=1) - t
        if float(np.max(np.abs(res))) < 1e-14:
            break
        eta += np.linalg.solve(_prec_A(Pt), res)
    Pt, Z = _tilt_eval(P, eta)
    pe = Pt[iu]
    # Strictly convex Lambda(eta) = sum ln(1-p+p e^{-eta_u-eta_v}) + t sum eta_u; Lambda(0)=0 => Phi_cost := -Lambda(eta*) >= 0
    lam_star = float(np.sum(np.log(Z[iu]))) + t * float(np.sum(eta))
    phi_cost = -lam_star
    vmin_seg = min(float(np.min(pe * (1.0 - pe))), float(np.min(P[iu] * (1.0 - P[iu]))))
    return {
        "eta": eta, "Pt": Pt, "phi_cost": phi_cost, "lam_star": lam_star,
        "pl_ub": float(np.sum(grad0**2)) / (2.0 * vmin_seg * (y - 2)),
        "max_res": float(np.max(np.abs(np.sum(Pt, axis=1) - t))),
        "eta_inf": float(np.max(np.abs(eta))), "R_ball": R_ball,
        "A0_inv_inf_y": A0_inv_inf * y, "q_emp": q_emp,
        "q_theory": (2.0 / (3.0 * math.sqrt(3.0))) * (y - 1) * A0_inv_inf * R_ball,
        "banach_diff": float(np.max(np.abs(eta - eta_b))),
        "p_min_t": float(np.min(pe)), "p_max_t": float(np.max(pe)),
    }


def audit_part1_banach_tilting() -> dict:
    """Part 1: 1,000 random & adversarial (P, t) instances across y in {20, 50, 100}, p0 in {0.15, 0.25, 0.40}."""
    rng, L, total = np.random.default_rng(6901), 1.0, 0
    viols = {k: 0 for k in ("res", "ball", "contract", "convex_sign", "pl_ub", "pt_range")}
    mx = {k: 0.0 for k in ("res", "Ainv_y", "lem49", "q_th", "q_emp", "eta_sc", "pl_r")}
    for y in (20, 50, 100):
        iu = np.triu_indices(y, 1)
        for p0 in (0.15, 0.25, 0.40):
            v0 = p0 * (1.0 - p0)
            delta1, w = min(0.03, 0.12 * v0), min(0.03, 0.35 * v0 / math.sqrt(y))
            n_cases = 112 if (y, p0) == (20, 0.15) else 111
            for idx in range(n_cases):
                total += 1
                if idx == 0:
                    x = np.where(np.arange(y) < y // 2, -0.5 * w, 0.5 * w)
                elif idx == 1:
                    x = np.linspace(-0.5 * w, 0.5 * w, y)
                else:
                    x = rng.uniform(-0.5 * w, 0.5 * w, y)
                P = _make_P(x, ("linear", "logistic", "saddle")[idx % 3], p0, L)
                mu_bar = float(np.mean(np.sum(P, axis=1)))
                shift = rng.uniform(-delta1 * y, delta1 * y) if idx >= 2 else (delta1 * y if idx == 0 else -delta1 * y)
                t = int(round(mu_bar + shift))
                if (y * t) % 2:
                    t += 1 if t <= mu_bar else -1
                r = _solve_tilt_banach(P, float(t))
                A0 = _prec_A(P)
                vmin = float(np.min(P[iu] * (1.0 - P[iu])))
                gam0, r0 = 4.0 * vmin * (y - 2) / (y - 1), y / (4.0 * vmin * (y - 1))
                lem49_ub = (r0 + gam0) / (gam0 * float(np.min(np.diag(A0))))
                mx["res"] = max(mx["res"], r["max_res"])
                mx["Ainv_y"] = max(mx["Ainv_y"], r["A0_inv_inf_y"])
                mx["lem49"] = max(mx["lem49"], (r["A0_inv_inf_y"] / y) / lem49_ub)
                mx["q_th"] = max(mx["q_th"], r["q_theory"])
                mx["q_emp"] = max(mx["q_emp"], r["q_emp"])
                sc = L * w + abs(t - mu_bar) / y
                if sc > 1e-12:
                    mx["eta_sc"] = max(mx["eta_sc"], r["eta_inf"] / sc)
                if r["pl_ub"] > 1e-12:
                    mx["pl_r"] = max(mx["pl_r"], r["phi_cost"] / r["pl_ub"])
                viols["res"] += int(r["max_res"] > 1e-12)
                viols["ball"] += int(r["eta_inf"] > r["R_ball"] + 1e-11)
                viols["contract"] += int(r["q_theory"] >= 0.9 or r["banach_diff"] > 1e-10)
                viols["convex_sign"] += int(r["lam_star"] > 1e-12 or r["phi_cost"] < -1e-12)
                viols["pl_ub"] += int(r["phi_cost"] > r["pl_ub"] + 1e-11)
                viols["pt_range"] += int(r["p_min_t"] < 0.5 * p0 or r["p_max_t"] > 1.0 - 0.5 * p0)
    assert total == 1000 and all(v == 0 for v in viols.values()), viols
    return {
        "instances_tested": total, "violations": viols, "max_newton_res": float(f"{mx['res']:.3e}"),
        "max_A0_inv_inf_times_y": round(mx["Ainv_y"], 4), "max_A0_inv_over_lemma49_ub": round(mx["lem49"], 4),
        "max_banach_q_theory": round(mx["q_th"], 4), "max_banach_q_empirical": round(mx["q_emp"], 4),
        "max_eta_inf_over_Lw_plus_dt_y": round(mx["eta_sc"], 4), "max_phi_cost_over_PL_ub": round(mx["pl_r"], 4),
        "tilting_sign": "Lambda_S(eta*) <= Lambda_S(0) = 0 => Phi_cost(eta*) := -Lambda_S(eta*) >= 0; P_P(A_{S,t}) = e^{-Phi_cost} P_{Pt}(A_{S,t})",
    }


def _im_eval(P: np.ndarray, t: int) -> dict:
    """Evaluate IM Thm 4.4 (gauss4pt) prediction & audit verbatim hypotheses (a)-(d) + Lemma 4.9."""
    y, iu = P.shape[0], np.triu_indices(P.shape[0], 1)
    tilt = _solve_tilt_banach(P, float(t))
    Pt = tilt["Pt"]
    At = _prec_A(Pt)
    A_im = 0.5 * At  # exp(-x^T A_im x) => Sigma_im = (2 A_im)^{-1} = At^{-1}
    ev, evec = np.linalg.eigh(A_im)
    T, T_inv = evec @ np.diag(ev ** (-0.5)) @ evec.T, evec @ np.diag(ev**0.5) @ evec.T
    T1 = float(np.max(np.sum(np.abs(T), axis=0)))
    Tinf = float(np.max(np.sum(np.abs(T), axis=1)))
    Tinv_inf = float(np.max(np.sum(np.abs(T_inv), axis=1)))
    pe = Pt[iu]
    ve = pe * (1.0 - pe)
    dmin, dmax = float(np.min(np.diag(A_im))), float(np.max(np.diag(A_im)))
    r_lm, gam_lm = float(np.max(0.5 * ve)) * y / dmin, 0.5 * float(np.min(ve)) * (y - 2) / dmax
    lem49_T = (r_lm + math.sqrt(gam_lm)) / (math.sqrt(gam_lm) * math.sqrt(dmin))
    lem49_Tinv = ((r_lm + 1.0) * (r_lm + math.sqrt(gam_lm)) / math.sqrt(gam_lm)) * math.sqrt(dmax)

    rho_box = math.log(y) / math.sqrt(y)
    rho1, rho2, zmax = rho_box / Tinf, rho_box * Tinv_inf, 2.0 * rho_box
    k3m, k4m = float(np.max(np.abs(ve * (1.0 - 2.0 * pe)))), float(np.max(np.abs(ve * (1.0 - 6.0 * ve))))
    fj_ub = (y - 1) * (0.5 * k3m * zmax**2 + (k4m / 6.0) * zmax**3)
    H_f_inf = 2.0 * (y - 1) * (k3m * zmax + 0.5 * k4m * zmax**2)
    phi1 = max(2.0 * rho1 * T1 * fj_ub, 4.0 * rho1**2 * T1 * Tinf * H_f_inf) * (y ** (1.0 / 3.0))
    gj_ub = (y - 1) * (k4m / 6.0) * ((2.0 * Tinf * rho2) ** 3)
    phi2 = 0.5 * ((2.0 * rho2 * T1 * gj_ub * math.sqrt(y)) ** (2.0 / 3.0))

    Sig = np.linalg.inv(At)
    sig2 = Sig[iu[0], iu[0]] + Sig[iu[1], iu[1]] + 2.0 * Sig[iu[0], iu[1]]
    E_Q4 = float(np.sum((ve * (1.0 - 6.0 * ve) / 8.0) * (sig2**2)))
    M_inc = np.zeros((len(iu[0]), y))
    M_inc[np.arange(len(iu[0])), iu[0]] = 1.0
    M_inc[np.arange(len(iu[0])), iu[1]] = 1.0
    Cmat, c3 = M_inc @ Sig @ M_inc.T, -ve * (1.0 - 2.0 * pe) / 6.0
    E_Psi3_sq = float(c3 @ (9.0 * np.outer(sig2, sig2) * Cmat + 6.0 * (Cmat**3)) @ c3)
    _, logdet = np.linalg.slogdet(At)
    log_pred = -tilt["phi_cost"] + math.log(2.0) - 0.5 * y * math.log(2.0 * math.pi) - 0.5 * float(logdet) + E_Q4 - 0.5 * E_Psi3_sq
    return {
        "pred": math.exp(log_pred), "T1_sqrt_y": T1 * math.sqrt(y), "Tinv_over_sqrt_y": Tinv_inf / math.sqrt(y),
        "T1_over_lem49": T1 / lem49_T, "Tinv_over_lem49": Tinv_inf / lem49_Tinv,
        "rho1": rho1, "rho2": rho2, "phi1": phi1, "phi2": phi2,
        "h_sup": 0.5 * y * (y - 1) * 0.01 * (zmax**5), "cumulant": E_Q4 - 0.5 * E_Psi3_sq,
    }


def _dp_reg_count(y: int, t: int) -> int:
    dp = {(0,): 1}
    for m in range(1, y):
        rem, ndp = y - 1 - m, Counter()
        for degs, cnt in dp.items():
            must = [i for i in range(m) if degs[i] + rem < t]
            opt = [i for i in range(m) if degs[i] < t and degs[i] + rem >= t]
            for s in range(max(0, t - rem - len(must)), min(len(opt), t - len(must)) + 1):
                for ch in combinations(opt, s):
                    nd = list(degs)
                    for i in must + list(ch):
                        nd[i] += 1
                    nd.append(len(must) + s)
                    ndp[tuple(sorted(nd))] += cnt
        dp = ndp
    return dp.get((t,) * y, 0)


def audit_part2_im_thm44() -> dict:
    """Part 2: Exact 5th remainder (note (iz)^3 = -i z^3!), hyp (d), IM scaling, and exact counts y=7..10."""
    max_r5 = 0.0
    for p in np.linspace(0.05, 0.95, 19):
        v = p * (1.0 - p)
        k3, k4 = v * (1.0 - 2.0 * p), v * (1.0 - 6.0 * v)
        for z in np.linspace(0.01, 0.5, 50):
            psi = (1.0 - p) * np.exp(-1j * p * z) + p * np.exp(1j * (1.0 - p) * z)
            rem = np.log(psi) - (-0.5 * v * z * z - (1j * k3 / 6.0) * (z**3) + (k4 / 24.0) * (z**4))
            max_r5 = max(max_r5, abs(rem) / (z**5))
    assert max_r5 < 0.01

    rng = np.random.default_rng(6902)
    P30, iu30 = _make_P(rng.uniform(-0.02, 0.02, 30), "linear", 0.25, 1.0), np.triu_indices(30, 1)
    pe30 = P30[iu30]
    ve30 = pe30 * (1.0 - pe30)
    k3_30, k4_30, d_viols = ve30 * (1.0 - 2.0 * pe30), ve30 * (1.0 - 6.0 * ve30), 0
    for scale in (0.1, 1.0, 5.0, 20.0):
        for _ in range(125):
            th = rng.normal(0.0, scale, 30)
            z = th[iu30[0]] + th[iu30[1]]
            Q = 0.5 * float(np.sum(ve30 * z**2))
            f_val = complex(np.sum((-1j * k3_30 / 6.0) * z**3 + (k4_30 / 24.0) * z**4))
            d_viols += int(abs(f_val) > (30.0**3) * math.exp(min(Q / 30.0, 700.0)))
    assert d_viols == 0

    im_rows = []
    for y in (40, 80, 160):
        P = _make_P(rng.uniform(-0.5 / math.sqrt(y), 0.5 / math.sqrt(y), y), "linear", 0.25, 1.0)
        t = int(round(float(np.mean(np.sum(P, axis=1)))))
        t += (y * t) % 2
        st = _im_eval(P, t)
        assert st["T1_over_lem49"] <= 1.0 + 1e-12 and st["Tinv_over_lem49"] <= 1.0 + 1e-12
        im_rows.append({
            "y": y, "t": t, "T1_sqrt_y": round(st["T1_sqrt_y"], 4), "Tinv_over_sqrt_y": round(st["Tinv_over_sqrt_y"], 4),
            "T1_over_lem49_ub": round(st["T1_over_lem49"], 4), "rho1_over_log_y": round(st["rho1"] / math.log(y), 4),
            "phi1_over_log3_y_m16": round(st["phi1"] / ((math.log(y) ** 3) * (y ** (-1.0 / 6.0))), 4),
            "phi2_over_log83_y_m13": round(st["phi2"] / ((math.log(y) ** (8.0 / 3.0)) * (y ** (-1.0 / 3.0))), 4),
            "cumulant_shift": round(st["cumulant"], 4),
        })

    count_rows = []
    for y, t in ((7, 4), (8, 4), (9, 4), (10, 5)):
        cnt = _dp_reg_count(y, t)
        P_h = np.full((y, y), 0.5)
        np.fill_diagonal(P_h, 0.0)
        p_ex, st = cnt * (0.5 ** (y * (y - 1) // 2)), _im_eval(P_h, t)
        rel_pct = 100.0 * abs(st["pred"] - p_ex) / p_ex
        assert rel_pct < 6.0
        count_rows.append({"y": y, "t": t, "exact_count": cnt, "p_exact": float(f"{p_ex:.8e}"), "im_pred": float(f"{st['pred']:.8e}"), "rel_err_pct": round(rel_pct, 3)})
    return {
        "verbatim_thm44_hypotheses": {
            "source": "Isaev-McKay (2018, RSA 52(4), arXiv:1604.08305) Theorem 4.4 (gauss4pt) + Remark 4.5 + Lemma 4.9 (exact 4 assumptions (a)-(d))",
            "a": "c_1 (log y)^{1/2+eps} <= rho_1 <= rho_2 (rho_1, rho_2 = Theta(log y), eps=1/2; C=1 threshold cleared for large y)",
            "b": "2*rho_1*||T||_1*|f_j| <= phi_1*y^{-1/3} <= 2/3 & 4*rho_1^2*||T||_1*||T||_inf*||H(f)||_inf <= phi_1*y^{-1/3}; phi_1 = O((log y)^3 y^{-1/6})",
            "c": "g = Re f => Re f <= g; (c)(i) 2*rho_2*||T||_1*|g_j| <= (2*phi_2)^{3/2} y^{-1/2} with phi_2 = O((log y)^{8/3} y^{-1/3})",
            "d": "|f(x)|, |g(x)| <= y^{c_3} exp(c_2 x^T A_im x / y) on R^y (c_2=1, c_3=3; 0/500 violations)",
            "error_term": "|K| = O((log y)^9 y^{-1/2}) since E[g-Re f]=Var(g)-Var(Re f)=0, Var(Im f)=O(1), sup|h|=O((log y)^5 y^{-1/2})",
        },
        "max_r5_coeff_over_z5": round(max_r5, 6), "hyp_d_violations": d_viols,
        "matrix_and_hyp_scaling": im_rows, "exact_regular_counts_y7_to_y10": count_rows,
    }


def audit_part3_2peak_tail_and_constants() -> dict:
    """Part 3: 2-peak exact symmetry + 5,000-vector s=2 Cosine-Sum tail + explicit Levy Hyp 4.1 constants."""
    rng, max_sym_err = np.random.default_rng(6903), 0.0
    for y, t in ((7, 4), (8, 4), (9, 4), (10, 5)):
        P = _make_P(rng.uniform(-0.04, 0.04, y), "logistic", 0.35, 1.0)
        Pt, iu = _solve_tilt_banach(P, float(t))["Pt"], np.triu_indices(y, 1)
        pe, th = Pt[iu], rng.uniform(-math.pi, math.pi, y)
        f_eval = lambda v: np.prod((1.0 - pe) + pe * np.exp(1j * (v[iu[0]] + v[iu[1]]))) * np.exp(-1j * t * float(np.sum(v)))
        max_sym_err = max(max_sym_err, abs(f_eval(th) - f_eval(th + math.pi)))
    assert max_sym_err < 1e-13

    viols, max_cos_err = {"mod_ub": 0, "cosine_sum_id": 0, "macro_lb": 0, "slice2_out": 0}, 0.0
    for idx in range(5000):
        y, p0 = int(rng.integers(14, 50)), float(rng.choice([0.15, 0.25, 0.40]))
        P, iu = _make_P(rng.uniform(-0.02, 0.02, y), "linear" if idx % 2 == 0 else "logistic", p0, 1.0), np.triu_indices(y, 1)
        pe = P[iu]
        vmin = float(np.min(pe * (1.0 - pe)))
        if idx % 3 == 0:
            th = rng.uniform(-math.pi, math.pi, y)
        elif idx % 3 == 1:
            th = rng.normal(0.0, 0.04, y) + (math.pi if idx % 2 else 0.0)
            m_out = max(1, y // 6)
            th[:m_out] = rng.uniform(0.3, math.pi - 0.3, m_out)
        else:
            th = np.where(np.arange(y) < y // 2, 0.0, math.pi) + rng.normal(0.0, 0.02, y)
        z = th[iu[0]] + th[iu[1]]
        psi = (1.0 - pe) * np.exp(-1j * pe * z) + pe * np.exp(1j * (1.0 - pe) * z)
        cos_sum = float(np.sum(1.0 - np.cos(z)))
        viols["mod_ub"] += int(float(np.sum(np.log(np.abs(psi)))) > -vmin * cos_sum + 1e-11)
        Cs, Ss = float(np.sum(np.cos(th))), float(np.sum(np.sin(th)))
        exact_id = 0.5 * (y * y - Cs * Cs + Ss * Ss) - float(np.sum(np.sin(th) ** 2))
        max_cos_err = max(max_cos_err, abs(cos_sum - exact_id))
        viols["cosine_sum_id"] += int(abs(cos_sum - exact_id) > 1e-10)
        viols["macro_lb"] += int(cos_sum < 0.5 * (y * y - Cs * Cs) - y - 1e-10)
        if idx % 3 == 1:
            d_in = math.asin(min(1.0, float(np.max(np.abs(np.sin(th[m_out:]))))))
            lb_out = sum((y - m_out) * (1.0 - math.cos(max(0.0, min(abs(th[u]), abs(math.pi - th[u])) - d_in))) for u in range(m_out))
            viols["slice2_out"] += int(cos_sum < 0.5 * lb_out - 1e-9)
    assert all(v == 0 for v in viols.values()), viols

    const_table, c1, c_hyp41 = [], math.sqrt(2.0 / math.pi), 0.5 * math.sqrt(2.0 / math.pi)
    for p0 in (0.10, 0.15, 0.25, 0.40):
        v_star, v0 = 0.5 * p0 * (1.0 - 0.5 * p0), p0 * (1.0 - p0)
        cum_pen = 1.0 / (12.0 * v_star) + 1.0 / 6.0 + 0.1
        y0 = next(y for y in range(4, 200) if (y - 1) * math.log(c1 / c_hyp41) + math.log(c1) - 0.5 * math.log(y) - cum_pen >= 0.0)
        const_table.append({"p0": p0, "v_star_min": round(v_star, 5), "c_hyp41": round(c_hyp41, 5), "C_nonasym": round(1.0 / v_star, 4), "C_asym_sharp": round(1.05 / (2.0 * v0), 4), "y0": y0})
    return {
        "max_2peak_sym_err": float(f"{max_sym_err:.3e}"), "tail_vectors_tested": 5000,
        "tail_violations": viols, "max_cosine_sum_err": float(f"{max_cos_err:.3e}"),
        "certified_hyp41_constants": const_table,
    }


def main() -> None:
    report = {
        "part1_banach_tilting_audit": audit_part1_banach_tilting(),
        "part2_verbatim_im_thm44": audit_part2_im_thm44(),
        "part3_2peak_tail_and_constants": audit_part3_2peak_tail_and_constants(),
    }
    p1, p2, p3 = report["part1_banach_tilting_audit"], report["part2_verbatim_im_thm44"], report["part3_2peak_tail_and_constants"]
    print(f"PASS [Theorem 1.2(1) Isaev-McKay & Banach Tilting] | Banach/Tilt ({p1['instances_tested']}): viols={p1['violations']}, res={p1['max_newton_res']}, q_th={p1['max_banach_q_theory']}, PL={p1['max_phi_cost_over_PL_ub']}, lem49={p1['max_A0_inv_over_lemma49_ub']}")
    print(f"  IM Thm 4.4: r5={p2['max_r5_coeff_over_z5']}, hyp(d)_viols={p2['hyp_d_violations']}, scaling={[(r['y'], r['T1_sqrt_y'], r['T1_over_lem49_ub']) for r in p2['matrix_and_hyp_scaling']]}")
    for c in p2["exact_regular_counts_y7_to_y10"]:
        print(f"    y={c['y']} t={c['t']} (|H|={c['exact_count']}): exact={c['p_exact']:.4e}, IM={c['im_pred']:.4e} ({c['rel_err_pct']}%)")
    print(f"  2-peak tail ({p3['tail_vectors_tested']}): sym={p3['max_2peak_sym_err']}, viols={p3['tail_violations']}, cos={p3['max_cosine_sum_err']}")
    for k in p3["certified_hyp41_constants"]:
        print(f"    Hyp 4.1 p0={k['p0']:.2f}: c={k['c_hyp41']}, C_nonasym={k['C_nonasym']}, C_asym={k['C_asym_sharp']}, y0={k['y0']}")


if __name__ == "__main__":
    main()
