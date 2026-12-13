"""Symbolic Wick derivation of the two-copy O(1) cumulant excess (Lemma 3.4(b)).

Constructs the exact asymptotic 4x4 block inverse of A_12^hom on (A, I_1, B', I_2),
derives Delta E[Q_4](x, p) and Delta E[Psi_3^2](x, p) from the Gaussian Wick
contractions, and verifies the 1/v_p cancellation through O(x^3) and the Taylor
expansion through O(x^4).
"""
from __future__ import annotations

import sympy as sp


def main() -> None:
    x, p = sp.symbols("x p")
    vp = p * (1 - p)

    # Centered Bernoulli cumulants kappa_3, kappa_4 and Taylor coefficients in f(theta).
    c3 = -vp * (1 - 2 * p) / 6
    c4 = vp * (1 - 6 * vp) / 24

    # 1. Exact asymptotic 4x4 block operators of y^{-1} A_12^hom on (A, I_1, B', I_2).
    # Normalized block-size weights G = diag(|A|, |I|, |B'|, |I|) / y.
    G = sp.diag(1 - x, x, 1 - x, x)

    # Zero-sum subspace operator Z(x) giving the O(1/y) same-vertex inverse.
    Z = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, x], [0, 0, 1, 0], [0, x, 0, 1]])
    Z_inv = sp.simplify(Z.inv())

    # Block-constant operator M(x) = v_p^{-1} O_hat_p on span(1_A, 1_{I_1}, 1_{B'}, 1_{I_2}).
    M = sp.Matrix([
        [2 - x, x, 0, 0],
        [1 - x, 1 + x, 0, 2 * x],
        [0, 0, 2 - x, x],
        [0, 2 * x, 1 - x, 1 + x],
    ])
    O_hat_p = vp * M
    O_hat_p_inv = sp.simplify(O_hat_p.inv())

    # Asymptotic O(1/y^2) distinct-vertex block inverse B_off = (G M)^{-1} - Z^{-1} G^{-1}.
    B_off = sp.simplify((G * M).inv() - Z_inv * G.inv())
    assert sp.simplify(Z_inv + B_off * G - M.inv()) == sp.zeros(4, 4)

    # 2. Edge-sum variances v_e = v_p * y * sigma_e^2 and quartic Wick contraction Delta E[Q_4].
    v_AA = sp.simplify(2 * Z_inv[0, 0])
    v_AI = sp.simplify(Z_inv[0, 0] + Z_inv[1, 1])
    v_II = sp.simplify(2 * (Z_inv[1, 1] + Z_inv[3, 3] + 2 * Z_inv[1, 3]))
    assert sp.simplify(v_AA - 2) == 0
    assert sp.simplify(v_AI - (1 + 1 / (1 - x**2))) == 0
    assert sp.simplify(v_II - 4 / (1 + x)) == 0

    # E[Q_4] = 3 * sum_e c_4 * sigma_e^4 with scaled edge counts / y^2:
    # (1-x)^2/2 on E(A,A), E(B',B'); x(1-x) on E(A,I), E(B',I); x^2/2 on E(I,I).
    E_Q4_single = sp.simplify(3 * c4 / vp**2 * (sp.Rational(1, 2) * v_AA**2))
    E_Q4_two = sp.simplify(
        3 * c4 / vp**2 * (
            (1 - x)**2 * v_AA**2
            + 2 * x * (1 - x) * v_AI**2
            + sp.Rational(1, 2) * x**2 * v_II**2
        )
    )
    delta_Q4 = sp.factor(sp.together(E_Q4_two - 2 * E_Q4_single))

    # 3. Cubic-squared Wick contractions and Delta E[Psi_3^2].
    # (a) 9-contraction: 9 * sum_{e,f} c_{3,e} c_{3,f} sigma_e^2 sigma_f^2 C_{ef}
    #     collapses to 9 * c_3^2 * v_p^{-2} * g_tilde^T G O_hat_p^{-1} g_tilde.
    g_A = sp.simplify((1 - x) * v_AA + x * v_AI)
    g_I = sp.simplify((1 - x) * v_AI + x * v_II)
    g_tilde = sp.Matrix([g_A, g_I, g_A, g_I])

    T9_two = sp.simplify(9 * c3**2 / vp**2 * (g_tilde.T * G * O_hat_p_inv * g_tilde)[0])
    # Cross-check against explicit same-vertex (Z^{-1}) + distinct-vertex (B_off) sum.
    T9_same = (
        2 * (1 - x) * g_A**2 * Z_inv[0, 0]
        + x * g_I**2 * (Z_inv[1, 1] + Z_inv[3, 3] + 2 * Z_inv[1, 3])
    )
    T9_dist = (g_tilde.T * G * B_off * G * g_tilde)[0]
    assert sp.simplify(T9_two - 9 * c3**2 / vp**3 * (T9_same + T9_dist)) == 0
    T9_single = sp.simplify(9 * c3**2 / vp**3 * (v_AA**2 * sp.Rational(1, 2)))

    # (b) 6-contraction: 6 * sum_{e,f} c_{3,e} c_{3,f} C_{ef}^3.
    # Only vertex-sharing pairs contribute at O(1); at u in I, edge phases
    # (theta_u, psi_u, theta_u + psi_u) have 3x3 scaled covariance C_I = L Z^{-1} L^T.
    L = sp.Matrix([[0, 1, 0, 0], [0, 0, 0, 1], [0, 1, 0, 1]])
    C_I = sp.simplify(L * Z_inv * L.T)
    mult_I = [1 - x, 1 - x, x]
    S6_I = sum(mult_I[r] * mult_I[s] * C_I[r, s]**3 for r in range(3) for s in range(3))

    T6_two = sp.simplify(6 * c3**2 / vp**3 * (2 * (1 - x) * Z_inv[0, 0]**3 + x * S6_I))
    T6_single = sp.simplify(6 * c3**2 / vp**3 * Z_inv[0, 0]**3)

    E_Psi3_sq_single = sp.simplify(T9_single + T6_single)
    delta_Psi3_sq = sp.factor(sp.together((T9_two + T6_two) - 2 * E_Psi3_sq_single))

    # 4. Exact verification against Proposition 2.2, Lemma 3.4(b), and Theorem 1.4(1).
    assert sp.simplify(E_Q4_single - (-(6 * p**2 - 6 * p + 1) / (4 * p * (p - 1)))) == 0
    assert sp.simplify(E_Psi3_sq_single - (-2 * (2 * p - 1)**2 / (3 * p * (p - 1)))) == 0

    lemma_Q4 = (
        -x**2 * (6 * p**2 - 6 * p + 1) * (x**3 - 2 * x**2 + 2 * x - 2)
        / (4 * p * (p - 1) * (x - 1) * (x + 1)**2)
    )
    lemma_Psi3_sq = (
        -x**2 * (2 * p - 1)**2 * (3 * x**6 - 11 * x**5 + 21 * x**4 + x**3 - 20 * x**2 + 12 * x + 6)
        / (6 * p * (p - 1) * (x - 1) * (x + 1)**3 * (x**2 - 2 * x - 1))
    )
    assert sp.simplify(delta_Q4 - lemma_Q4) == 0
    assert sp.simplify(delta_Psi3_sq - lemma_Psi3_sq) == 0

    combined = sp.simplify(delta_Q4 - sp.Rational(1, 2) * delta_Psi3_sq)
    lemma_combined = (
        (1 / vp) * x**4 * (7 + 8 * x - x**2) / (6 * (1 + x)**3 * (1 + 2 * x - x**2))
        - x**2 * (6 + 12 * x + 22 * x**2 + 7 * x**3 - 33 * x**4 - 5 * x**5 + 3 * x**6)
        / (6 * (1 - x) * (1 + x)**3 * (1 + 2 * x - x**2))
    )
    assert sp.simplify(combined - lemma_combined) == 0

    # Verify Taylor expansion through O(x^4) and 1/v_p cancellation through O(x^3).
    series_poly = sp.series(combined, x, 0, 5).removeO()
    expected = {
        0: sp.Integer(0),
        1: sp.Integer(0),
        2: sp.Integer(-1),
        3: sp.Integer(2),
        4: (-52 * p**2 + 52 * p - 7) / (6 * p * (p - 1)),
    }
    for deg, target in expected.items():
        actual = sp.simplify(series_poly.coeff(x, deg))
        assert sp.simplify(actual - target) == 0, f"Mismatch at x^{deg}: {actual} != {target}"

    print("Delta E[Q_4](x, p)      =", delta_Q4)
    print("Delta E[Psi_3^2](x, p)  =", delta_Psi3_sq)
    print("Combined Taylor (<=x^4) = -x^2 + 2*x^3 + (-52*p^2 + 52*p - 7)/(6*p*(p - 1))*x^4 + O(x^5)")
    print("ALL SYMBOLIC CUMULANT IDENTITIES VERIFIED (EXIT 0).")


if __name__ == "__main__":
    main()
