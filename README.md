# Sharp $\Omega(\sqrt{n})$ Regular Induced Subgraphs in Type-Based Random Graphs

> **Status: AI-Assisted Working Preprint (v0.1) — Open to Specialist Scrutiny & Corrections**
>
> **[Read / Download the Working Preprint (PDF)](./paper.pdf)**

Companion repository for the working preprint *"Sharp $\Omega(\sqrt{n})$ Regular Induced Subgraphs in Type-Based Random Graphs: Unconditional Resolution of Levy's Local Limit and Correlation Hypotheses"* by François Charroin.

## Main Results

- **Theorem 1.2 (Unconditional resolution of Levy's Hypotheses 4.1 & 4.3 up to $\kappa \le 0.25\,y$):** Exact inhomogeneous exponential tilting (via frozen-Jacobian Banach contraction and a Polyak–Łojasiewicz bound), Isaev–McKay complex-martingale saddle-point asymptotics, and a $2$-peak torus tail prove Levy's Hypothesis 4.1 verbatim. A $2\times 2$-block pre-whitener on $\mathbb{T}^{2y}$, exact convex coupling, Schur determinant factorization, $2$D Jacobi-theta Poisson summation, and a $4$-peak torus tail prove Hypothesis 4.3 across all linear overlaps $2 \le \kappa \le 0.25\,y$.
- **Theorem 1.3 (Sharp $\Omega(\sqrt{n})$ regular induced subgraphs):** A self-contained $2$-step Fourier–Bessel Range 3 bound yields $d^{-y/2}$ high-overlap decay ($d = y - \kappa$). Combined with inverse-probability-weighted counts on $J = \Theta(n^{1/4})$ disjoint slices, this gives $F(G) \ge c^*(p_0, L)\sqrt{n}$ with failure probability $\le \exp(-\Omega(n^{1/4}))$ — explicitly $c^*(0.25, 0.25) = 2.23149$ for $W_{0.25}$ and $c^*(0.25, 0.5) = 1.57790$ at slope $L = 0.5$ — alongside $F(G) \ge \sqrt{n}/\omega(n)$ a.a.s. on a single slice.
- **Theorem 1.4 (Exact $1/v_p$ cumulant cancellation & uniform-box ceiling diagnosis):** The limiting two-copy $O(1)$ cumulant excess satisfies $\Delta\mathbb{E}[Q_4] - \frac{1}{2}\Delta\mathbb{E}[\Psi_3^2] = -x^2 + 2x^3 + \frac{-52p^2+52p-7}{6p(p-1)}x^4 + O(x^5)$, cancelling all $1/v_p$ dependence through order $x^3$. Optimizing unfiltered uniform type boxes hits the exact typical-subset ceiling $C_{\mathrm{box}}(\alpha) = (6e/(\pi\alpha^2))^{1/4} = (6/(\pi e))^{1/4}\sqrt{e/\alpha} \approx 0.91554\sqrt{e/\alpha}$, diagnosing the obstructions to reaching $\sqrt{2e}$.

## Verification Scope

| Layer | Location | What Is Checked |
|---|---|---|
| Full asymptotic proofs | [`paper.pdf`](./paper.pdf) / [`paper/main.tex`](./paper/main.tex) | Prose mathematical proofs of Theorems 1.2–1.4 (not formalized end-to-end in Lean). |
| Lean 4 + Mathlib (`v4.33.1`) | [`lean4/LevyRegularLemmas.lean`](./lean4/LevyRegularLemmas.lean) | 5 substantive auxiliary formalizations (half-space Cosine-Sum inequality Lemma 4.1, 4-peak phase invariance, $1/v_p$ rational cumulant cancellation, 4D Schur analytic bound, $d=2$ Poisson-binomial corner) + 7 routine algebraic checks; zero sorrys, strictly standard axioms. |
| Symbolic & numerical audits | [`scripts/`](./scripts/) | Exact SymPy Wick derivation [`scripts/derive_two_copy_cumulants.py`](./scripts/derive_two_copy_cumulants.py) (referenced in `paper/main.tex`) plus reproducible Python/NumPy/SciPy/SymPy audits of tilting, Isaev–McKay bounds, 2D Jacobi-theta summation, Range 3 brute-force ($y=5..7$), and $c^*(p_0, L)$ constants. |

## Reproducing the Audits

Requires Python 3.10+ (`numpy`, `scipy`, `sympy`) and Lean 4 (`v4.33.1` via `elan`):

```bash
# Run the symbolic derivation and all numerical verification scripts from the repository root
python scripts/derive_two_copy_cumulants.py
python scripts/audit_hyp41_tilted_llt.py
python scripts/audit_hyp41_isaev_mckay.py
python scripts/audit_hyp43_correlation_and_cumulants.py
python scripts/audit_hyp43_bivariate_poisson.py
python scripts/audit_slice_optimization_and_box_ceiling.py
python scripts/audit_range3_and_sqrt_n_constants.py

# Build the standalone Lean 4 + Mathlib auxiliary module
cd lean4 && lake exe cache get && lake build
```

## AI Assistance Disclosure & License

This work was developed by the author using an AI-assisted mathematical research workflow powered by Gemini 4 Neon, which contributed substantially to exploring proof strategies, deriving intermediate estimates, drafting the manuscript, implementing the audit scripts, and writing the Lean 4 formalizations. While the auxiliary identities above are machine-checked in Lean 4 and intermediate bounds are audited computationally, the full asymptotic arguments in `paper.pdf` remain prose proofs; specialist scrutiny, GitHub issues, pull requests, and counterexamples are warmly welcomed.

The code and Lean 4 formalization in this repository are released under the [MIT License](./LICENSE). The manuscript (`paper.pdf`, `paper/main.tex`, and figures) remains Copyright © 2026 François Charroin.
