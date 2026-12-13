import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Tactic

/-!
# Sharp $\Omega(\sqrt{n})$ Regular Induced Subgraphs in Type-Based Random Graphs (Lean 4 + Mathlib)

Formal Lean 4 + Mathlib (`v4.33.1`) verification of twelve supporting algebraic and trigonometric
identities (including a complete formalization of Lemma 4.1) underlying our unconditional resolution
of Levy's Hypotheses 4.1 & 4.3 (`arXiv:2608.08169`) and our sharp-order $\Omega(\sqrt{n})$ regular
induced subgraph lower bound in $\mathcal{G}(n, W)$:

1. `tilting_cost_nonneg`
2. `tilting_cost_pl_quad_ub`
3. `two_peak_phase_invariance`
4. `four_peak_phase_invariance`
5. `two_copy_tilting_convex_ub`
6. `poisson_2d_det_cancel_schur4d`
7. `two_copy_cumulant_vp_cancel`
8. `cosine_sum_halfspace_lb`
9. `range3_two_step_d2_corner`
10. `typical_overlap_w2_cancel`
11. `disjoint_slice_pz_amplify`
12. `box_vs_conj13_ratio_d1_dom`
-/

open scoped BigOperators

namespace LevyRegular

/-! ### Theorem 1: Tilting Log-Partition Normalization, Sign, and Per-Edge Convexity -/

/-- The inhomogeneous tilting log-partition functional on a finite vertex set $\alpha$. -/
noncomputable def LambdaS {α : Type*} [Fintype α] [DecidableEq α]
    (p : α → α → ℝ) (t : ℝ) (η : α → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ u : α, ∑ v : α,
      (if u ≠ v then Real.log (1 - p u v + p u v * Real.exp (-(η u + η v))) else 0)
    + t * ∑ u : α, η u

/-- Theorem 1: $\Lambda_S(0) = 0$; hence any global minimizer $\eta^*$ satisfies
$\Lambda_S(\eta^*) \le 0$ and $\Phi_{\mathrm{cost}}(\eta^*) := -\Lambda_S(\eta^*) \ge 0$;
moreover every single-edge log-partition term obeys the convexity lower bound
$\ln(1 - p + p e^{-s}) \ge -p s$. -/
theorem tilting_cost_nonneg {α : Type*} [Fintype α] [DecidableEq α]
    (p : α → α → ℝ) (t : ℝ) (η_star : α → ℝ)
    (hmin : ∀ η : α → ℝ, LambdaS p t η_star ≤ LambdaS p t η)
    (p_e s : ℝ) (hp0 : 0 < p_e) (hp1 : p_e < 1) :
    LambdaS p t (fun _ => 0) = 0 ∧
    LambdaS p t η_star ≤ 0 ∧
    0 ≤ -LambdaS p t η_star ∧
    0 < 1 - p_e + p_e * Real.exp (-s) ∧
    -p_e * s ≤ Real.log (1 - p_e + p_e * Real.exp (-s)) := by
  have hzero : LambdaS p t (fun _ => 0) = 0 := by
    unfold LambdaS
    simp
  have hle : LambdaS p t η_star ≤ 0 := by
    rw [← hzero]
    exact hmin (fun _ => 0)
  have hcost : 0 ≤ -LambdaS p t η_star := by linarith
  have hpos : 0 < 1 - p_e + p_e * Real.exp (-s) := by
    have hexp : 0 < Real.exp (-s) := Real.exp_pos (-s)
    nlinarith
  have hlog : -p_e * s ≤ Real.log (1 - p_e + p_e * Real.exp (-s)) := by
    have h1 : 1 + p_e * s ≤ Real.exp (p_e * s) := by
      have := Real.add_one_le_exp (p_e * s)
      linarith
    have h2 : 1 - (1 - p_e) * s ≤ Real.exp (-(1 - p_e) * s) := by
      have := Real.add_one_le_exp (-(1 - p_e) * s)
      linarith
    have hcomb : (1 : ℝ) ≤ (1 - p_e) * Real.exp (p_e * s) + p_e * Real.exp (-(1 - p_e) * s) := by
      have hlin : (1 - p_e) * (1 + p_e * s) + p_e * (1 - (1 - p_e) * s) = 1 := by ring
      nlinarith
    have hfac : (1 - p_e) * Real.exp (p_e * s) + p_e * Real.exp (-(1 - p_e) * s) =
        Real.exp (p_e * s) * (1 - p_e + p_e * Real.exp (-s)) := by
      have hexp_split : Real.exp (-(1 - p_e) * s) = Real.exp (p_e * s) * Real.exp (-s) := by
        rw [← Real.exp_add]
        congr 1; ring
      rw [hexp_split]
      ring
    have hexp_le : Real.exp (-p_e * s) ≤ 1 - p_e + p_e * Real.exp (-s) := by
      have hmul : Real.exp (-p_e * s) * 1 ≤
          Real.exp (-p_e * s) * (Real.exp (p_e * s) * (1 - p_e + p_e * Real.exp (-s))) := by
        apply mul_le_mul_of_nonneg_left
        · rw [← hfac]; exact hcomb
        · exact le_of_lt (Real.exp_pos _)
      have hcancel : Real.exp (-p_e * s) * Real.exp (p_e * s) = 1 := by
        rw [← Real.exp_add]
        have : -p_e * s + p_e * s = 0 := by ring
        rw [this, Real.exp_zero]
      calc Real.exp (-p_e * s) = Real.exp (-p_e * s) * 1 := by ring
        _ ≤ Real.exp (-p_e * s) * (Real.exp (p_e * s) * (1 - p_e + p_e * Real.exp (-s))) := hmul
        _ = (Real.exp (-p_e * s) * Real.exp (p_e * s)) * (1 - p_e + p_e * Real.exp (-s)) := by ring
        _ = 1 - p_e + p_e * Real.exp (-s) := by rw [hcancel, one_mul]
    calc -p_e * s = Real.log (Real.exp (-p_e * s)) := (Real.log_exp _).symm
      _ ≤ Real.log (1 - p_e + p_e * Real.exp (-s)) := Real.log_le_log (Real.exp_pos _) hexp_le
  exact ⟨hzero, hle, hcost, hpos, hlog⟩

/-! ### Theorem 2: Non-Asymptotic Polyak--Łojasiewicz Quadratic Cost Upper Bound -/

/-- Theorem 2: Under $\mu$-strong convexity along the segment $[0, \eta^*]$ with $\Lambda(0) = 0$
and $\mu = \tilde{v}_{\min}(y - 2) > 0$, the tilting cost obeys
$\Phi_{\mathrm{cost}}(\eta^*) = -\Lambda(\eta^*) \le \frac{1}{2\tilde{v}_{\min}(y-2)} \|g_0\|_2^2$. -/
theorem tilting_cost_pl_quad_ub {α : Type*} [Fintype α]
    (v_min : ℝ) (y : ℕ) (hv : 0 < v_min) (hy : 3 ≤ y)
    (g0 η_star : α → ℝ) (Λ : (α → ℝ) → ℝ)
    (hΛ0 : Λ (fun _ => 0) = 0)
    (hsc : Λ (fun _ => 0) + ∑ u : α, g0 u * η_star u +
        (v_min * ((y : ℝ) - 2) / 2) * ∑ u : α, (η_star u) ^ 2 ≤ Λ η_star) :
    0 < v_min * ((y : ℝ) - 2) ∧
    -Λ η_star ≤ (1 / (2 * v_min * ((y : ℝ) - 2))) * ∑ u : α, (g0 u) ^ 2 := by
  have hyR : (3 : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy
  set μ : ℝ := v_min * ((y : ℝ) - 2)
  have hμ : 0 < μ := by
    apply mul_pos hv
    linarith
  have hsq : 0 ≤ ∑ u : α, (μ * η_star u + g0 u) ^ 2 :=
    Finset.sum_nonneg (fun u _ => sq_nonneg _)
  have hexp : ∑ u : α, (μ * η_star u + g0 u) ^ 2 =
      μ ^ 2 * ∑ u : α, (η_star u) ^ 2 + 2 * μ * ∑ u : α, g0 u * η_star u +
        ∑ u : α, (g0 u) ^ 2 := by
    have hpt : ∀ u : α, (μ * η_star u + g0 u) ^ 2 =
        μ ^ 2 * (η_star u) ^ 2 + 2 * μ * (g0 u * η_star u) + (g0 u) ^ 2 := by
      intro u; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hquad : -(∑ u : α, g0 u * η_star u + (μ / 2) * ∑ u : α, (η_star u) ^ 2) ≤
      (1 / (2 * μ)) * ∑ u : α, (g0 u) ^ 2 := by
    rw [hexp] at hsq
    have h2μ : 0 < 2 * μ := by linarith
    have hmul : (2 * μ) * (-(∑ u : α, g0 u * η_star u + (μ / 2) * ∑ u : α, (η_star u) ^ 2)) ≤
        ∑ u : α, (g0 u) ^ 2 := by
      nlinarith
    have hdiv := div_le_div_of_nonneg_right hmul (le_of_lt h2μ)
    have hsimp : (2 * μ) * (-(∑ u : α, g0 u * η_star u + (μ / 2) * ∑ u : α, (η_star u) ^ 2)) /
        (2 * μ) = -(∑ u : α, g0 u * η_star u + (μ / 2) * ∑ u : α, (η_star u) ^ 2) :=
      mul_div_cancel_left₀ _ (ne_of_gt h2μ)
    rw [hsimp] at hdiv
    simpa [one_div, div_eq_mul_inv, mul_comm] using hdiv
  rw [hΛ0, zero_add] at hsc
  refine ⟨hμ, ?_⟩
  have h1 : -Λ η_star ≤ -(∑ u : α, g0 u * η_star u + (μ / 2) * ∑ u : α, (η_star u) ^ 2) := by
    linarith
  have h2 : (1 / (2 * μ)) * ∑ u : α, (g0 u) ^ 2 =
      (1 / (2 * v_min * ((y : ℝ) - 2))) * ∑ u : α, (g0 u) ^ 2 := by
    dsimp only [μ]
    ring
  linarith

/-! ### Theorem 3: Single-Copy 2-Peak Phase Invariance and Hypothesis 4.1 Exponent Dominance -/

private lemma cexp_nat_two_pi_I (k : ℕ) :
    Complex.exp ((k : ℂ) * (2 * Real.pi * Complex.I)) = 1 := by
  rw [Complex.exp_nat_mul, Complex.exp_two_pi_mul_I, one_pow]

/-- Theorem 3: Whenever $2 \mid y t$, the single-copy shift $\theta \mapsto \theta + \pi\mathbf{1}_S$
preserves every edge phase $e^{i(\theta_u+\theta_v)}$ and the global degree phase
$e^{-it\sum_{u \in S}\theta_u}$; moreover, whenever $2c \le c_1$ and $\sqrt{y} \le c_1 2^{y-1}$,
$(c/\sqrt{y})^{y-1} \le (c_1/\sqrt{y})^y$ (yielding Hypothesis 4.1 verbatim). -/
theorem two_peak_phase_invariance (y t : ℕ) (heven : 2 ∣ y * t) (θ : Fin y → ℝ)
    (u v : Fin y) (c c1 : ℝ) (hc : 0 < c) (hc1 : 2 * c ≤ c1)
    (hy : 1 ≤ y) (hdom : Real.sqrt (y : ℝ) ≤ c1 * (2 : ℝ) ^ (y - 1)) :
    Complex.exp (Complex.I * (((θ u + Real.pi) + (θ v + Real.pi) : ℝ) : ℂ)) =
      Complex.exp (Complex.I * (((θ u + θ v : ℝ) : ℂ))) ∧
    Complex.exp (-Complex.I * (t : ℂ) * ((∑ w : Fin y, (θ w + Real.pi) : ℝ) : ℂ)) =
      Complex.exp (-Complex.I * (t : ℂ) * ((∑ w : Fin y, θ w : ℝ) : ℂ)) ∧
    (c / Real.sqrt (y : ℝ)) ^ (y - 1) ≤ (c1 / Real.sqrt (y : ℝ)) ^ y := by
  have hedge : Complex.exp (Complex.I * (((θ u + Real.pi) + (θ v + Real.pi) : ℝ) : ℂ)) =
      Complex.exp (Complex.I * (((θ u + θ v : ℝ) : ℂ))) := by
    have harg : Complex.I * (((θ u + Real.pi) + (θ v + Real.pi) : ℝ) : ℂ) =
        Complex.I * (((θ u + θ v : ℝ) : ℂ)) + 2 * Real.pi * Complex.I := by
      push_cast; ring
    rw [harg, Complex.exp_add, Complex.exp_two_pi_mul_I, mul_one]
  have hdeg : Complex.exp (-Complex.I * (t : ℂ) * ((∑ w : Fin y, (θ w + Real.pi) : ℝ) : ℂ)) =
      Complex.exp (-Complex.I * (t : ℂ) * ((∑ w : Fin y, θ w : ℝ) : ℂ)) := by
    rcases heven with ⟨m, hm⟩
    set Sθ : ℝ := ∑ w : Fin y, θ w
    have hsum : ∑ w : Fin y, (θ w + Real.pi) = Sθ + (y : ℝ) * Real.pi := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum]
    have hyt : (y : ℂ) * (t : ℂ) = 2 * (m : ℂ) := by exact_mod_cast hm
    have harg : -Complex.I * (t : ℂ) * ((Sθ + (y : ℝ) * Real.pi : ℝ) : ℂ) =
        -Complex.I * (t : ℂ) * (Sθ : ℂ) - (m : ℂ) * (2 * Real.pi * Complex.I) := by
      push_cast
      calc -Complex.I * (t : ℂ) * ((Sθ : ℂ) + (y : ℂ) * ↑Real.pi)
          = -Complex.I * (t : ℂ) * (Sθ : ℂ) -
              ((y : ℂ) * (t : ℂ)) * (↑Real.pi * Complex.I) := by ring
        _ = -Complex.I * (t : ℂ) * (Sθ : ℂ) -
              (2 * (m : ℂ)) * (↑Real.pi * Complex.I) := by rw [hyt]
        _ = -Complex.I * (t : ℂ) * (Sθ : ℂ) -
              (m : ℂ) * (2 * ↑Real.pi * Complex.I) := by ring
    rw [harg, Complex.exp_sub, cexp_nat_two_pi_I, div_one]
  have hexp_dom : (c / Real.sqrt (y : ℝ)) ^ (y - 1) ≤ (c1 / Real.sqrt (y : ℝ)) ^ y := by
    have hypos : (0 : ℝ) < (y : ℝ) := by exact_mod_cast hy
    have hsqpos : 0 < Real.sqrt (y : ℝ) := Real.sqrt_pos.mpr hypos
    have hratio : (1 : ℝ) ≤ c1 * (2 : ℝ) ^ (y - 1) / Real.sqrt (y : ℝ) :=
      (one_le_div hsqpos).mpr hdom
    have hbase : 0 ≤ 2 * c / Real.sqrt (y : ℝ) := by positivity
    have hpow_le : (2 * c / Real.sqrt (y : ℝ)) ^ (y - 1) ≤ (c1 / Real.sqrt (y : ℝ)) ^ (y - 1) := by
      apply pow_le_pow_left₀ hbase
      exact div_le_div_of_nonneg_right hc1 (le_of_lt hsqpos)
    have hpow_split : (2 * c / Real.sqrt (y : ℝ)) ^ (y - 1) =
        (2 : ℝ) ^ (y - 1) * (c / Real.sqrt (y : ℝ)) ^ (y - 1) := by
      rw [← mul_pow]
      congr 1; ring
    have hc1_nonneg : 0 ≤ c1 / Real.sqrt (y : ℝ) := by
      have : 0 ≤ c1 := by linarith
      exact div_nonneg this (le_of_lt hsqpos)
    have hy_eq : y = (y - 1) + 1 := (Nat.sub_add_cancel hy).symm
    calc (c / Real.sqrt (y : ℝ)) ^ (y - 1)
        = 1 * (c / Real.sqrt (y : ℝ)) ^ (y - 1) := (one_mul _).symm
      _ ≤ (c1 * (2 : ℝ) ^ (y - 1) / Real.sqrt (y : ℝ)) * (c / Real.sqrt (y : ℝ)) ^ (y - 1) := by
          apply mul_le_mul_of_nonneg_right hratio (pow_nonneg (by positivity) _)
      _ = (c1 / Real.sqrt (y : ℝ)) * ((2 : ℝ) ^ (y - 1) * (c / Real.sqrt (y : ℝ)) ^ (y - 1)) := by ring
      _ = (c1 / Real.sqrt (y : ℝ)) * (2 * c / Real.sqrt (y : ℝ)) ^ (y - 1) := by rw [hpow_split]
      _ ≤ (c1 / Real.sqrt (y : ℝ)) * (c1 / Real.sqrt (y : ℝ)) ^ (y - 1) :=
          mul_le_mul_of_nonneg_left hpow_le hc1_nonneg
      _ = (c1 / Real.sqrt (y : ℝ)) ^ ((y - 1) + 1) := by rw [pow_succ']
      _ = (c1 / Real.sqrt (y : ℝ)) ^ y := by rw [← hy_eq]
  exact ⟨hedge, hdeg, hexp_dom⟩

/-! ### Theorem 4: Exact 2-Copy 4-Peak Phase Invariance for ALL Overlap Parities -/

/-- Theorem 4: Whenever $2 \mid y t_1$ and $2 \mid y t_2$, for every shift pair
$(\sigma_1, \sigma_2) \in \mathbb{N}^2$, shifting
$(\theta, \psi) \mapsto (\theta + \sigma_1\pi\mathbf{1}, \psi + \sigma_2\pi\mathbf{1})$ preserves
every edge phase in $E_1, E_2, E_I$ and the joint degree phase identically (independently of the
overlap size $\kappa$). -/
theorem four_peak_phase_invariance (y t1 t2 σ1 σ2 : ℕ)
    (he1 : 2 ∣ y * t1) (he2 : 2 ∣ y * t2)
    (θ ψ : Fin y → ℝ) (u v : Fin y) :
    let θ' : Fin y → ℝ := fun w => θ w + (σ1 : ℝ) * Real.pi
    let ψ' : Fin y → ℝ := fun w => ψ w + (σ2 : ℝ) * Real.pi
    Complex.exp (Complex.I * ((θ' u + θ' v : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((θ u + θ v : ℝ) : ℂ)) ∧
    Complex.exp (Complex.I * ((ψ' u + ψ' v : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((ψ u + ψ v : ℝ) : ℂ)) ∧
    Complex.exp (Complex.I * ((θ' u + θ' v + ψ' u + ψ' v : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((θ u + θ v + ψ u + ψ v : ℝ) : ℂ)) ∧
    Complex.exp (-Complex.I * ((t1 : ℂ) * ((∑ w : Fin y, θ' w : ℝ) : ℂ) +
        (t2 : ℂ) * ((∑ w : Fin y, ψ' w : ℝ) : ℂ))) =
      Complex.exp (-Complex.I * ((t1 : ℂ) * ((∑ w : Fin y, θ w : ℝ) : ℂ) +
        (t2 : ℂ) * ((∑ w : Fin y, ψ w : ℝ) : ℂ))) := by
  dsimp only
  have hE1 : Complex.exp (Complex.I *
      (((θ u + (σ1 : ℝ) * Real.pi) + (θ v + (σ1 : ℝ) * Real.pi) : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((θ u + θ v : ℝ) : ℂ)) := by
    have harg : Complex.I * (((θ u + (σ1 : ℝ) * Real.pi) + (θ v + (σ1 : ℝ) * Real.pi) : ℝ) : ℂ) =
        Complex.I * ((θ u + θ v : ℝ) : ℂ) + (σ1 : ℂ) * (2 * Real.pi * Complex.I) := by
      push_cast; ring
    rw [harg, Complex.exp_add, cexp_nat_two_pi_I, mul_one]
  have hE2 : Complex.exp (Complex.I *
      (((ψ u + (σ2 : ℝ) * Real.pi) + (ψ v + (σ2 : ℝ) * Real.pi) : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((ψ u + ψ v : ℝ) : ℂ)) := by
    have harg : Complex.I * (((ψ u + (σ2 : ℝ) * Real.pi) + (ψ v + (σ2 : ℝ) * Real.pi) : ℝ) : ℂ) =
        Complex.I * ((ψ u + ψ v : ℝ) : ℂ) + (σ2 : ℂ) * (2 * Real.pi * Complex.I) := by
      push_cast; ring
    rw [harg, Complex.exp_add, cexp_nat_two_pi_I, mul_one]
  have hEI : Complex.exp (Complex.I *
      (((θ u + (σ1 : ℝ) * Real.pi) + (θ v + (σ1 : ℝ) * Real.pi) +
        (ψ u + (σ2 : ℝ) * Real.pi) + (ψ v + (σ2 : ℝ) * Real.pi) : ℝ) : ℂ)) =
      Complex.exp (Complex.I * ((θ u + θ v + ψ u + ψ v : ℝ) : ℂ)) := by
    have harg : Complex.I * (((θ u + (σ1 : ℝ) * Real.pi) + (θ v + (σ1 : ℝ) * Real.pi) +
          (ψ u + (σ2 : ℝ) * Real.pi) + (ψ v + (σ2 : ℝ) * Real.pi) : ℝ) : ℂ) =
        Complex.I * ((θ u + θ v + ψ u + ψ v : ℝ) : ℂ) +
          (((σ1 + σ2 : ℕ) : ℂ)) * (2 * Real.pi * Complex.I) := by
      push_cast; ring
    rw [harg, Complex.exp_add, cexp_nat_two_pi_I, mul_one]
  have hdeg : Complex.exp (-Complex.I * ((t1 : ℂ) * ((∑ w : Fin y, (θ w + (σ1 : ℝ) * Real.pi) : ℝ) : ℂ) +
      (t2 : ℂ) * ((∑ w : Fin y, (ψ w + (σ2 : ℝ) * Real.pi) : ℝ) : ℂ))) =
      Complex.exp (-Complex.I * ((t1 : ℂ) * ((∑ w : Fin y, θ w : ℝ) : ℂ) +
      (t2 : ℂ) * ((∑ w : Fin y, ψ w : ℝ) : ℂ))) := by
    rcases he1 with ⟨m1, hm1⟩
    rcases he2 with ⟨m2, hm2⟩
    set Sθ : ℝ := ∑ w : Fin y, θ w
    set Sψ : ℝ := ∑ w : Fin y, ψ w
    have hs1 : ∑ w : Fin y, (θ w + (σ1 : ℝ) * Real.pi) =
        Sθ + (y : ℝ) * ((σ1 : ℝ) * Real.pi) := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hs2 : ∑ w : Fin y, (ψ w + (σ2 : ℝ) * Real.pi) =
        Sψ + (y : ℝ) * ((σ2 : ℝ) * Real.pi) := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hs1, hs2]
    have hyt1 : (y : ℂ) * (t1 : ℂ) = 2 * (m1 : ℂ) := by exact_mod_cast hm1
    have hyt2 : (y : ℂ) * (t2 : ℂ) = 2 * (m2 : ℂ) := by exact_mod_cast hm2
    have harg : -Complex.I * ((t1 : ℂ) * ((Sθ + (y : ℝ) * ((σ1 : ℝ) * Real.pi) : ℝ) : ℂ) +
          (t2 : ℂ) * ((Sψ + (y : ℝ) * ((σ2 : ℝ) * Real.pi) : ℝ) : ℂ)) =
        -Complex.I * ((t1 : ℂ) * (Sθ : ℂ) + (t2 : ℂ) * (Sψ : ℂ)) -
          (((σ1 * m1 + σ2 * m2 : ℕ) : ℂ)) * (2 * Real.pi * Complex.I) := by
      push_cast
      calc -Complex.I * ((t1 : ℂ) * ((Sθ : ℂ) + (y : ℂ) * ((σ1 : ℂ) * ↑Real.pi)) +
              (t2 : ℂ) * ((Sψ : ℂ) + (y : ℂ) * ((σ2 : ℂ) * ↑Real.pi)))
          = -Complex.I * ((t1 : ℂ) * (Sθ : ℂ) + (t2 : ℂ) * (Sψ : ℂ)) -
              ((σ1 : ℂ) * ((y : ℂ) * (t1 : ℂ)) + (σ2 : ℂ) * ((y : ℂ) * (t2 : ℂ))) *
                (↑Real.pi * Complex.I) := by ring
        _ = -Complex.I * ((t1 : ℂ) * (Sθ : ℂ) + (t2 : ℂ) * (Sψ : ℂ)) -
              ((σ1 : ℂ) * (2 * (m1 : ℂ)) + (σ2 : ℂ) * (2 * (m2 : ℂ))) *
                (↑Real.pi * Complex.I) := by rw [hyt1, hyt2]
        _ = -Complex.I * ((t1 : ℂ) * (Sθ : ℂ) + (t2 : ℂ) * (Sψ : ℂ)) -
              ((σ1 : ℂ) * (m1 : ℂ) + (σ2 : ℂ) * (m2 : ℂ)) *
                (2 * ↑Real.pi * Complex.I) := by ring
    rw [harg, Complex.exp_sub, cexp_nat_two_pi_I, div_one]
  exact ⟨hE1, hE2, hEI, hdeg⟩

/-! ### Theorem 5: Exact Non-Asymptotic 2-Copy Convex Coupling Inequality -/

/-- Theorem 5: Global optimality $\Lambda_{12}(\eta_{12}^*) \le \Lambda_{12}(\eta_1^*, \eta_2^*)$
cancels $E_1$, $E_2$, and both linear terms identically, yielding the exact non-asymptotic bound
$\Lambda_{12}(\eta_{12}^*) - \Lambda_1(\eta_1^*) - \Lambda_2(\eta_2^*) \le \sum_{e \in E_I} h_{p_e}(s_{1,e}, s_{2,e})$
with zero $y^2 w^3$ error. -/
theorem two_copy_tilting_convex_ub {ι : Type*}
    (E1 E2 EI : Finset ι) (p s1 s2 : ι → ℝ) (L1 L2 Λ12_opt : ℝ)
    (hp : ∀ e ∈ EI, 0 < p e ∧ p e < 1)
    (hopt : Λ12_opt ≤
      (∑ e ∈ E1, Real.log (1 - p e + p e * Real.exp (-s1 e))) +
      (∑ e ∈ E2, Real.log (1 - p e + p e * Real.exp (-s2 e))) +
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-(s1 e + s2 e)))) + L1 + L2) :
    let Λ1 := (∑ e ∈ E1, Real.log (1 - p e + p e * Real.exp (-s1 e))) +
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-s1 e))) + L1
    let Λ2 := (∑ e ∈ E2, Real.log (1 - p e + p e * Real.exp (-s2 e))) +
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-s2 e))) + L2
    Λ12_opt - Λ1 - Λ2 ≤
      ∑ e ∈ EI, Real.log ((1 - p e + p e * Real.exp (-(s1 e + s2 e))) /
        ((1 - p e + p e * Real.exp (-s1 e)) * (1 - p e + p e * Real.exp (-s2 e)))) := by
  dsimp only
  have hsum_eq :
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-(s1 e + s2 e)))) -
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-s1 e))) -
      (∑ e ∈ EI, Real.log (1 - p e + p e * Real.exp (-s2 e))) =
      ∑ e ∈ EI, Real.log ((1 - p e + p e * Real.exp (-(s1 e + s2 e))) /
        ((1 - p e + p e * Real.exp (-s1 e)) * (1 - p e + p e * Real.exp (-s2 e)))) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun e he => ?_)
    have ⟨hp0, hp1⟩ := hp e he
    have hz1 : 0 < 1 - p e + p e * Real.exp (-s1 e) := by
      have := Real.exp_pos (-s1 e); nlinarith
    have hz2 : 0 < 1 - p e + p e * Real.exp (-s2 e) := by
      have := Real.exp_pos (-s2 e); nlinarith
    have hz12 : 0 < 1 - p e + p e * Real.exp (-(s1 e + s2 e)) := by
      have := Real.exp_pos (-(s1 e + s2 e)); nlinarith
    rw [Real.log_div (ne_of_gt hz12) (ne_of_gt (mul_pos hz1 hz2)),
      Real.log_mul (ne_of_gt hz1) (ne_of_gt hz2)]
    ring
  linarith

/-! ### Theorem 6: 2D Poisson $(1-\rho^2)^{\pm 1/2}$ Cancellation, Cross-Term Absorption, and 4D Schur Bound -/

/-- Theorem 6: On the $(0,0)$ Poisson mode, $(1-\rho^2)^{-1/2}(1-\rho^2)^{1/2} = 1$ identically;
completing the square absorbs any mixed degree-type cross-term $a b \le \frac{\varepsilon}{2}a^2 + \frac{1}{2\varepsilon}b^2$;
and the exact 4D Schur factor satisfies $1 - x^2(2-x)^2 = 1 - 4x^2 + 4x^3 - x^4$ with
$-\frac{1}{2}\ln(1 - x^2(2-x)^2) \le 2x^2$ and $(1 - x^2(2-x)^2)^{-1/2} \le e^{2x^2}$ on $[0, 1/4]$. -/
theorem poisson_2d_det_cancel_schur4d (ρ a b ε x : ℝ)
    (hρ : |ρ| < 1) (hε : 0 < ε) (hx0 : 0 ≤ x) (hx4 : x ≤ 1 / 4) :
    ((1 - ρ ^ 2) ^ (-(1 / 2 : ℝ))) * ((1 - ρ ^ 2) ^ (1 / 2 : ℝ)) = 1 ∧
    a * b ≤ (ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2 ∧
    1 - x ^ 2 * (2 - x) ^ 2 = 1 - 4 * x ^ 2 + 4 * x ^ 3 - x ^ 4 ∧
    -(1 / 2 : ℝ) * Real.log (1 - x ^ 2 * (2 - x) ^ 2) ≤ 2 * x ^ 2 ∧
    (1 - x ^ 2 * (2 - x) ^ 2) ^ (-(1 / 2 : ℝ)) ≤ Real.exp (2 * x ^ 2) := by
  have h1ρ : 0 < 1 - ρ ^ 2 := by
    have hsq : ρ ^ 2 < 1 := by
      rw [abs_lt] at hρ
      nlinarith
    linarith
  have hcancel : ((1 - ρ ^ 2) ^ (-(1 / 2 : ℝ))) * ((1 - ρ ^ 2) ^ (1 / 2 : ℝ)) = 1 := by
    rw [← Real.rpow_add h1ρ]
    norm_num
  have hcs : a * b ≤ (ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2 := by
    have hsq : 0 ≤ (ε * a - b) ^ 2 := sq_nonneg _
    have hmul : (2 * ε) * (a * b) ≤ (2 * ε) * ((ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2) := by
      have hne : ε ≠ 0 := ne_of_gt hε
      have hsimp : (2 * ε) * ((ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2) = ε ^ 2 * a ^ 2 + b ^ 2 := by
        field_simp
      rw [hsimp]
      nlinarith
    exact le_of_mul_le_mul_left hmul (by linarith)
  have hpoly : 1 - x ^ 2 * (2 - x) ^ 2 = 1 - 4 * x ^ 2 + 4 * x ^ 3 - x ^ 4 := by ring
  have hDpos : 0 < 1 - x ^ 2 * (2 - x) ^ 2 := by
    have h1 : x * (2 - x) ≤ 1 / 2 := by nlinarith
    have h2 : 0 ≤ x * (2 - x) := by nlinarith
    have hsq : x ^ 2 * (2 - x) ^ 2 = (x * (2 - x)) ^ 2 := by ring
    nlinarith [sq_nonneg (x * (2 - x))]
  have hlog : -(1 / 2 : ℝ) * Real.log (1 - x ^ 2 * (2 - x) ^ 2) ≤ 2 * x ^ 2 := by
    have h1 : (1 : ℝ) + 4 * x ^ 2 + 8 * x ^ 4 ≤ Real.exp (4 * x ^ 2) := by
      have hsum := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 4 * x ^ 2 by positivity) 3
      simp [Finset.sum_range_succ, Nat.factorial] at hsum
      linarith
    have hprod_ge : (1 : ℝ) ≤ (1 - x ^ 2 * (2 - x) ^ 2) * (1 + 4 * x ^ 2 + 8 * x ^ 4) := by
      have hident : (1 - x ^ 2 * (2 - x) ^ 2) * (1 + 4 * x ^ 2 + 8 * x ^ 4) - 1 =
          x ^ 3 * (4 - 9 * x) + x ^ 5 * (16 - 36 * x) + 8 * x ^ 7 * (4 - x) := by ring
      have ht1 : 0 ≤ x ^ 3 * (4 - 9 * x) := by
        have hx3 : 0 ≤ x ^ 3 := pow_nonneg hx0 3
        nlinarith
      have ht2 : 0 ≤ x ^ 5 * (16 - 36 * x) := by
        have hx5 : 0 ≤ x ^ 5 := pow_nonneg hx0 5
        nlinarith
      have ht3 : 0 ≤ 8 * x ^ 7 * (4 - x) := by
        have hx7 : 0 ≤ x ^ 7 := pow_nonneg hx0 7
        nlinarith
      linarith
    have hmul_exp : (1 : ℝ) ≤ (1 - x ^ 2 * (2 - x) ^ 2) * Real.exp (4 * x ^ 2) :=
      le_trans hprod_ge (mul_le_mul_of_nonneg_left h1 (le_of_lt hDpos))
    have hexp_le : Real.exp (-4 * x ^ 2) ≤ 1 - x ^ 2 * (2 - x) ^ 2 := by
      have hpos_e : 0 < Real.exp (-4 * x ^ 2) := Real.exp_pos _
      have hm := mul_le_mul_of_nonneg_left hmul_exp (le_of_lt hpos_e)
      have hc : Real.exp (-4 * x ^ 2) * Real.exp (4 * x ^ 2) = 1 := by
        rw [← Real.exp_add]
        have : -4 * x ^ 2 + 4 * x ^ 2 = 0 := by ring
        rw [this, Real.exp_zero]
      calc Real.exp (-4 * x ^ 2) = Real.exp (-4 * x ^ 2) * 1 := by ring
        _ ≤ Real.exp (-4 * x ^ 2) * ((1 - x ^ 2 * (2 - x) ^ 2) * Real.exp (4 * x ^ 2)) := hm
        _ = (1 - x ^ 2 * (2 - x) ^ 2) * (Real.exp (-4 * x ^ 2) * Real.exp (4 * x ^ 2)) := by ring
        _ = 1 - x ^ 2 * (2 - x) ^ 2 := by rw [hc, mul_one]
    have hlog_ge : -4 * x ^ 2 ≤ Real.log (1 - x ^ 2 * (2 - x) ^ 2) := by
      calc -4 * x ^ 2 = Real.log (Real.exp (-4 * x ^ 2)) := (Real.log_exp _).symm
        _ ≤ Real.log (1 - x ^ 2 * (2 - x) ^ 2) := Real.log_le_log (Real.exp_pos _) hexp_le
    linarith
  have hrpow : (1 - x ^ 2 * (2 - x) ^ 2) ^ (-(1 / 2 : ℝ)) ≤ Real.exp (2 * x ^ 2) := by
    rw [Real.rpow_def_of_pos hDpos]
    apply Real.exp_le_exp.mpr
    linarith
  exact ⟨hcancel, hcs, hpoly, hlog, hrpow⟩

/-! ### Theorem 7: Exact Two-Copy $t = 2$ Cumulant $1/v_p$-Cancellation (Theorem 3(1)) -/

/-- Exact limiting quartic cumulant excess $\Delta\mathbb{E}[Q_4](x, p)$. -/
noncomputable def deltaQ4 (x p : ℝ) : ℝ :=
  -(x ^ 2 * (6 * p ^ 2 - 6 * p + 1) * (x ^ 3 - 2 * x ^ 2 + 2 * x - 2)) /
    (4 * p * (p - 1) * (x - 1) * (x + 1) ^ 2)

/-- Exact limiting cubic-squared cumulant excess $\Delta\mathbb{E}[\Psi_3^2](x, p)$. -/
noncomputable def deltaPsi3Sq (x p : ℝ) : ℝ :=
  -(x ^ 2 * (2 * p - 1) ^ 2 *
      (3 * x ^ 6 - 11 * x ^ 5 + 21 * x ^ 4 + x ^ 3 - 20 * x ^ 2 + 12 * x + 6)) /
    (6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1))

/-- Theorem 7: For every $p \notin \{0, 1\}$ and $x \notin \{-1, 1, 1 \pm \sqrt{2}\}$, the exact
two-copy $O(1)$ cumulant excess satisfies
$\Delta\mathbb{E}[Q_4] - \frac{1}{2}\Delta\mathbb{E}[\Psi_3^2] = -x^2 + 2x^3 + \frac{-52p^2+52p-7}{6p(p-1)}x^4 + O(x^5)$,
with zero linear $O(x)$ term and exact $1/v_p$-cancellation through order $x^3$. -/
theorem two_copy_cumulant_vp_cancel (x p : ℝ)
    (hp0 : p ≠ 0) (hp1 : p - 1 ≠ 0)
    (hx1 : x - 1 ≠ 0) (hx2 : x + 1 ≠ 0) (hx3 : x ^ 2 - 2 * x - 1 ≠ 0) :
    deltaQ4 x p - (1 / 2 : ℝ) * deltaPsi3Sq x p =
      -(x ^ 2) + 2 * x ^ 3 + ((-52 * p ^ 2 + 52 * p - 7) / (6 * p * (p - 1))) * x ^ 4 +
      x ^ 5 * (52 * p ^ 2 * x ^ 5 - 12 * p ^ 2 * x ^ 4 - 257 * p ^ 2 * x ^ 3 -
        143 * p ^ 2 * x ^ 2 + 207 * p ^ 2 * x + 141 * p ^ 2 -
        52 * p * x ^ 5 + 12 * p * x ^ 4 + 257 * p * x ^ 3 +
        143 * p * x ^ 2 - 207 * p * x - 141 * p +
        7 * x ^ 5 - 35 * x ^ 3 - 29 * x ^ 2 + 30 * x + 27) /
        (6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)) := by
  unfold deltaQ4 deltaPsi3Sq
  set D : ℝ := 12 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)
  have hD : D ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hp0) hp1) hx1)
      (pow_ne_zero 3 hx2)) hx3
  have hd1 : 4 * p * (p - 1) * (x - 1) * (x + 1) ^ 2 ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hp0) hp1) hx1)
      (pow_ne_zero 2 hx2)
  have hd2 : 6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hp0) hp1) hx1)
      (pow_ne_zero 3 hx2)) hx3
  have hd3 : 6 * p * (p - 1) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (by norm_num) hp0) hp1
  have hD1 : D = (4 * p * (p - 1) * (x - 1) * (x + 1) ^ 2) *
      (3 * (x + 1) * (x ^ 2 - 2 * x - 1)) := by dsimp [D]; ring
  have hD2 : D = (6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)) * 2 := by
    dsimp [D]; ring
  have hD3 : D = (6 * p * (p - 1)) * (2 * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)) := by
    dsimp [D]; ring
  apply mul_right_cancel₀ hD
  have ht1 : -(x ^ 2 * (6 * p ^ 2 - 6 * p + 1) * (x ^ 3 - 2 * x ^ 2 + 2 * x - 2)) /
      (4 * p * (p - 1) * (x - 1) * (x + 1) ^ 2) * D =
      -(x ^ 2 * (6 * p ^ 2 - 6 * p + 1) * (x ^ 3 - 2 * x ^ 2 + 2 * x - 2)) *
        (3 * (x + 1) * (x ^ 2 - 2 * x - 1)) := by
    rw [hD1, ← mul_assoc, div_mul_cancel₀ _ hd1]
  have ht2 : (1 / 2 : ℝ) * (-(x ^ 2 * (2 * p - 1) ^ 2 *
      (3 * x ^ 6 - 11 * x ^ 5 + 21 * x ^ 4 + x ^ 3 - 20 * x ^ 2 + 12 * x + 6)) /
      (6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1))) * D =
      -(x ^ 2 * (2 * p - 1) ^ 2 *
        (3 * x ^ 6 - 11 * x ^ 5 + 21 * x ^ 4 + x ^ 3 - 20 * x ^ 2 + 12 * x + 6)) := by
    rw [hD2]
    have haux : ∀ a b : ℝ, b ≠ 0 → (1 / 2 : ℝ) * (a / b) * (b * 2) = a := by
      intro a b hb
      calc (1 / 2 : ℝ) * (a / b) * (b * 2) = (a / b * b) * ((1 / 2 : ℝ) * 2) := by ring
        _ = a * ((1 / 2 : ℝ) * 2) := by rw [div_mul_cancel₀ _ hb]
        _ = a := by ring
    exact haux _ _ hd2
  have ht3 : (-52 * p ^ 2 + 52 * p - 7) / (6 * p * (p - 1)) * x ^ 4 * D =
      (-52 * p ^ 2 + 52 * p - 7) * x ^ 4 * (2 * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)) := by
    rw [hD3]
    have haux : ∀ a b c q : ℝ, b ≠ 0 → a / b * c * (b * q) = a * c * q := by
      intro a b c q hb
      calc a / b * c * (b * q) = (a / b * b) * (c * q) := by ring
        _ = a * (c * q) := by rw [div_mul_cancel₀ _ hb]
        _ = a * c * q := by ring
    exact haux _ _ _ _ hd3
  have ht4 : x ^ 5 * (52 * p ^ 2 * x ^ 5 - 12 * p ^ 2 * x ^ 4 - 257 * p ^ 2 * x ^ 3 -
        143 * p ^ 2 * x ^ 2 + 207 * p ^ 2 * x + 141 * p ^ 2 -
        52 * p * x ^ 5 + 12 * p * x ^ 4 + 257 * p * x ^ 3 +
        143 * p * x ^ 2 - 207 * p * x - 141 * p +
        7 * x ^ 5 - 35 * x ^ 3 - 29 * x ^ 2 + 30 * x + 27) /
      (6 * p * (p - 1) * (x - 1) * (x + 1) ^ 3 * (x ^ 2 - 2 * x - 1)) * D =
      x ^ 5 * (52 * p ^ 2 * x ^ 5 - 12 * p ^ 2 * x ^ 4 - 257 * p ^ 2 * x ^ 3 -
        143 * p ^ 2 * x ^ 2 + 207 * p ^ 2 * x + 141 * p ^ 2 -
        52 * p * x ^ 5 + 12 * p * x ^ 4 + 257 * p * x ^ 3 +
        143 * p * x ^ 2 - 207 * p * x - 141 * p +
        7 * x ^ 5 - 35 * x ^ 3 - 29 * x ^ 2 + 30 * x + 27) * 2 := by
    rw [hD2, ← mul_assoc, div_mul_cancel₀ _ hd2]
  rw [sub_mul, add_mul, add_mul, ht1, ht2, ht3, ht4]
  dsimp [D]
  ring

/-! ### Theorem 8: Half-Space Cosine-Sum Inequality (Lemma 4.1) -/

/-- Theorem 8: For every integer $d \ge 2$ and every $\theta \in \mathbb{R}^d$ in the half-space
$C(\theta) = \sum_{a=1}^d \cos\theta_a \ge 0$,
$\sum_{a < b}(1 - \cos(\theta_a + \theta_b)) \ge \frac{d - 2}{2}\sum_{a=1}^d (1 - \cos\theta_a)$. -/
theorem cosine_sum_halfspace_lb (d : ℕ) (hd : 2 ≤ d) (θ : Fin d → ℝ)
    (hC : 0 ≤ ∑ a : Fin d, Real.cos (θ a)) :
    (((d : ℝ) - 2) / 2) * ∑ a : Fin d, (1 - Real.cos (θ a)) ≤
      ∑ a : Fin d, ∑ b ∈ Finset.univ.filter (fun b : Fin d => a < b),
        (1 - Real.cos (θ a + θ b)) := by
  set C : ℝ := ∑ a : Fin d, Real.cos (θ a)
  set S : ℝ := ∑ a : Fin d, Real.sin (θ a)
  set Q2 : ℝ := ∑ a : Fin d, (Real.cos (θ a)) ^ 2
  set L : ℝ := ∑ a : Fin d, ∑ b ∈ Finset.univ.filter (fun b : Fin d => a < b),
      (1 - Real.cos (θ a + θ b))
  have hfull : ∑ a : Fin d, ∑ b : Fin d, (1 - Real.cos (θ a + θ b)) =
      (d : ℝ) ^ 2 - C ^ 2 + S ^ 2 := by
    have hpt : ∀ a b : Fin d, 1 - Real.cos (θ a + θ b) =
        1 - Real.cos (θ a) * Real.cos (θ b) + Real.sin (θ a) * Real.sin (θ b) := by
      intro a b; rw [Real.cos_add]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h1 : ∑ _a : Fin d, ∑ _b : Fin d, (1 : ℝ) = (d : ℝ) ^ 2 := by
      simp [sq]
    have h2 : ∑ a : Fin d, ∑ b : Fin d, Real.cos (θ a) * Real.cos (θ b) = C ^ 2 := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [Finset.mul_sum]
    have h3 : ∑ a : Fin d, ∑ b : Fin d, Real.sin (θ a) * Real.sin (θ b) = S ^ 2 := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [Finset.mul_sum]
    rw [h1, h2, h3]
  have hdiag : ∑ a : Fin d, (1 - Real.cos (θ a + θ a)) = 2 * ((d : ℝ) - Q2) := by
    have hpt : ∀ a : Fin d, 1 - Real.cos (θ a + θ a) = 2 * (1 - (Real.cos (θ a)) ^ 2) := by
      intro a
      rw [← two_mul, Real.cos_two_mul]
      ring
    simp_rw [hpt, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    rfl
  have hsym : 2 * L = (∑ a : Fin d, ∑ b : Fin d, (1 - Real.cos (θ a + θ b))) -
      ∑ a : Fin d, (1 - Real.cos (θ a + θ a)) := by
    have hsplit : ∀ a : Fin d, ∑ b : Fin d, (1 - Real.cos (θ a + θ b)) =
        (∑ b ∈ Finset.univ.filter (fun b : Fin d => a < b), (1 - Real.cos (θ a + θ b))) +
        (∑ b ∈ Finset.univ.filter (fun b : Fin d => b < a), (1 - Real.cos (θ a + θ b))) +
        (1 - Real.cos (θ a + θ a)) := by
      intro a
      have h1 := (Finset.sum_filter_add_sum_filter_not (s := Finset.univ)
        (p := fun b : Fin d => a < b) (f := fun b => 1 - Real.cos (θ a + θ b))).symm
      rw [h1]
      have h2 := (Finset.sum_filter_add_sum_filter_not
        (s := Finset.univ.filter (fun b : Fin d => ¬a < b))
        (p := fun b : Fin d => b < a) (f := fun b => 1 - Real.cos (θ a + θ b))).symm
      rw [h2]
      have hlt_eq : (Finset.univ.filter (fun b : Fin d => ¬a < b)).filter (fun b => b < a) =
          Finset.univ.filter (fun b : Fin d => b < a) := by
        ext b; simp only [Finset.mem_filter, Finset.mem_univ, true_and, and_iff_right_iff_imp]
        intro hba; exact not_lt.mpr (le_of_lt hba)
      have heq_eq : (Finset.univ.filter (fun b : Fin d => ¬a < b)).filter (fun b => ¬b < a) =
          {a} := by
        ext b
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        constructor
        · intro ⟨h1, h2⟩; exact le_antisymm (not_lt.mp h1) (not_lt.mp h2)
        · intro h; subst h; exact ⟨lt_irrefl _, lt_irrefl _⟩
      rw [hlt_eq, heq_eq, Finset.sum_singleton]
      ring
    have hlow : ∑ a : Fin d, ∑ b ∈ Finset.univ.filter (fun b : Fin d => b < a),
        (1 - Real.cos (θ a + θ b)) = L := by
      dsimp only [L]
      rw [Finset.sum_sigma', Finset.sum_sigma']
      refine Finset.sum_bij (fun p _ => ⟨p.2, p.1⟩) ?_ ?_ ?_ ?_
      · intro p hp
        simp only [Finset.mem_sigma, Finset.mem_univ, Finset.mem_filter, true_and] at hp ⊢
        exact hp
      · intro p1 _ p2 _ h
        cases p1; cases p2; simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
        obtain ⟨h1, h2⟩ := h; subst h1; subst h2; rfl
      · intro q hq
        refine ⟨⟨q.2, q.1⟩, ?_, rfl⟩
        simp only [Finset.mem_sigma, Finset.mem_univ, Finset.mem_filter, true_and] at hq ⊢
        exact hq
      · intro p _
        dsimp only
        rw [add_comm (θ p.1) (θ p.2)]
    symm
    calc (∑ a : Fin d, ∑ b : Fin d, (1 - Real.cos (θ a + θ b))) -
          ∑ a : Fin d, (1 - Real.cos (θ a + θ a))
        = (∑ a : Fin d, ((∑ b ∈ Finset.univ.filter (fun b : Fin d => a < b),
              (1 - Real.cos (θ a + θ b))) +
            (∑ b ∈ Finset.univ.filter (fun b : Fin d => b < a),
              (1 - Real.cos (θ a + θ b))) + (1 - Real.cos (θ a + θ a)))) -
          ∑ a : Fin d, (1 - Real.cos (θ a + θ a)) := by
            congr 1; exact Finset.sum_congr rfl (fun a _ => hsplit a)
      _ = L + L := by
          simp_rw [Finset.sum_add_distrib]
          rw [hlow]; ring
      _ = 2 * L := by ring
  have hcs : C ^ 2 ≤ (d : ℝ) * Q2 := by
    have hnn : 0 ≤ ∑ a : Fin d, ∑ b : Fin d, (Real.cos (θ a) - Real.cos (θ b)) ^ 2 :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
    have hexp_cs : ∑ a : Fin d, ∑ b : Fin d, (Real.cos (θ a) - Real.cos (θ b)) ^ 2 =
        2 * ((d : ℝ) * Q2 - C ^ 2) := by
      have hpt : ∀ a b : Fin d, (Real.cos (θ a) - Real.cos (θ b)) ^ 2 =
          (Real.cos (θ a)) ^ 2 - 2 * (Real.cos (θ a) * Real.cos (θ b)) + (Real.cos (θ b)) ^ 2 := by
        intro a b; ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib]
      have ha : ∑ a : Fin d, ∑ _b : Fin d, (Real.cos (θ a)) ^ 2 = (d : ℝ) * Q2 := by
        simp [Q2, Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
      have hb : ∑ _a : Fin d, ∑ b : Fin d, (Real.cos (θ b)) ^ 2 = (d : ℝ) * Q2 := by
        simp [Q2, Finset.sum_const, nsmul_eq_mul]
      have hab : ∑ a : Fin d, ∑ b : Fin d, 2 * (Real.cos (θ a) * Real.cos (θ b)) = 2 * C ^ 2 := by
        simp_rw [← Finset.mul_sum]
        rw [sq, Finset.sum_mul]
      rw [ha, hb, hab]
      ring
    linarith
  have hCle : C ≤ (d : ℝ) := by
    calc C = ∑ a : Fin d, Real.cos (θ a) := rfl
      _ ≤ ∑ _a : Fin d, (1 : ℝ) := Finset.sum_le_sum (fun a _ => Real.cos_le_one _)
      _ = (d : ℝ) := by simp
  have hdR : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hdpos : (0 : ℝ) < (d : ℝ) := by linarith
  have hrhs_sum : ∑ a : Fin d, (1 - Real.cos (θ a)) = (d : ℝ) - C := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one]
  rw [hrhs_sum]
  have h2L : 2 * L = (d : ℝ) ^ 2 - C ^ 2 + S ^ 2 - 2 * ((d : ℝ) - Q2) := by
    rw [hsym, hfull, hdiag]
  have hkey : 0 ≤ (d : ℝ) * (2 * L - ((d : ℝ) - 2) * ((d : ℝ) - C)) := by
    rw [h2L]
    have hident : (d : ℝ) * ((d : ℝ) ^ 2 - C ^ 2 + S ^ 2 - 2 * ((d : ℝ) - Q2) -
        ((d : ℝ) - 2) * ((d : ℝ) - C)) =
        (d : ℝ) * S ^ 2 + 2 * ((d : ℝ) * Q2 - C ^ 2) + C * ((d : ℝ) - 2) * ((d : ℝ) - C) := by
      ring
    rw [hident]
    have ht1 : 0 ≤ (d : ℝ) * S ^ 2 := mul_nonneg (le_of_lt hdpos) (sq_nonneg S)
    have ht2 : 0 ≤ 2 * ((d : ℝ) * Q2 - C ^ 2) := by linarith
    have ht3 : 0 ≤ C * ((d : ℝ) - 2) * ((d : ℝ) - C) :=
      mul_nonneg (mul_nonneg hC (by linarith)) (by linarith)
    linarith
  have h2diff : 0 ≤ 2 * L - ((d : ℝ) - 2) * ((d : ℝ) - C) :=
    nonneg_of_mul_nonneg_right hkey hdpos
  linarith

/-! ### Theorem 9: 2-Step Range 3 Exponent Structure and Exact $d = 2$ Corner Bound -/

/-- Theorem 9: In the self-contained 2-step Range 3 bound, the $d$ internal factors and $y - d$
independent boundary factors combine to exponent $y$ ($a^d b^{y-d} \le C^y$); and for the $d = 2$
corner, every $p_1, p_2 \in [p_0, 1 - p_0]$ ($0 < p_0 \le 1/2$) satisfy
$\max_m \mathbb{P}(\mathrm{Ber}(p_1)+\mathrm{Ber}(p_2)=m) \le p_0^2 + (1 - p_0)^2 \le 1 - p_0$. -/
theorem range3_two_step_d2_corner (y d : ℕ) (hdy : d ≤ y) (a b C p0 p1 p2 : ℝ)
    (ha0 : 0 ≤ a) (hb0 : 0 ≤ b) (haC : a ≤ C) (hbC : b ≤ C)
    (hp0_pos : 0 < p0) (hp0_half : p0 ≤ 1 / 2)
    (hp1_lo : p0 ≤ p1) (hp1_hi : p1 ≤ 1 - p0)
    (hp2_lo : p0 ≤ p2) (hp2_hi : p2 ≤ 1 - p0) :
    a ^ d * b ^ (y - d) ≤ C ^ y ∧
    max ((1 - p1) * (1 - p2)) (max (p1 * (1 - p2) + (1 - p1) * p2) (p1 * p2)) ≤
      p0 ^ 2 + (1 - p0) ^ 2 ∧
    p0 ^ 2 + (1 - p0) ^ 2 ≤ 1 - p0 := by
  have hprod : a ^ d * b ^ (y - d) ≤ C ^ y := by
    have hC0 : 0 ≤ C := le_trans ha0 haC
    calc a ^ d * b ^ (y - d)
        ≤ C ^ d * C ^ (y - d) :=
          mul_le_mul (pow_le_pow_left₀ ha0 haC d) (pow_le_pow_left₀ hb0 hbC (y - d))
            (pow_nonneg hb0 _) (pow_nonneg hC0 _)
      _ = C ^ (d + (y - d)) := (pow_add C d (y - d)).symm
      _ = C ^ y := by rw [Nat.add_sub_of_le hdy]
  have hm0 : (1 - p1) * (1 - p2) ≤ p0 ^ 2 + (1 - p0) ^ 2 := by nlinarith
  have hm2 : p1 * p2 ≤ p0 ^ 2 + (1 - p0) ^ 2 := by nlinarith
  have hm1 : p1 * (1 - p2) + (1 - p1) * p2 ≤ p0 ^ 2 + (1 - p0) ^ 2 := by
    have hdiff : (p0 ^ 2 + (1 - p0) ^ 2) - (p1 * (1 - p2) + (1 - p1) * p2) =
        2 * ((1 / 2 - p0) ^ 2 + (p1 - 1 / 2) * (p2 - 1 / 2)) := by ring
    have ha : -(1 / 2 - p0) ≤ p1 - 1 / 2 ∧ p1 - 1 / 2 ≤ 1 / 2 - p0 := by constructor <;> linarith
    have hb : -(1 / 2 - p0) ≤ p2 - 1 / 2 ∧ p2 - 1 / 2 ≤ 1 / 2 - p0 := by constructor <;> linarith
    have hab : -((1 / 2 - p0) ^ 2) ≤ (p1 - 1 / 2) * (p2 - 1 / 2) := by nlinarith
    linarith
  have hmax : max ((1 - p1) * (1 - p2)) (max (p1 * (1 - p2) + (1 - p1) * p2) (p1 * p2)) ≤
      p0 ^ 2 + (1 - p0) ^ 2 :=
    max_le hm0 (max_le hm1 hm2)
  have hle : p0 ^ 2 + (1 - p0) ^ 2 ≤ 1 - p0 := by nlinarith
  exact ⟨hprod, hmax, hle⟩

/-! ### Theorem 10: Exact $w^2$-Cancellation and Range 3 $d = 1$ Margin Identity -/

/-- Theorem 10: At typical overlap $\kappa_{\mathrm{typ}} = y^2 / (n w)$, the slice width $w$ cancels
identically in $\kappa_{\mathrm{typ}}^2 w^2 = y^4 / n^2$; and for every $p_0 \in (0, 1/2)$ and
$T_0 > 0$, the Range 3 $d = 1$ margin satisfies $\ln((1 - p_0) T_0) - \ln T_0 = \ln(1 - p_0) < 0$. -/
theorem typical_overlap_w2_cancel (y n w p0 T0 : ℝ)
    (hn : n ≠ 0) (hw : w ≠ 0) (hp0 : 0 < p0) (hp1 : p0 < 1) (hT0 : 0 < T0) :
    (y ^ 2 / (n * w)) ^ 2 * w ^ 2 = y ^ 4 / n ^ 2 ∧
    Real.log ((1 - p0) * T0) - Real.log T0 = Real.log (1 - p0) ∧
    Real.log (1 - p0) < 0 := by
  have hcancel : (y ^ 2 / (n * w)) ^ 2 * w ^ 2 = y ^ 4 / n ^ 2 := by
    field_simp
  have h1p : 0 < 1 - p0 := by linarith
  have hmargin : Real.log ((1 - p0) * T0) - Real.log T0 = Real.log (1 - p0) := by
    rw [Real.log_mul (ne_of_gt h1p) (ne_of_gt hT0)]
    ring
  have hneg : Real.log (1 - p0) < 0 := Real.log_neg h1p (by linarith)
  exact ⟨hcancel, hmargin, hneg⟩

/-! ### Theorem 11: Disjoint-Slice Paley--Zygmund Amplification & Popoviciu $\sqrt{v_0}$-Cancellation -/

/-- Theorem 11: Scalar amplification bound $(1 - q_0)^J \le e^{-J q_0}$ for $q_0 \in [0, 1]$,
and the radical identity evaluating $\exp(\frac{1}{2}(1 + \phi(\gamma; v_0)))$ at
$\gamma = 2\sqrt{v_0}/L$ to $(2e/\pi)^{1/4} L^{-1/2}$ (the $p_0 \to 1/2^-$ upper envelope of
$c^*(p_0, L)$). -/
theorem disjoint_slice_pz_amplify (q0 v0 L : ℝ) (J : ℕ)
    (hq0 : 0 ≤ q0) (hq1 : q0 ≤ 1) (hv0 : 0 < v0) (hL : 0 < L) :
    (1 - q0) ^ J ≤ Real.exp (-(J : ℝ) * q0) ∧
    Real.exp (-(J : ℝ) * q0) ≤ 1 ∧
    let γ_star := 2 * Real.sqrt v0 / L
    (γ_star / Real.sqrt (2 * Real.pi * v0)) * Real.exp (-(L ^ 2 * γ_star ^ 2) / (8 * v0)) =
      Real.sqrt (2 / (Real.pi * Real.exp 1)) / L ∧
    Real.sqrt (Real.exp 1 * ((γ_star / Real.sqrt (2 * Real.pi * v0)) *
        Real.exp (-(L ^ 2 * γ_star ^ 2) / (8 * v0)))) =
      (2 * Real.exp 1 / Real.pi) ^ (1 / 4 : ℝ) * L ^ (-(1 / 2 : ℝ)) := by
  have hamp : (1 - q0) ^ J ≤ Real.exp (-(J : ℝ) * q0) := by
    have h1 : 1 - q0 ≤ Real.exp (-q0) := by
      have := Real.add_one_le_exp (-q0); linarith
    calc (1 - q0) ^ J ≤ (Real.exp (-q0)) ^ J := pow_le_pow_left₀ (by linarith) h1 J
      _ = Real.exp ((J : ℝ) * (-q0)) := (Real.exp_nat_mul (-q0) J).symm
      _ = Real.exp (-(J : ℝ) * q0) := by congr 1; ring
  have hexp_le1 : Real.exp (-(J : ℝ) * q0) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have hJ : (0 : ℝ) ≤ (J : ℝ) := Nat.cast_nonneg J
    nlinarith
  dsimp only
  have hpi : 0 < Real.pi := Real.pi_pos
  have he1 : 0 < Real.exp 1 := Real.exp_pos 1
  have hsqv : 0 < Real.sqrt v0 := Real.sqrt_pos.mpr hv0
  have hsqv_sq : (Real.sqrt v0) ^ 2 = v0 := Real.sq_sqrt (le_of_lt hv0)
  have hexp_arg : -(L ^ 2 * (2 * Real.sqrt v0 / L) ^ 2) / (8 * v0) = -(1 / 2 : ℝ) := by
    have hneL : L ≠ 0 := ne_of_gt hL
    have hnev : v0 ≠ 0 := ne_of_gt hv0
    field_simp
    rw [hsqv_sq]
    ring
  have hfirst : (2 * Real.sqrt v0 / L / Real.sqrt (2 * Real.pi * v0)) *
      Real.exp (-(L ^ 2 * (2 * Real.sqrt v0 / L) ^ 2) / (8 * v0)) =
      Real.sqrt (2 / (Real.pi * Real.exp 1)) / L := by
    rw [hexp_arg]
    have hsq_split : Real.sqrt (2 * Real.pi * v0) = Real.sqrt (2 * Real.pi) * Real.sqrt v0 :=
      Real.sqrt_mul (by positivity) v0
    have hsq_e : Real.exp (-(1 / 2 : ℝ)) = (Real.sqrt (Real.exp 1))⁻¹ := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_neg (le_of_lt he1), ← Real.exp_mul]
      norm_num
    rw [hsq_split, hsq_e]
    have h2 : (2 : ℝ) = Real.sqrt 2 * Real.sqrt 2 := (Real.mul_self_sqrt (by norm_num)).symm
    have hsq2pi : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi :=
      Real.sqrt_mul (by norm_num) Real.pi
    have hsq_rhs : Real.sqrt (2 / (Real.pi * Real.exp 1)) =
        Real.sqrt 2 / (Real.sqrt Real.pi * Real.sqrt (Real.exp 1)) := by
      rw [Real.sqrt_div (by norm_num), Real.sqrt_mul (le_of_lt hpi)]
    rw [hsq2pi, hsq_rhs]
    have hne2 : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
    have hnepi : Real.sqrt Real.pi ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpi)
    have hnee : Real.sqrt (Real.exp 1) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr he1)
    have hnev : Real.sqrt v0 ≠ 0 := ne_of_gt hsqv
    have hneL : L ≠ 0 := ne_of_gt hL
    field_simp
    nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]
  have hsecond : Real.sqrt (Real.exp 1 *
      ((2 * Real.sqrt v0 / L / Real.sqrt (2 * Real.pi * v0)) *
        Real.exp (-(L ^ 2 * (2 * Real.sqrt v0 / L) ^ 2) / (8 * v0)))) =
      (2 * Real.exp 1 / Real.pi) ^ (1 / 4 : ℝ) * L ^ (-(1 / 2 : ℝ)) := by
    rw [hfirst]
    have hmul_inside : Real.exp 1 * (Real.sqrt (2 / (Real.pi * Real.exp 1)) / L) =
        Real.sqrt (2 * Real.exp 1 / Real.pi) / L := by
      have he_eq : Real.exp 1 = Real.sqrt ((Real.exp 1) ^ 2) :=
        (Real.sqrt_sq (le_of_lt he1)).symm
      calc Real.exp 1 * (Real.sqrt (2 / (Real.pi * Real.exp 1)) / L)
          = (Real.sqrt ((Real.exp 1) ^ 2) * Real.sqrt (2 / (Real.pi * Real.exp 1))) / L := by
              rw [← he_eq]; ring
        _ = Real.sqrt ((Real.exp 1) ^ 2 * (2 / (Real.pi * Real.exp 1))) / L := by
              rw [← Real.sqrt_mul (sq_nonneg _)]
        _ = Real.sqrt (2 * Real.exp 1 / Real.pi) / L := by
              congr 2
              have hnee : Real.exp 1 ≠ 0 := ne_of_gt he1
              have hnepi : Real.pi ≠ 0 := ne_of_gt hpi
              field_simp
    rw [hmul_inside, Real.sqrt_div (Real.sqrt_nonneg _), Real.sqrt_eq_rpow, Real.sqrt_eq_rpow,
      Real.sqrt_eq_rpow, ← Real.rpow_mul (by positivity : (0 : ℝ) ≤ 2 * Real.exp 1 / Real.pi)]
    rw [div_eq_mul_inv, ← Real.rpow_neg (le_of_lt hL)]
    norm_num
  exact ⟨hamp, hexp_le1, hfirst, hsecond⟩

/-! ### Theorem 12: Conjecture 1.3 Box-vs-Gaussian Ceiling Ratio & Diagonal Slope Bound -/

/-- Theorem 12: The uniform-box ceiling satisfies
$C_{\mathrm{box}} / \sqrt{2e} = (24e/\pi)^{1/4}/\sqrt{2e} = (6/(\pi e))^{1/4} < 1$,
Popoviciu's worst-case variance $\frac{1}{4}w^2$ is exactly $3\times$ the uniform variance
$\frac{1}{12}w^2$, and every diagonal trace $g : [0,1] \to [p_0, 1 - p_0]$ ($0 < p_0 < 1/2$)
obeys $|g(1) - g(0)|/2 \le (1 - 2p_0)/2 < 1/2$. -/
theorem box_vs_conj13_ratio_d1_dom (w p0 g0 g1 α : ℝ)
    (hp0 : 0 < p0) (hp1 : p0 < 1 / 2)
    (hg0_lo : p0 ≤ g0) (hg0_hi : g0 ≤ 1 - p0)
    (hg1_lo : p0 ≤ g1) (hg1_hi : g1 ≤ 1 - p0)
    (hα : 2 * α ≤ |g1 - g0|) :
    ((24 * Real.exp 1 / Real.pi) ^ (1 / 4 : ℝ)) / Real.sqrt (2 * Real.exp 1) =
      (6 / (Real.pi * Real.exp 1)) ^ (1 / 4 : ℝ) ∧
    (6 / (Real.pi * Real.exp 1)) ^ (1 / 4 : ℝ) < 1 ∧
    (1 / 4 : ℝ) * w ^ 2 = 3 * ((1 / 12 : ℝ) * w ^ 2) ∧
    |g1 - g0| / 2 ≤ (1 - 2 * p0) / 2 ∧
    α ≤ (1 - 2 * p0) / 2 ∧
    (1 - 2 * p0) / 2 < 1 / 2 := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have he1 : 0 < Real.exp 1 := Real.exp_pos 1
  have hratio : ((24 * Real.exp 1 / Real.pi) ^ (1 / 4 : ℝ)) / Real.sqrt (2 * Real.exp 1) =
      (6 / (Real.pi * Real.exp 1)) ^ (1 / 4 : ℝ) := by
    have hden : Real.sqrt (2 * Real.exp 1) = ((2 * Real.exp 1) ^ 2) ^ (1 / 4 : ℝ) := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast (2 * Real.exp 1) 2,
        ← Real.rpow_mul (by positivity)]
      norm_num
    rw [hden, ← Real.div_rpow (by positivity) (by positivity)]
    congr 1
    have hnepi : Real.pi ≠ 0 := ne_of_gt hpi
    have hnee : Real.exp 1 ≠ 0 := ne_of_gt he1
    field_simp
    ring
  have hlt1 : (6 / (Real.pi * Real.exp 1)) ^ (1 / 4 : ℝ) < 1 := by
    have hpi3 : (3 : ℝ) < Real.pi := Real.pi_gt_three
    have he2 : (2 : ℝ) ≤ Real.exp 1 := by
      have := Real.add_one_le_exp (1 : ℝ); linarith
    have h6lt : (6 : ℝ) < Real.pi * Real.exp 1 := by nlinarith
    have hfrac_lt : 6 / (Real.pi * Real.exp 1) < 1 := (div_lt_one (by positivity)).mpr h6lt
    exact Real.rpow_lt_one (by positivity) hfrac_lt (by norm_num)
  have hpop : (1 / 4 : ℝ) * w ^ 2 = 3 * ((1 / 12 : ℝ) * w ^ 2) := by ring
  have hdiff : |g1 - g0| ≤ 1 - 2 * p0 := by
    rw [abs_le]
    constructor <;> linarith
  exact ⟨hratio, hlt1, hpop, by linarith, by linarith, by linarith⟩

end LevyRegular

-- Axiom checks for all 12 verified theorems (must show only [propext, Classical.choice, Quot.sound]):
#print axioms LevyRegular.tilting_cost_nonneg
#print axioms LevyRegular.tilting_cost_pl_quad_ub
#print axioms LevyRegular.two_peak_phase_invariance
#print axioms LevyRegular.four_peak_phase_invariance
#print axioms LevyRegular.two_copy_tilting_convex_ub
#print axioms LevyRegular.poisson_2d_det_cancel_schur4d
#print axioms LevyRegular.two_copy_cumulant_vp_cancel
#print axioms LevyRegular.cosine_sum_halfspace_lb
#print axioms LevyRegular.range3_two_step_d2_corner
#print axioms LevyRegular.typical_overlap_w2_cancel
#print axioms LevyRegular.disjoint_slice_pz_amplify
#print axioms LevyRegular.box_vs_conj13_ratio_d1_dom
