module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-!
# Mediated Coordination Stability Conditions (Main Text Section 3.1, Theorem 1, Corollary 1)

Formalizes:
* Stage-game victim-harm identity, stage-game Nash verification for all-defect,
  and why institutional irreversibility is essential (`Section 3.1`).
* Exact infinite-horizon geometric-series present values, cancellation of the
  oversight flow `β_Ω`, and equivalence of the one-shot deviation condition,
  the perpetual-deviation Bellman equation, and the linear inequality
  `δ[g + (1 - q) κ_eff] ≥ g`.
* **Theorem 1 (`thm:stability`)**: necessity and sufficiency of `C1**(q)` for
  the grim-trigger PPE against unilateral deviations, uniqueness of the equal
  split `ϕ_i = β_Ω` in the TU core, conservatism of `C2*`, non-binding of the
  zero outside option across Table 2's parameter box (`0.35 > 0.225`), joint
  sufficiency, `C1*(q)` best response under immediate enforcement, and the
  counterexample proving `C1*(q)` is not necessary for dynamic stability.
* **Corollary 1 (`cor:regimes`)**: generalized threshold `δ*(q, s)`, myopic-subset
  equivalence `g_s = 0 ↔ C1*(q)` at `ρ = 1`, and mutual independence of the
  continuation and immediate enforcement regimes.
-/

@[expose] public section

namespace WeakLeviathan

/-- Normalized payoff and monitoring parameters of Main Text Section 3.1. -/
structure GovernanceParams where
  beta_alpha : ℝ
  beta_D : ℝ
  beta_kappa : ℝ
  beta_Omega : ℝ
  beta_ell : ℝ
  beta_alpha_nonneg : 0 ≤ beta_alpha
  beta_D_nonneg : 0 ≤ beta_D
  beta_kappa_nonneg : 0 ≤ beta_kappa
  beta_Omega_nonneg : 0 ≤ beta_Omega
  beta_ell_nonneg : 0 ≤ beta_ell

namespace GovernanceParams

/-- Effective punishment loss `κ_eff = β_α + β_κ` (Eq. `eq:kappaeff`). -/
def kappa_eff (p : GovernanceParams) : ℝ :=
  p.beta_alpha + p.beta_kappa

/-- Temptation gap `g = β_D - β_α` relative to the coordination boundary. -/
def gap (p : GovernanceParams) : ℝ :=
  p.beta_D - p.beta_alpha

lemma kappa_eff_nonneg (p : GovernanceParams) : 0 ≤ p.kappa_eff := by
  unfold kappa_eff
  linarith [p.beta_alpha_nonneg, p.beta_kappa_nonneg]

/-! ### Stage-game identities and irreversibility (Section 3.1) -/

/-- Total harm imposed across the `N - 1` remaining cooperators equals `β_κ`. -/
theorem victim_harm_sum (p : GovernanceParams) {N : ℕ} (hN : 2 ≤ N) :
    ((N : ℝ) - 1) * (p.beta_kappa / ((N : ℝ) - 1)) = p.beta_kappa := by
  have hNm1 : (N : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    linarith
  field_simp [hNm1]

/-- Stage-game Nash property for mutual defection: if `h_C(N - 1) ≥ β_κ`,
cooperating against all defectors pays `-h_C(N - 1) + β_Ω ≤ -β_κ + β_Ω`. -/
theorem all_defect_stage_nash (p : GovernanceParams) {hC_Nm1 : ℝ}
    (h_nash : p.beta_kappa ≤ hC_Nm1) :
    -hC_Nm1 + p.beta_Omega ≤ -p.beta_kappa + p.beta_Omega := by
  linarith

/-- Irreversibility of layer `C` (`A_commit`) is essential: without lock-in,
an agent in the punishment path earning `(β_Ω - β_κ)/(1 - δ)` would strictly
prefer the positive lump-sum removal gain `β_ℓ / N > 0` when `β_Ω < β_κ`. -/
theorem irreversibility_essential (p : GovernanceParams) {δ : ℝ} {N : ℕ}
    (_hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hΩlt : p.beta_Omega < p.beta_kappa)
    (hℓ : 0 < p.beta_ell) (hN : 1 ≤ N) :
    (p.beta_Omega - p.beta_kappa) / (1 - δ) < p.beta_ell / (N : ℝ) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hleft : (p.beta_Omega - p.beta_kappa) / (1 - δ) < 0 :=
    div_neg_of_neg_of_pos (sub_neg.mpr hΩlt) h1δ
  have hright : 0 < p.beta_ell / (N : ℝ) := div_pos hℓ hNpos
  linarith

/-! ### Infinite-horizon present values and Bellman equivalence (Section 3.2) -/

/-- Exact infinite geometric sum for a constant per-period flow `u`:
`∑' t : ℕ, δ^t * u = u / (1 - δ)` for `δ ∈ [0, 1)`. -/
theorem discounted_constant_tsum {δ u : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) :
    (∑' t : ℕ, δ ^ t * u) = u / (1 - δ) := by
  have hgeom := (hasSum_geometric_of_lt_one hδ0 hδ1).mul_right u
  rw [hgeom.tsum_eq, inv_mul_eq_div]

/-- Net-of-`β_Ω` cooperative present value `V_C = β_α / (1 - δ)`. -/
noncomputable def V_C (p : GovernanceParams) (δ : ℝ) : ℝ :=
  p.beta_alpha / (1 - δ)

/-- Net-of-`β_Ω` conflict present value `V_P = -β_κ / (1 - δ)`. -/
noncomputable def V_P (p : GovernanceParams) (δ : ℝ) : ℝ :=
  -p.beta_kappa / (1 - δ)

/-- Full cooperative present value including oversight flow `β_Ω`. -/
noncomputable def V_C_full (p : GovernanceParams) (δ : ℝ) : ℝ :=
  (p.beta_alpha + p.beta_Omega) / (1 - δ)

/-- Full conflict present value including oversight flow `β_Ω`. -/
noncomputable def V_P_full (p : GovernanceParams) (δ : ℝ) : ℝ :=
  (p.beta_Omega - p.beta_kappa) / (1 - δ)

/-- Oversight flow `β_Ω` cancels identically between cooperation and punishment paths. -/
theorem oversight_cancels (p : GovernanceParams) {δ : ℝ} (hδ1 : δ ≠ 1) :
    p.V_C_full δ - p.V_P_full δ = p.V_C δ - p.V_P δ := by
  unfold V_C_full V_P_full V_C V_P
  have h1δ : 1 - δ ≠ 0 := sub_ne_zero.mpr hδ1.symm
  field_simp [h1δ]
  ring

/-- One-shot unilateral deviation expected value (net of `β_Ω`) in continuation enforcement. -/
noncomputable def V_one (p : GovernanceParams) (q δ : ℝ) : ℝ :=
  p.beta_D + δ * ((1 - q) * p.V_P δ + q * p.V_C δ)

/-- Perpetual unilateral deviation value `V_D` (Eq. after Cor. 1 in Section 3.2). -/
noncomputable def V_D (p : GovernanceParams) (q δ : ℝ) : ℝ :=
  (p.beta_D * (1 - δ) - δ * (1 - q) * p.beta_kappa) / ((1 - δ) * (1 - δ * q))

lemma one_sub_mul_pos {δ q : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (_hq0 : 0 ≤ q) (hq1 : q < 1) :
    0 < 1 - δ * q := by
  have hqle : q ≤ 1 := hq1.le
  nlinarith

/-- Bellman fixed-point equivalence for the perpetual deviation recursion
`V_D = β_D + δ[(1 - q) V_P + q V_D]`. -/
theorem perpetual_deviation_bellman_iff (p : GovernanceParams) {q δ x : ℝ}
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hq0 : 0 ≤ q) (hq1 : q < 1) :
    x = p.beta_D + δ * ((1 - q) * p.V_P δ + q * x) ↔ x = p.V_D q δ := by
  unfold V_P V_D
  have h1δ : (1 - δ) ≠ 0 := (sub_pos.mpr hδ1).ne'
  have h1δq : (1 - δ * q) ≠ 0 := (one_sub_mul_pos hδ0 hδ1 hq0 hq1).ne'
  constructor
  · intro hx
    have hx' : (1 - δ * q) * x = p.beta_D + δ * ((1 - q) * (-p.beta_kappa / (1 - δ))) := by
      linarith
    have hmul : (1 - δ) * (1 - δ * q) * x = p.beta_D * (1 - δ) - δ * (1 - q) * p.beta_kappa := by
      calc
        (1 - δ) * (1 - δ * q) * x = (1 - δ) * ((1 - δ * q) * x) := by ring
        _ = (1 - δ) * (p.beta_D + δ * ((1 - q) * (-p.beta_kappa / (1 - δ)))) := by rw [hx']
        _ = p.beta_D * (1 - δ) - δ * (1 - q) * p.beta_kappa := by field_simp [h1δ]; ring
    field_simp [h1δ, h1δq]
    linarith
  · intro hx
    rw [hx]
    field_simp [h1δ, h1δq]
    ring

/-- One-shot IC (`V_C ≥ V_one`), perpetual IC (`V_C ≥ V_D`), and the linear
inequality `δ[g + (1 - q)κ_eff] ≥ g` are pairwise equivalent. -/
theorem one_shot_iff_perpetual_iff_linear (p : GovernanceParams) {q δ : ℝ}
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hq0 : 0 ≤ q) (hq1 : q < 1) :
    (p.V_one q δ ≤ p.V_C δ ↔ p.gap ≤ δ * (p.gap + (1 - q) * p.kappa_eff)) ∧
      (p.V_D q δ ≤ p.V_C δ ↔ p.gap ≤ δ * (p.gap + (1 - q) * p.kappa_eff)) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have h1δq : 0 < 1 - δ * q := one_sub_mul_pos hδ0 hδ1 hq0 hq1
  have hprod_pos : 0 < (1 - δ) * (1 - δ * q) := mul_pos h1δ h1δq
  have id_one : (1 - δ) * (p.V_C δ - p.V_one q δ) =
      δ * (p.gap + (1 - q) * p.kappa_eff) - p.gap := by
    dsimp only [V_C, V_one, V_P, gap, kappa_eff]
    have hne : 1 - δ ≠ 0 := h1δ.ne'
    field_simp [hne]
    ring
  have id_perp : (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D q δ) =
      δ * (p.gap + (1 - q) * p.kappa_eff) - p.gap := by
    dsimp only [V_C, V_D, gap, kappa_eff]
    have hne1 : 1 - δ ≠ 0 := h1δ.ne'
    have hne2 : 1 - δ * q ≠ 0 := h1δq.ne'
    field_simp [hne1, hne2]
    ring
  constructor
  · constructor
    · intro h
      have : 0 ≤ (1 - δ) * (p.V_C δ - p.V_one q δ) := mul_nonneg h1δ.le (sub_nonneg.mpr h)
      linarith
    · intro h
      have hmul : 0 ≤ (1 - δ) * (p.V_C δ - p.V_one q δ) := by linarith
      have hdiff : 0 ≤ p.V_C δ - p.V_one q δ := nonneg_of_mul_nonneg_right hmul h1δ
      linarith
  · constructor
    · intro h
      have : 0 ≤ (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D q δ) :=
        mul_nonneg hprod_pos.le (sub_nonneg.mpr h)
      linarith
    · intro h
      have hmul : 0 ≤ (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D q δ) := by linarith
      have hdiff : 0 ≤ p.V_C δ - p.V_D q δ := nonneg_of_mul_nonneg_right hmul hprod_pos
      linarith

/-! ### Theorem 1 (`thm:stability`): Stability Conditions `C1*(q)`, `C1**(q)`, `C2*` -/

/-- Immediate one-period deterrence condition `C1*(q)` (Eq. `eq:c1star`). -/
def C1Star (p : GovernanceParams) (q : ℝ) : Prop :=
  p.beta_D ≤ p.beta_alpha + (1 - q) * p.beta_kappa

/-- Dynamic patience threshold `δ*(q)` (Eq. `eq:c1starstar`). -/
noncomputable def deltaStar (p : GovernanceParams) (q : ℝ) : ℝ :=
  if p.beta_D ≤ p.beta_alpha then 0
  else p.gap / (p.gap + (1 - q) * p.kappa_eff)

/-- Dynamic sustainability condition `C1**(q)` (Eq. `eq:c1starstar`). -/
def C1StarStar (p : GovernanceParams) (q δ : ℝ) : Prop :=
  deltaStar p q ≤ δ

/-- Conservative participation bound `C2*` (Eq. `eq:c2star`). -/
def C2Star (p : GovernanceParams) (N : ℕ) (δ : ℝ) : Prop :=
  p.beta_ell / (N : ℝ) ≤ p.beta_Omega / (1 - δ)

/-- Exact participation condition under outside coordination value `v_out`. -/
def ExactParticipation (p : GovernanceParams) (N : ℕ) (δ v_out : ℝ) : Prop :=
  p.beta_ell / (N : ℝ) ≤ (p.beta_alpha + p.beta_Omega - v_out) / (1 - δ)

/-- **Theorem 1 (`thm:stability`, action IC necessity and sufficiency)**:
When `κ_eff > 0`, `δ ∈ [0, 1)`, and `q ∈ [0, 1)`, condition `C1**(q)` is both
necessary and sufficient for grim-trigger PPE action compliance against both
one-shot and perpetual unilateral deviations. -/
theorem thm1_c1starstar_iff_ic (p : GovernanceParams) {q δ : ℝ}
    (hκ : 0 < p.kappa_eff) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hq0 : 0 ≤ q) (hq1 : q < 1) :
    (p.C1StarStar q δ ↔ p.V_one q δ ≤ p.V_C δ) ∧
      (p.C1StarStar q δ ↔ p.V_D q δ ≤ p.V_C δ) := by
  have hlin := p.one_shot_iff_perpetual_iff_linear hδ0 hδ1 hq0 hq1
  have hstar_iff : p.C1StarStar q δ ↔ p.gap ≤ δ * (p.gap + (1 - q) * p.kappa_eff) := by
    unfold C1StarStar deltaStar
    by_cases hcoord : p.beta_D ≤ p.beta_alpha
    · simp only [hcoord, ↓reduceIte]
      have hg_le : p.gap ≤ 0 := sub_nonpos.mpr hcoord
      have h1q : 0 < 1 - q := sub_pos.mpr hq1
      constructor
      · intro _
        by_cases hdenom : 0 ≤ p.gap + (1 - q) * p.kappa_eff
        · exact hg_le.trans (mul_nonneg hδ0 hdenom)
        · have hneg : p.gap + (1 - q) * p.kappa_eff < 0 := lt_of_not_ge hdenom
          have hδ_lt_1 : δ < 1 := hδ1
          nlinarith
      · intro _; exact hδ0
    · simp only [hcoord, ↓reduceIte]
      have hg_pos : 0 < p.gap := sub_pos.mpr (lt_of_not_ge hcoord)
      have h1q : 0 < 1 - q := sub_pos.mpr hq1
      have hdenom_pos : 0 < p.gap + (1 - q) * p.kappa_eff := by positivity
      simpa only [mul_comm] using div_le_iff₀ hdenom_pos
  exact ⟨hstar_iff.trans hlin.1.symm, hstar_iff.trans hlin.2.symm⟩

/-- **Coordination regime robustness (`β_α ≥ β_D`)**:
Whenever `β_D ≤ β_α`, `δ*(q) = 0` for all `q`, so `C1**(q)` holds unconditionally
for every discount factor `δ ≥ 0` and every `q < 1`. -/
theorem thm1_coordination_regime_robust (p : GovernanceParams) (hcoord : p.beta_D ≤ p.beta_alpha)
    {q δ : ℝ} (hδ0 : 0 ≤ δ) :
    p.deltaStar q = 0 ∧ p.C1StarStar q δ := by
  unfold C1StarStar deltaStar
  simp only [hcoord, ↓reduceIte]
  exact ⟨trivial, hδ0⟩

/-- **Equal-split core uniqueness (`thm:stability` TU participation)**:
Under additive oversight value `v(S) = |S| β_Ω` on `Fin N` (`1 ≤ N`), an allocation
`ϕ : Fin N → ℝ` lies in the core (`∑ i, ϕ i = N β_Ω` and `∀ S, |S| β_Ω ≤ ∑ i ∈ S, ϕ i`)
if and only if every agent receives the symmetric share `ϕ i = β_Ω`. -/
theorem thm1_additive_core_unique {N : ℕ} (_hN : 1 ≤ N) (β_Ω : ℝ) (ϕ : Fin N → ℝ) :
    ((∑ i : Fin N, ϕ i = (N : ℝ) * β_Ω) ∧
      ∀ S : Finset (Fin N), (S.card : ℝ) * β_Ω ≤ ∑ i ∈ S, ϕ i) ↔
      ∀ i : Fin N, ϕ i = β_Ω := by
  constructor
  · rintro ⟨htotal, hcoal⟩ i
    have hsingle := hcoal {i}
    simp only [Finset.card_singleton, Nat.cast_one, one_mul, Finset.sum_singleton] at hsingle
    let Scompl : Finset (Fin N) := Finset.univ.erase i
    have hcomp := hcoal Scompl
    have hcard : Scompl.card + 1 = N := by
      simpa [Scompl, Finset.card_univ] using Finset.card_erase_add_one (Finset.mem_univ i)
    have hcard_cast : (Scompl.card : ℝ) = (N : ℝ) - 1 := by
      have : (Scompl.card : ℝ) + 1 = (N : ℝ) := by exact_mod_cast hcard
      linarith
    have hsum_split : ϕ i + ∑ j ∈ Scompl, ϕ j = ∑ j : Fin N, ϕ j :=
      Finset.add_sum_erase Finset.univ ϕ (Finset.mem_univ i)
    have hle : ϕ i ≤ β_Ω := by
      rw [hcard_cast] at hcomp
      linarith
    linarith
  · intro hϕ
    refine ⟨?_, ?_⟩
    · simp [hϕ, Finset.card_univ]
    · intro S
      simp [hϕ]

/-- **Conservatism of `C2*` (Theorem 1)**:
`C2*` coincides with `ExactParticipation` at the worst-case outside option `v_out = β_α`,
and implies `ExactParticipation` for every outside option `v_out ≤ β_α`. -/
theorem thm1_c2star_conservative (p : GovernanceParams) {N : ℕ} {δ v_out : ℝ}
    (hδ1 : δ < 1) (hv : v_out ≤ p.beta_alpha) :
    (p.ExactParticipation N δ p.beta_alpha ↔ p.C2Star N δ) ∧
      (p.C2Star N δ → p.ExactParticipation N δ v_out) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  constructor
  · unfold ExactParticipation C2Star
    have hsub : p.beta_alpha + p.beta_Omega - p.beta_alpha = p.beta_Omega := by ring
    rw [hsub]
  · intro hc2
    unfold ExactParticipation C2Star at *
    have hnum : p.beta_Omega ≤ p.beta_alpha + p.beta_Omega - v_out := by linarith
    have hfrac : p.beta_Omega / (1 - δ) ≤ (p.beta_alpha + p.beta_Omega - v_out) / (1 - δ) :=
      div_le_div_of_nonneg_right hnum h1δ.le
    exact hc2.trans hfrac

/-- **Table 2 zero-outside-option non-binding result**:
Across the entire baseline range of Table 2 (`β_α ∈ [0.3, 0.9]`, `β_Ω ∈ [0.05, 0.3]`,
`β_ℓ ∈ [0.1, 0.5]`, `δ ∈ [0.1, 0.95]`, `N ≥ 2`), `min(β_α + β_Ω) = 0.35 > 0.225 = max((1 - δ) β_ℓ / N)`,
so `ExactParticipation` at `v_out = 0` never binds for any `N ≥ 2`. -/
theorem thm1_zero_outside_option_never_binds (p : GovernanceParams) {N : ℕ} {δ : ℝ}
    (hα : (3 : ℝ) / 10 ≤ p.beta_alpha)
    (hΩ : (1 : ℝ) / 20 ≤ p.beta_Omega)
    (hℓ : p.beta_ell ≤ 1 / 2)
    (hδ_lo : (1 : ℝ) / 10 ≤ δ) (hδ_hi : δ ≤ 19 / 20)
    (hN : 2 ≤ N) :
    (7 : ℝ) / 20 ≤ p.beta_alpha + p.beta_Omega ∧
      (1 - δ) * p.beta_ell / (N : ℝ) ≤ 9 / 40 ∧
      ((1 - δ) * p.beta_ell / (N : ℝ) < p.beta_alpha + p.beta_Omega) ∧
      p.ExactParticipation N δ 0 := by
  have hNreal : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < (N : ℝ) := by linarith
  have h1δ_pos : 0 < 1 - δ := by linarith
  have h1δ_le : 1 - δ ≤ 9 / 10 := by linarith
  have hprod : (1 - δ) * p.beta_ell ≤ (9 / 10) * (1 / 2) :=
    mul_le_mul h1δ_le hℓ p.beta_ell_nonneg (by norm_num)
  have hdiv : (1 - δ) * p.beta_ell / (N : ℝ) ≤ ((9 / 10) * (1 / 2)) / 2 := by
    have hdiv1 : (1 - δ) * p.beta_ell / (N : ℝ) ≤ ((9 / 10) * (1 / 2)) / (N : ℝ) :=
      div_le_div_of_nonneg_right hprod hNpos.le
    have hdiv2 : ((9 / 10) * (1 / 2)) / (N : ℝ) ≤ ((9 / 10) * (1 / 2)) / 2 :=
      div_le_div_of_nonneg_left (by norm_num) (by norm_num) hNreal
    exact hdiv1.trans hdiv2
  have hmax : (1 - δ) * p.beta_ell / (N : ℝ) ≤ 9 / 40 := by linarith
  have hmin : (7 : ℝ) / 20 ≤ p.beta_alpha + p.beta_Omega := by linarith
  have hstrict : (1 - δ) * p.beta_ell / (N : ℝ) < p.beta_alpha + p.beta_Omega := by linarith
  refine ⟨hmin, hmax, hstrict, ?_⟩
  unfold ExactParticipation
  rw [sub_zero]
  have hclear : p.beta_ell / (N : ℝ) ≤ (p.beta_alpha + p.beta_Omega) / (1 - δ) := by
    rw [div_le_div_iff₀ hNpos h1δ_pos]
    have hNclear : (1 - δ) * p.beta_ell ≤ (p.beta_alpha + p.beta_Omega) * (N : ℝ) := by
      have : (1 - δ) * p.beta_ell / (N : ℝ) * (N : ℝ) < (p.beta_alpha + p.beta_Omega) * (N : ℝ) :=
        mul_lt_mul_of_pos_right hstrict hNpos
      have hNne : (N : ℝ) ≠ 0 := hNpos.ne'
      rw [div_mul_cancel₀ _ hNne] at this
      exact this.le
    linarith
  exact hclear

/-- **Theorem 1 (`thm:stability`, full joint sufficiency)**:
Conditions `C1**(q)` and `C2*` jointly certify unilateral grim-trigger equilibrium
compliance (both one-shot and perpetual) and voluntary initial participation for
every outside option `v_out ≤ β_α`. -/
theorem thm1_joint_sufficiency (p : GovernanceParams) {N : ℕ} {q δ v_out : ℝ}
    (hκ : 0 < p.kappa_eff) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hv : v_out ≤ p.beta_alpha)
    (hc1ss : p.C1StarStar q δ) (hc2s : p.C2Star N δ) :
    p.V_one q δ ≤ p.V_C δ ∧
      p.V_D q δ ≤ p.V_C δ ∧
      p.ExactParticipation N δ v_out := by
  have hic := p.thm1_c1starstar_iff_ic hκ hδ0 hδ1 hq0 hq1
  have hpart := (p.thm1_c2star_conservative hδ1 hv).2 hc2s
  exact ⟨hic.1.mp hc1ss, hic.2.mp hc1ss, hpart⟩

/-- **Theorem 1 (`thm:stability`, immediate enforcement myopic best response)**:
Under immediate enforcement with full sanction `s = β_κ`, condition `C1*(q)` holds
if and only if action compliance is a stage-game best response independent of `δ`. -/
theorem thm1_c1star_myopic_best_response (p : GovernanceParams) (q : ℝ) :
    p.C1Star q ↔ p.beta_D - (1 - q) * p.beta_kappa ≤ p.beta_alpha := by
  unfold C1Star
  constructor <;> intro h <;> linarith

/-- **Counterexample witness (`Section 3.2`)**:
At `β_α = 0.3`, `β_D = 0.9`, `β_κ = 0.5`, `q = 0.3`, `δ = 0.95`:
`C1*(q)` fails (`0.65 < 0.9`), yet `C1**(q)` holds (`δ*(q) = 0.6 / 1.16 < 0.95`),
with `V_C = 6.0`, `V_one = -4.04`, and `V_D = -1150 / 143 ≈ -8.042 < V_C`. -/
theorem thm1_c1star_not_necessary_witness :
    let p : GovernanceParams :=
      { beta_alpha := 3 / 10
        beta_D := 9 / 10
        beta_kappa := 1 / 2
        beta_Omega := 1 / 10
        beta_ell := 1 / 5
        beta_alpha_nonneg := by norm_num
        beta_D_nonneg := by norm_num
        beta_kappa_nonneg := by norm_num
        beta_Omega_nonneg := by norm_num
        beta_ell_nonneg := by norm_num }
    ¬ p.C1Star (3 / 10) ∧
      p.C1StarStar (3 / 10) (19 / 20) ∧
      p.V_C (19 / 20) = 6 ∧
      p.V_one (3 / 10) (19 / 20) = -101 / 25 ∧
      p.V_D (3 / 10) (19 / 20) = -1150 / 143 ∧
      |p.V_D (3 / 10) (19 / 20) - (-804 / 100)| < 1 / 500 ∧
      p.V_D (3 / 10) (19 / 20) < p.V_C (19 / 20) := by
  dsimp only [C1Star, C1StarStar, deltaStar, gap, kappa_eff, V_C, V_one, V_P, V_D]
  have hnot : ¬ ((9 : ℝ) / 10 ≤ 3 / 10) := by norm_num
  simp only [hnot, ↓reduceIte]
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-! ### Corollary 1 (`cor:regimes`): Enforcement-Regime Thresholds -/

/-- Residual temptation gain `g_s = max(0, β_D - β_α - (1 - q) ρ β_κ)` under immediate
enforcement with fractional sanction `ρ ∈ [0, 1]` (Section 3.2 & Corollary 1). -/
def residualGain (p : GovernanceParams) (q ρ : ℝ) : ℝ :=
  max 0 (p.beta_D - p.beta_alpha - (1 - q) * ρ * p.beta_kappa)

/-- Immediate-enforcement sustainability threshold `δ*(q, s)` (Corollary 1). -/
noncomputable def deltaStarImmediate (p : GovernanceParams) (q ρ : ℝ) : ℝ :=
  if p.residualGain q ρ ≤ 0 then 0
  else p.residualGain q ρ / (p.residualGain q ρ + (1 - q) * p.kappa_eff)

/-- Expected one-shot deviation payoff under immediate enforcement with sanction `s = ρ β_κ`. -/
noncomputable def V_one_imm (p : GovernanceParams) (q δ ρ : ℝ) : ℝ :=
  p.beta_D - (1 - q) * ρ * p.beta_kappa + δ * ((1 - q) * p.V_P δ + q * p.V_C δ)

/-- Expected perpetual deviation payoff under immediate enforcement with sanction `s = ρ β_κ`. -/
noncomputable def V_D_imm (p : GovernanceParams) (q δ ρ : ℝ) : ℝ :=
  ((p.beta_D - (1 - q) * ρ * p.beta_kappa) * (1 - δ) - δ * (1 - q) * p.beta_kappa) /
    ((1 - δ) * (1 - δ * q))

/-- When `ρ = 0` (no immediate sanction), `V_one_imm`, `V_D_imm`, and `deltaStarImmediate`
recover the continuation baseline `V_one`, `V_D`, and `deltaStar`. -/
theorem cor1_rho_zero_recovers_continuation (p : GovernanceParams) (q δ : ℝ) :
    p.V_one_imm q δ 0 = p.V_one q δ ∧
      p.V_D_imm q δ 0 = p.V_D q δ ∧
      p.deltaStarImmediate q 0 = p.deltaStar q := by
  refine ⟨?_, ?_, ?_⟩
  · unfold V_one_imm V_one; ring
  · unfold V_D_imm V_D; ring
  · unfold deltaStarImmediate deltaStar residualGain gap
    simp only [mul_zero, zero_mul, sub_zero]
    by_cases h : p.beta_D ≤ p.beta_alpha
    · have hm : max 0 (p.beta_D - p.beta_alpha) = 0 := max_eq_left (sub_nonpos.mpr h)
      simp only [hm, le_refl, ↓reduceIte, h]
    · have hpos : 0 < p.beta_D - p.beta_alpha := sub_pos.mpr (lt_of_not_ge h)
      have hm : max 0 (p.beta_D - p.beta_alpha) = p.beta_D - p.beta_alpha := max_eq_right hpos.le
      have hnot_le : ¬ (p.beta_D - p.beta_alpha ≤ 0) := not_le.mpr hpos
      simp only [hm, hnot_le, ↓reduceIte, h]

/-- **Corollary 1 (`cor:regimes`, immediate-enforcement equivalence)**:
With sanction `s = ρ β_κ`, `κ_eff > 0`, `δ ∈ [0, 1)`, `q ∈ [0, 1)`:
`(δ ≥ δ*(q, s) ↔ V_C ≥ V_one_imm)` and `(δ ≥ δ*(q, s) ↔ V_D_imm ≤ V_C)`. -/
theorem cor1_immediate_iff_ic (p : GovernanceParams) {q δ ρ : ℝ}
    (hκ : 0 < p.kappa_eff) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hq0 : 0 ≤ q) (hq1 : q < 1) :
    (p.deltaStarImmediate q ρ ≤ δ ↔ p.V_one_imm q δ ρ ≤ p.V_C δ) ∧
      (p.deltaStarImmediate q ρ ≤ δ ↔ p.V_D_imm q δ ρ ≤ p.V_C δ) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have h1δq : 0 < 1 - δ * q := one_sub_mul_pos hδ0 hδ1 hq0 hq1
  have hprod_pos : 0 < (1 - δ) * (1 - δ * q) := mul_pos h1δ h1δq
  have h1q : 0 < 1 - q := sub_pos.mpr hq1
  let r : ℝ := p.beta_D - p.beta_alpha - (1 - q) * ρ * p.beta_kappa
  have id_one : (1 - δ) * (p.V_C δ - p.V_one_imm q δ ρ) =
      δ * (r + (1 - q) * p.kappa_eff) - r := by
    dsimp only [V_C, V_one_imm, V_P, kappa_eff, r]
    have hne : 1 - δ ≠ 0 := h1δ.ne'
    field_simp [hne]
    ring
  have id_perp : (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D_imm q δ ρ) =
      δ * (r + (1 - q) * p.kappa_eff) - r := by
    dsimp only [V_C, V_D_imm, kappa_eff, r]
    have hne1 : 1 - δ ≠ 0 := h1δ.ne'
    have hne2 : 1 - δ * q ≠ 0 := h1δq.ne'
    field_simp [hne1, hne2]
    ring
  have hlin1 : p.V_one_imm q δ ρ ≤ p.V_C δ ↔ r ≤ δ * (r + (1 - q) * p.kappa_eff) := by
    constructor
    · intro h
      have : 0 ≤ (1 - δ) * (p.V_C δ - p.V_one_imm q δ ρ) := mul_nonneg h1δ.le (sub_nonneg.mpr h)
      linarith
    · intro h
      have hmul : 0 ≤ (1 - δ) * (p.V_C δ - p.V_one_imm q δ ρ) := by linarith
      linarith [nonneg_of_mul_nonneg_right hmul h1δ]
  have hlin2 : p.V_D_imm q δ ρ ≤ p.V_C δ ↔ r ≤ δ * (r + (1 - q) * p.kappa_eff) := by
    constructor
    · intro h
      have : 0 ≤ (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D_imm q δ ρ) :=
        mul_nonneg hprod_pos.le (sub_nonneg.mpr h)
      linarith
    · intro h
      have hmul : 0 ≤ (1 - δ) * (1 - δ * q) * (p.V_C δ - p.V_D_imm q δ ρ) := by linarith
      linarith [nonneg_of_mul_nonneg_right hmul hprod_pos]
  have hstar : p.deltaStarImmediate q ρ ≤ δ ↔ r ≤ δ * (r + (1 - q) * p.kappa_eff) := by
    unfold deltaStarImmediate residualGain
    change (if max 0 r ≤ 0 then 0 else max 0 r / (max 0 r + (1 - q) * p.kappa_eff)) ≤ δ ↔ _
    by_cases hr : r ≤ 0
    · have hm : max 0 r = 0 := max_eq_left hr
      simp only [hm, le_refl, ↓reduceIte]
      constructor
      · intro _
        by_cases hden : 0 ≤ r + (1 - q) * p.kappa_eff
        · exact hr.trans (mul_nonneg hδ0 hden)
        · have hneg : r + (1 - q) * p.kappa_eff < 0 := lt_of_not_ge hden
          nlinarith
      · intro _; exact hδ0
    · have hr_pos : 0 < r := lt_of_not_ge hr
      have hm : max 0 r = r := max_eq_right hr_pos.le
      have hnot_le : ¬ (r ≤ 0) := hr
      simp only [hm, hnot_le, ↓reduceIte]
      have hdenom_pos : 0 < r + (1 - q) * p.kappa_eff := by positivity
      simpa only [mul_comm] using div_le_iff₀ hdenom_pos
  exact ⟨hstar.trans hlin1.symm, hstar.trans hlin2.symm⟩

/-- **Corollary 1 (`cor:regimes`, myopic subset equivalence)**:
At full sanction `ρ = 1`, `g_s = 0 ↔ C1*(q)`. -/
theorem cor1_myopic_subset_iff_c1star (p : GovernanceParams) (q : ℝ) :
    p.residualGain q 1 = 0 ↔ p.C1Star q := by
  unfold residualGain C1Star
  simp only [mul_one, max_eq_left_iff]
  constructor <;> intro h <;> linarith

/-- **Corollary 1 (`cor:regimes`, neither enforcement regime implies the other)**:
Provides explicit witnesses for both separations:
1. Immediate without continuation (`β_α = 0.3`, `β_D = 1`, `β_κ = 1`, `q = 0.3`, `δ = 0.1`):
   `g_s = 0` (`δ*(q, s) = 0 ≤ 0.1`), whereas continuation fails since `δ = 0.1 < 10 / 23 ≈ 0.435`.
2. Continuation without immediate (`β_α = 0.3`, `β_D = 0.9`, `β_κ = 0.5`, `q = 0.3`, `δ = 0.95`):
   `C1*(q)` fails, whereas `C1**(q)` holds. -/
theorem cor1_neither_regime_implies_other :
    (let p : GovernanceParams :=
      { beta_alpha := 3 / 10
        beta_D := 1
        beta_kappa := 1
        beta_Omega := 1 / 10
        beta_ell := 1 / 5
        beta_alpha_nonneg := by norm_num
        beta_D_nonneg := by norm_num
        beta_kappa_nonneg := by norm_num
        beta_Omega_nonneg := by norm_num
        beta_ell_nonneg := by norm_num }
     p.residualGain (3 / 10) 1 = 0 ∧
       p.C1Star (3 / 10) ∧
       p.deltaStarImmediate (3 / 10) 1 ≤ (1 / 10) ∧
       p.deltaStar (3 / 10) = 10 / 23 ∧
       |p.deltaStar (3 / 10) - 435 / 1000| < 1 / 2000 ∧
       ¬ p.C1StarStar (3 / 10) (1 / 10)) ∧
    (∃ p2 : GovernanceParams, ¬ p2.C1Star (3 / 10) ∧ p2.C1StarStar (3 / 10) (19 / 20)) := by
  constructor
  · let p : GovernanceParams :=
      { beta_alpha := 3 / 10
        beta_D := 1
        beta_kappa := 1
        beta_Omega := 1 / 10
        beta_ell := 1 / 5
        beta_alpha_nonneg := by norm_num
        beta_D_nonneg := by norm_num
        beta_kappa_nonneg := by norm_num
        beta_Omega_nonneg := by norm_num
        beta_ell_nonneg := by norm_num }
    have hres : p.residualGain (3 / 10) 1 = 0 := by
      unfold residualGain
      norm_num
    have hc1 : p.C1Star (3 / 10) := by
      unfold C1Star
      norm_num
    have hdimm : p.deltaStarImmediate (3 / 10) 1 ≤ 1 / 10 := by
      unfold deltaStarImmediate
      simp only [hres, le_refl, ↓reduceIte]
      norm_num
    have hds : p.deltaStar (3 / 10) = 10 / 23 := by
      unfold deltaStar gap kappa_eff
      have hnot : ¬ (p.beta_D ≤ p.beta_alpha) := by dsimp [p]; norm_num
      simp only [hnot, ↓reduceIte]
      dsimp [p]
      norm_num
    refine ⟨hres, hc1, hdimm, hds, ?_, ?_⟩
    · rw [hds]; norm_num
    · unfold C1StarStar
      rw [hds]
      norm_num
  · refine ⟨{ beta_alpha := 3 / 10
              beta_D := 9 / 10
              beta_kappa := 1 / 2
              beta_Omega := 1 / 10
              beta_ell := 1 / 5
              beta_alpha_nonneg := by norm_num
              beta_D_nonneg := by norm_num
              beta_kappa_nonneg := by norm_num
              beta_Omega_nonneg := by norm_num
              beta_ell_nonneg := by norm_num }, ?_⟩
    have hw := thm1_c1star_not_necessary_witness
    exact ⟨hw.1, hw.2.1⟩

end GovernanceParams

end WeakLeviathan
