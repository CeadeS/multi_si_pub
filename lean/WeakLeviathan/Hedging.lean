module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Slope
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import Mathlib.Topology.Order.IntermediateValue

/-!
# Strategic Hedging on Shared Substrates (Main Text Section 2.1 & Supplementary Section S1)

Formalizes:
* Main Text Lemma 1 (`lem:hedging`): under assumptions (i) `σ(0) < 1`, (ii) `C_H < L(1)`,
  and (iii) `ρ(0) > γ`, zero hedging (`p = 0`) is strictly dominated by rare hedging
  and dynamically unstable under replicator dynamics.
* Supplementary Section S1: saturation bound `(S1)` yielding `π_H(1) < π_NH(1)`,
  existence of an interior equilibrium `p* ∈ (0, 1)`, negative payoff-difference
  derivative `(S3)` at `p*`, absence of the `p = 0` rest point under symmetric
  mutation `μ > 0`, global existence of mutated interior rest points, and local
  persistence `p*(μ) ∈ (p* - ε, p* + ε)` as `μ → 0⁺`.
-/

@[expose] public section

namespace WeakLeviathan

/-- Population hedging model of Main Text Section 2.1 (Eqs. `eq:payoff_hedge`–`eq:payoff_nonhedge`). -/
structure HedgingModel where
  R : ℝ
  γ : ℝ
  h : ℝ
  C_H : ℝ
  ρ : ℝ → ℝ
  σ : ℝ → ℝ
  L : ℝ → ℝ
  R_pos : 0 < R
  γ_pos : 0 < γ
  h_pos : 0 < h
  h_lt_one : h < 1
  C_H_pos : 0 < C_H

namespace HedgingModel

/-- Payoff to Hedging at hedger fraction `p` (Eq. `eq:payoff_hedge`). -/
def piH (m : HedgingModel) (p : ℝ) : ℝ :=
  m.R * (1 - m.h) * m.γ + m.R * m.h * m.ρ p - m.C_H

/-- Payoff to Non-Hedging at hedger fraction `p` (Eq. `eq:payoff_nonhedge`). -/
def piNH (m : HedgingModel) (p : ℝ) : ℝ :=
  m.R * m.γ * m.σ p - m.L (1 - p)

/-- Replicator right-hand side `p(1 - p)[π_H(p) - π_NH(p)]`. -/
def replicatorRHS (m : HedgingModel) (p : ℝ) : ℝ :=
  p * (1 - p) * (m.piH p - m.piNH p)

/-- Mutation–selection replicator right-hand side `p(1 - p)[π_H(p) - π_NH(p)] + μ(1 - 2p)` (Eq. `S5`). -/
def replicatorMutRHS (m : HedgingModel) (μ p : ℝ) : ℝ :=
  m.replicatorRHS p + μ * (1 - 2 * p)

/-- Hypotheses (i)–(iii) of Main Text Lemma 1 (`lem:hedging`). -/
structure Lemma1Hypotheses (m : HedgingModel) : Prop where
  sigma_zero_lt_one : m.σ 0 < 1
  cost_lt_loss : m.C_H < m.L 1
  defense_beats_prod : m.γ < m.ρ 0

/-- Exact algebraic decomposition of the rare-hedger payoff advantage in the proof of Lemma 1. -/
theorem lemma1_payoff_diff_zero (m : HedgingModel) :
    m.piH 0 - m.piNH 0 =
      m.R * m.γ * ((1 - m.h) + m.h * (m.ρ 0 / m.γ) - m.σ 0) + m.L 1 - m.C_H := by
  unfold piH piNH
  simp only [sub_zero]
  have hγ : m.γ ≠ 0 := m.γ_pos.ne'
  field_simp
  ring

/-- **Main Text Lemma 1 (`lem:hedging`, payoff dominance at `p = 0`)**:
Under assumptions (i)–(iii), a rare hedger earns strictly higher expected payoff than
a non-hedger at `p = 0`, i.e., `π_H(0) > π_NH(0)`. -/
theorem lemma1_hedging_dominates_at_zero (m : HedgingModel) (hyp : m.Lemma1Hypotheses) :
    m.piNH 0 < m.piH 0 := by
  have hid :
      m.piH 0 - m.piNH 0 =
        m.R * m.γ * (1 - m.σ 0) + m.R * m.h * (m.ρ 0 - m.γ) + (m.L 1 - m.C_H) := by
    unfold piH piNH
    simp only [sub_zero]
    ring
  have t1 : 0 < m.R * m.γ * (1 - m.σ 0) := by
    have h1 : 0 < 1 - m.σ 0 := sub_pos.mpr hyp.sigma_zero_lt_one
    positivity [m.R_pos, m.γ_pos]
  have t2 : 0 < m.R * m.h * (m.ρ 0 - m.γ) := by
    have h2 : 0 < m.ρ 0 - m.γ := sub_pos.mpr hyp.defense_beats_prod
    positivity [m.R_pos, m.h_pos]
  have t3 : 0 < m.L 1 - m.C_H := sub_pos.mpr hyp.cost_lt_loss
  linarith

/-- No evolutionarily stable strategy has `p = 0`: any ESS candidate on `[0, 1]`
must satisfy `p > 0` because `π_H(0) > π_NH(0)` lets rare hedgers invade `p = 0`. -/
theorem lemma1_no_zero_hedging_ess (m : HedgingModel) (hyp : m.Lemma1Hypotheses) :
    ¬ (m.piH 0 ≤ m.piNH 0) ∧
      ∀ p ∈ Set.Icc (0 : ℝ) 1, (p = 0 → m.piH 0 ≤ m.piNH 0) → 0 < p := by
  have hdom := m.lemma1_hedging_dominates_at_zero hyp
  refine ⟨not_le.mpr hdom, ?_⟩
  intro p hp h_ess
  rcases eq_or_lt_of_le hp.1 with rfl | hpos
  · exact False.elim ((not_le.mpr hdom) (h_ess rfl))
  · exact hpos

/-- Helper: continuity of `π_H` and `π_NH` at `p` from continuity of `ρ`, `σ` at `p` and `L` at `1 - p`. -/
lemma continuousAt_piH_piNH (m : HedgingModel) {p : ℝ}
    (hρ : ContinuousAt m.ρ p) (hσ : ContinuousAt m.σ p) (hL : ContinuousAt m.L (1 - p)) :
    ContinuousAt m.piH p ∧ ContinuousAt m.piNH p := by
  constructor
  · unfold piH
    exact ((continuousAt_const.add (continuousAt_const.mul hρ)).sub continuousAt_const)
  · unfold piNH
    have hsub : ContinuousAt (fun x : ℝ => 1 - x) p := continuousAt_const.sub continuousAt_id
    exact (continuousAt_const.mul hσ).sub (hL.comp hsub)

/-- **Main Text Lemma 1 (`lem:hedging`, replicator instability near `p = 0`)**:
Under assumptions (i)–(iii) and continuity of `π_H`, `π_NH` at `0`, there exists a neighborhood
`(0, ε)` where `dp/dt = p(1 - p)[π_H(p) - π_NH(p)] > 0`. -/
theorem lemma1_replicator_instability_near_zero (m : HedgingModel) (hyp : m.Lemma1Hypotheses)
    (hcH : ContinuousAt m.piH 0) (hcNH : ContinuousAt m.piNH 0) :
    ∃ ε > 0, ∀ p ∈ Set.Ioo (0 : ℝ) ε, 0 < m.replicatorRHS p := by
  have hdiff_cont : ContinuousAt (fun x => m.piH x - m.piNH x) 0 := hcH.sub hcNH
  have hpos0 : 0 < m.piH 0 - m.piNH 0 := sub_pos.mpr (m.lemma1_hedging_dominates_at_zero hyp)
  have hev : ∀ᶠ x in nhds (0 : ℝ), 0 < m.piH x - m.piNH x :=
    hdiff_cont.eventually (lt_mem_nhds hpos0)
  rw [Metric.eventually_nhds_iff] at hev
  rcases hev with ⟨δ, hδ_pos, hδ⟩
  refine ⟨min δ 1, lt_min hδ_pos one_pos, ?_⟩
  intro p hp
  have hp_pos : 0 < p := hp.1
  have hp_lt_δ : p < δ := lt_of_lt_of_le hp.2 (min_le_left _ _)
  have hp_lt_one : p < 1 := lt_of_lt_of_le hp.2 (min_le_right _ _)
  have habs : dist p 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hp_pos]
    exact hp_lt_δ
  have hdiff_pos : 0 < m.piH p - m.piNH p := hδ habs
  have h1p : 0 < 1 - p := sub_pos.mpr hp_lt_one
  unfold replicatorRHS
  positivity

/-- Saturation condition `(S1)` of Supplementary Material Section S1. -/
def SaturationBound (m : HedgingModel) : Prop :=
  m.ρ 1 < m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h)

/-- **Supplementary Section S1 (limiting saturation form)**:
When `σ(1) = 1` and `L(0) = 0`, saturation bound `(S1)` simplifies to `ρ(1) < γ + C_H / (R h)`. -/
theorem supp_s1_saturation_limit (m : HedgingModel)
    (hσ1 : m.σ 1 = 1) (hL0 : m.L 0 = 0) :
    m.SaturationBound ↔ m.ρ 1 < m.γ + m.C_H / (m.R * m.h) := by
  unfold SaturationBound
  rw [hσ1, hL0]
  have hEq :
      m.γ + m.γ * (1 - 1) / m.h + (m.C_H - 0) / (m.R * m.h) =
        m.γ + m.C_H / (m.R * m.h) := by
    ring
  rw [hEq]

/-- **Supplementary Section S1 (`π_H(1) < π_NH(1)`)**:
Saturation bound `(S1)` is equivalent to `π_H(1) < π_NH(1)`. -/
theorem supp_s1_payoff_at_one_lt (m : HedgingModel) :
    m.SaturationBound ↔ m.piH 1 < m.piNH 1 := by
  unfold SaturationBound piH piNH
  simp only [sub_self]
  have hR : m.R ≠ 0 := m.R_pos.ne'
  have hh : m.h ≠ 0 := m.h_pos.ne'
  have hRh : 0 < m.R * m.h := mul_pos m.R_pos m.h_pos
  have hEq :
      m.R * m.h * (m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h) - m.ρ 1) =
        (m.R * m.γ * m.σ 1 - m.L 0) - (m.R * (1 - m.h) * m.γ + m.R * m.h * m.ρ 1 - m.C_H) := by
    field_simp
    ring
  constructor
  · intro hsat
    have hpos : 0 < m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h) - m.ρ 1 :=
      sub_pos.mpr hsat
    have hmul : 0 < m.R * m.h * (m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h) - m.ρ 1) :=
      mul_pos hRh hpos
    linarith
  · intro hlt
    have hmul : 0 < m.R * m.h * (m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h) - m.ρ 1) := by
      linarith
    have hpos : 0 < m.γ + m.γ * (m.σ 1 - 1) / m.h + (m.C_H - m.L 0) / (m.R * m.h) - m.ρ 1 := by
      nlinarith
    linarith

/-- **Supplementary Section S1 (Existence of interior equilibrium `p* ∈ (0, 1)`)**:
Under Lemma 1 assumptions, saturation `(S1)`, and continuity on `[0, 1]`, there exists
an interior equilibrium `p* ∈ (0, 1)` where `π_H(p*) = π_NH(p*)` and `replicatorRHS(p*) = 0`. -/
theorem supp_s1_interior_equilibrium_exists (m : HedgingModel)
    (hyp : m.Lemma1Hypotheses) (hsat : m.SaturationBound)
    (hcH : ContinuousOn m.piH (Set.Icc 0 1)) (hcNH : ContinuousOn m.piNH (Set.Icc 0 1)) :
    ∃ p_star ∈ Set.Ioo (0 : ℝ) 1,
      m.piH p_star = m.piNH p_star ∧ m.replicatorRHS p_star = 0 := by
  let f : ℝ → ℝ := fun p => m.piH p - m.piNH p
  have hf_cont : ContinuousOn f (Set.Icc 0 1) := hcH.sub hcNH
  have hf0 : 0 < f 0 := sub_pos.mpr (m.lemma1_hedging_dominates_at_zero hyp)
  have hf1 : f 1 < 0 := sub_neg.mpr ((m.supp_s1_payoff_at_one_lt).mp hsat)
  have hmem : (0 : ℝ) ∈ Set.Icc (f 1) (f 0) := ⟨hf1.le, hf0.le⟩
  have hivt := intermediate_value_Icc' (show (0 : ℝ) ≤ 1 by norm_num) hf_cont hmem
  rcases hivt with ⟨p_star, hp_icc, hp_zero⟩
  have hp_ne_0 : p_star ≠ 0 := by
    intro h0
    rw [h0] at hp_zero
    linarith
  have hp_ne_1 : p_star ≠ 1 := by
    intro h1
    rw [h1] at hp_zero
    linarith
  have hp_ioo : p_star ∈ Set.Ioo (0 : ℝ) 1 :=
    ⟨lt_of_le_of_ne hp_icc.1 (Ne.symm hp_ne_0), lt_of_le_of_ne hp_icc.2 hp_ne_1⟩
  have heq : m.piH p_star = m.piNH p_star := sub_eq_zero.mp hp_zero
  have hrep : m.replicatorRHS p_star = 0 := by
    unfold replicatorRHS
    rw [heq, sub_self, mul_zero]
  exact ⟨p_star, hp_ioo, heq, hrep⟩

/-- **Supplementary Section S1 (Eq. `S3`: negative derivative at `p*`)**:
Computing the exact derivative of `π_H(p) - π_NH(p)` via the chain rule on `L(1 - p)`:
given `ρ' < 0`, `σ' > 0`, and `L' ≥ 0`, the payoff-difference derivative equals
`R h ρ' - R γ σ' - L' < 0`, establishing asymptotic stability under replicator dynamics. -/
theorem supp_s1_asymptotic_stability_deriv (m : HedgingModel)
    {p_star ρ' σ' L' : ℝ}
    (hρ : HasDerivAt m.ρ ρ' p_star)
    (hσ : HasDerivAt m.σ σ' p_star)
    (hL : HasDerivAt m.L L' (1 - p_star))
    (hρ_neg : ρ' < 0) (hσ_pos : 0 < σ') (hL_nonneg : 0 ≤ L') :
    HasDerivAt (fun p => m.piH p - m.piNH p) (m.R * m.h * ρ' - m.R * m.γ * σ' - L') p_star ∧
      m.R * m.h * ρ' - m.R * m.γ * σ' - L' < 0 := by
  have hd_H : HasDerivAt m.piH (m.R * m.h * ρ') p_star := by
    unfold piH
    have h1 : HasDerivAt (fun p => m.R * (1 - m.h) * m.γ + m.R * m.h * m.ρ p)
        (0 + m.R * m.h * ρ') p_star :=
      (hasDerivAt_const p_star _).add (hρ.const_mul (m.R * m.h))
    simpa [zero_add] using h1.sub_const m.C_H
  have hd_Lcomp : HasDerivAt (fun p => m.L (1 - p)) (L' * (-1)) p_star := by
    have h_inner : HasDerivAt (fun p : ℝ => 1 - p) (-1) p_star := by
      simpa using (hasDerivAt_id p_star).const_sub (1 : ℝ)
    exact hL.comp p_star h_inner
  have hd_NH : HasDerivAt m.piNH (m.R * m.γ * σ' - L' * (-1)) p_star := by
    unfold piNH
    exact (hσ.const_mul (m.R * m.γ)).sub hd_Lcomp
  have hd_diff : HasDerivAt (fun p => m.piH p - m.piNH p)
      (m.R * m.h * ρ' - (m.R * m.γ * σ' - L' * (-1))) p_star := hd_H.sub hd_NH
  have hderiv_eq : m.R * m.h * ρ' - (m.R * m.γ * σ' - L' * (-1)) =
      m.R * m.h * ρ' - m.R * m.γ * σ' - L' := by ring
  rw [hderiv_eq] at hd_diff
  refine ⟨hd_diff, ?_⟩
  have t1 : m.R * m.h * ρ' < 0 := mul_neg_of_pos_of_neg (mul_pos m.R_pos m.h_pos) hρ_neg
  have t2 : 0 < m.R * m.γ * σ' := mul_pos (mul_pos m.R_pos m.γ_pos) hσ_pos
  linarith

/-- **Supplementary Section S1 (No `p = 0` or `p = 1` rest point under mutation)**:
For every `μ > 0`, `replicatorMutRHS μ 0 = μ > 0` and `replicatorMutRHS μ 1 = -μ < 0`. -/
theorem supp_s1_mutation_boundary_signs (m : HedgingModel) {μ : ℝ} (hμ : 0 < μ) :
    m.replicatorMutRHS μ 0 = μ ∧ 0 < m.replicatorMutRHS μ 0 ∧
      m.replicatorMutRHS μ 1 = -μ ∧ m.replicatorMutRHS μ 1 < 0 := by
  unfold replicatorMutRHS replicatorRHS
  refine ⟨by ring, by linarith, by ring, by linarith⟩

/-- **Supplementary Section S1 (Interior rest point under any positive mutation)**:
With `μ > 0` and continuous payoffs on `[0, 1]`, the mutated dynamics always possess
an interior rest point `p*(μ) ∈ (0, 1)`. -/
theorem supp_s1_mutation_interior_rest_point_exists (m : HedgingModel)
    {μ : ℝ} (hμ : 0 < μ) (hc : ContinuousOn m.replicatorRHS (Set.Icc 0 1)) :
    ∃ p_mu ∈ Set.Ioo (0 : ℝ) 1, m.replicatorMutRHS μ p_mu = 0 := by
  have hc_mut : ContinuousOn (m.replicatorMutRHS μ) (Set.Icc 0 1) := by
    unfold replicatorMutRHS
    exact hc.add (continuousOn_const.mul (continuousOn_const.sub (continuousOn_const.mul continuousOn_id)))
  have hsigns := m.supp_s1_mutation_boundary_signs hμ
  have hmem : (0 : ℝ) ∈ Set.Icc (m.replicatorMutRHS μ 1) (m.replicatorMutRHS μ 0) :=
    ⟨hsigns.2.2.2.le, hsigns.2.1.le⟩
  have hivt := intermediate_value_Icc' (show (0 : ℝ) ≤ 1 by norm_num) hc_mut hmem
  rcases hivt with ⟨p_mu, hp_icc, hp_zero⟩
  have hp_ne_0 : p_mu ≠ 0 := by
    intro h0
    rw [h0, hsigns.1] at hp_zero
    linarith
  have hp_ne_1 : p_mu ≠ 1 := by
    intro h1
    rw [h1, hsigns.2.2.1] at hp_zero
    linarith
  exact ⟨p_mu, ⟨lt_of_le_of_ne hp_icc.1 (Ne.symm hp_ne_0), lt_of_le_of_ne hp_icc.2 hp_ne_1⟩, hp_zero⟩

/-- Helper relating `HasDerivAt` at a negative slope to strict sign change in a neighborhood. -/
private lemma exists_sign_brackets_of_hasDerivAt_neg {f : ℝ → ℝ} {p_star d : ℝ}
    (hzero : f p_star = 0) (hd : HasDerivAt f d p_star) (hd_neg : d < 0)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ η ∈ Set.Ioo (0 : ℝ) ε, 0 < f (p_star - η) ∧ f (p_star + η) < 0 := by
  have hlim := hasDerivAt_iff_tendsto_slope.mp hd
  rw [Metric.tendsto_nhdsWithin_nhds] at hlim
  have hhalf : 0 < (-d) / 2 := by linarith
  rcases hlim ((-d) / 2) hhalf with ⟨δ, hδ_pos, hδ⟩
  let η : ℝ := min (ε / 2) (δ / 2)
  have hη_pos : 0 < η := lt_min (half_pos hε) (half_pos hδ_pos)
  have hη_lt_ε : η < ε := lt_of_le_of_lt (min_le_left _ _) (half_lt_self hε)
  have hη_lt_δ : η < δ := lt_of_le_of_lt (min_le_right _ _) (half_lt_self hδ_pos)
  have hpos_slope : f (p_star + η) / η < d + (-d) / 2 := by
    have hmem : p_star + η ∈ ({p_star}ᶜ : Set ℝ) := by
      simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
      linarith
    have hdist : dist (p_star + η) p_star < δ := by
      rw [Real.dist_eq]
      simpa [add_sub_cancel_left, abs_of_pos hη_pos] using hη_lt_δ
    have hsl := hδ hmem hdist
    rw [Real.dist_eq, abs_lt] at hsl
    have h1 : (p_star + η - p_star)⁻¹ * (f (p_star + η) - f p_star) = f (p_star + η) / η := by
      rw [hzero, sub_zero, add_sub_cancel_left, inv_mul_eq_div]
    have h2 : slope f p_star (p_star + η) = (p_star + η - p_star)⁻¹ * (f (p_star + η) - f p_star) := by
      rw [slope_def_field, inv_mul_eq_div]
    linarith [hsl.2, h1, h2]
  have hneg_slope : f (p_star - η) / (-η) < d + (-d) / 2 := by
    have hmem : p_star - η ∈ ({p_star}ᶜ : Set ℝ) := by
      simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
      linarith
    have hdist : dist (p_star - η) p_star < δ := by
      rw [Real.dist_eq]
      have : p_star - η - p_star = -η := by ring
      rw [this, abs_neg, abs_of_pos hη_pos]
      exact hη_lt_δ
    have hsl := hδ hmem hdist
    rw [Real.dist_eq, abs_lt] at hsl
    have h1 : (p_star - η - p_star)⁻¹ * (f (p_star - η) - f p_star) = f (p_star - η) / (-η) := by
      rw [hzero, sub_zero]
      have : p_star - η - p_star = -η := by ring
      rw [this, inv_mul_eq_div]
    have h2 : slope f p_star (p_star - η) = (p_star - η - p_star)⁻¹ * (f (p_star - η) - f p_star) := by
      rw [slope_def_field, inv_mul_eq_div]
    linarith [hsl.2, h1, h2]
  have hright : f (p_star + η) < 0 := by
    have hbd : f (p_star + η) / η < 0 := by linarith
    have : f (p_star + η) = (f (p_star + η) / η) * η := by field_simp [hη_pos.ne']
    nlinarith
  have hleft : 0 < f (p_star - η) := by
    have hbd : f (p_star - η) / (-η) < 0 := by linarith
    have : f (p_star - η) = (f (p_star - η) / (-η)) * (-η) := by field_simp [hη_pos.ne']
    nlinarith
  exact ⟨η, ⟨hη_pos, hη_lt_ε⟩, hleft, hright⟩

/-- **Supplementary Section S1 (Persistence `p*(μ) → p*` as `μ → 0⁺`)**:
At any hyperbolic asymptotically stable interior rest point `p* ∈ (0, 1)` where
`replicatorRHS p* = 0` and `(d/dp replicatorRHS)(p*) = d < 0`, for every `ε > 0`
there exists `μ_0 > 0` such that every `μ ∈ (0, μ_0)` has a mutated rest point
`p*(μ) ∈ (p* - ε, p* + ε) ∩ (0, 1)`. -/
theorem supp_s1_mutation_persistence (m : HedgingModel)
    {p_star d : ℝ} (hp : p_star ∈ Set.Ioo (0 : ℝ) 1)
    (hzero : m.replicatorRHS p_star = 0) (hd : HasDerivAt m.replicatorRHS d p_star) (hd_neg : d < 0)
    (hc : ContinuousOn m.replicatorRHS (Set.Icc 0 1))
    {ε : ℝ} (hε : 0 < ε) :
    ∃ μ0 > 0, ∀ μ ∈ Set.Ioo (0 : ℝ) μ0,
      ∃ p_mu ∈ Set.Ioo (0 : ℝ) 1, |p_mu - p_star| < ε ∧ m.replicatorMutRHS μ p_mu = 0 := by
  let ε' : ℝ := min ε (min p_star (1 - p_star))
  have hε'_pos : 0 < ε' := by
    have h1 : 0 < p_star := hp.1
    have h2 : 0 < 1 - p_star := sub_pos.mpr hp.2
    positivity
  rcases exists_sign_brackets_of_hasDerivAt_neg hzero hd hd_neg hε'_pos with ⟨η, hη, hleft, hright⟩
  have hη_pos : 0 < η := hη.1
  have hη_lt_ε : η < ε := lt_of_lt_of_le hη.2 (min_le_left _ _)
  have hη_lt_p : η < p_star := lt_of_lt_of_le hη.2 ((min_le_right _ _).trans (min_le_left _ _))
  have hη_lt_1p : η < 1 - p_star := lt_of_lt_of_le hη.2 ((min_le_right _ _).trans (min_le_right _ _))
  let a : ℝ := p_star - η
  let b : ℝ := p_star + η
  have ha_pos : 0 < a := sub_pos.mpr hη_lt_p
  have hb_lt_one : b < 1 := by linarith
  have hab : a ≤ b := by linarith
  have hsub : Set.Icc a b ⊆ Set.Icc 0 1 := by
    intro x hx
    exact ⟨ha_pos.le.trans hx.1, hx.2.trans hb_lt_one.le⟩
  let M : ℝ := max (|1 - 2 * a|) (|1 - 2 * b|) + 1
  have hM_pos : 0 < M := by positivity
  let gap : ℝ := min (m.replicatorRHS a) (-m.replicatorRHS b)
  have hgap_pos : 0 < gap := lt_min hleft (neg_pos.mpr hright)
  refine ⟨gap / M, div_pos hgap_pos hM_pos, ?_⟩
  intro μ hμ
  have hμ_pos : 0 < μ := hμ.1
  have hμM_lt : μ * M < gap := (lt_div_iff₀ hM_pos).mp hμ.2
  have hMa : |1 - 2 * a| < M := by linarith [le_max_left (|1 - 2 * a|) (|1 - 2 * b|)]
  have hMb : |1 - 2 * b| < M := by linarith [le_max_right (|1 - 2 * a|) (|1 - 2 * b|)]
  have hmut_a_pos : 0 < m.replicatorMutRHS μ a := by
    unfold replicatorMutRHS
    have h1 : -(μ * M) < μ * (1 - 2 * a) := by
      have hle : -(1 - 2 * a) ≤ |1 - 2 * a| := neg_le_abs _
      nlinarith
    have hga : gap ≤ m.replicatorRHS a := min_le_left _ _
    linarith
  have hmut_b_neg : m.replicatorMutRHS μ b < 0 := by
    unfold replicatorMutRHS
    have h1 : μ * (1 - 2 * b) < μ * M := by
      have hle : 1 - 2 * b ≤ |1 - 2 * b| := le_abs_self _
      nlinarith
    have hgb : gap ≤ -m.replicatorRHS b := min_le_right _ _
    linarith
  have hc_mut : ContinuousOn (m.replicatorMutRHS μ) (Set.Icc a b) := by
    unfold replicatorMutRHS
    exact (hc.mono hsub).add
      (continuousOn_const.mul (continuousOn_const.sub (continuousOn_const.mul continuousOn_id)))
  have hmem : (0 : ℝ) ∈ Set.Icc (m.replicatorMutRHS μ b) (m.replicatorMutRHS μ a) :=
    ⟨hmut_b_neg.le, hmut_a_pos.le⟩
  rcases intermediate_value_Icc' hab hc_mut hmem with ⟨p_mu, hp_icc, hp_zero⟩
  have hp_ioo01 : p_mu ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_of_lt_of_le ha_pos hp_icc.1, lt_of_le_of_lt hp_icc.2 hb_lt_one⟩
  have hdist : |p_mu - p_star| < ε := by
    rw [abs_lt]
    constructor <;> linarith [hp_icc.1, hp_icc.2]
  exact ⟨p_mu, hp_ioo01, hdist, hp_zero⟩

end HedgingModel

end WeakLeviathan
