module

public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability
public import WeakLeviathan.Architecture
public import WeakLeviathan.CoalitionsAndFalseAlarms

/-!
# Robust Blackwell Complexity-Immunity of 2-State Public Mediation (Leaf L4.1)

Formalizes the finite-horizon and asymptotic Robust-MDP Blackwell optimality theorem for the
separated Weak Leviathan `(C, M, E)` architecture:
* An adversary may possess an arbitrary (even uncomputable or exponentially large) internal
  memory/belief state type `H`, arbitrary history transitions `nextHist`, and an arbitrary
  non-stationary policy `π : ℕ → H → PublicState → StepChoice q_max` constrained only by the
  `(s, a)`-rectangular monitoring bound `missProb ≤ q_max < 1` and stage-reward caps.
* Under `C1**(q_max)`, uniform finite-horizon optimality holds across EVERY internal type `H`
  and non-stationary policy `π`: `evalHorizon ≤ V_C(δ) + δ^T * β_κ / (1 - δ)`.
* As `T → ∞`, no bounded or unbounded internal state machine can beat stationary cooperation `V_C(δ)`.
* Also proves necessity of stage-reward caps (without caps, a one-shot burst exceeds `V_C(δ)`)
  and packages coalition/false-alarm closed-system robustness.
-/

@[expose] public section

namespace WeakLeviathan

namespace BlackwellImmunity

open WeakLeviathan.Architecture
open WeakLeviathan.GovernanceParams
open WeakLeviathan.CoalitionsAndFalseAlarms

/-- Bounded single-period action and adversarial monitoring-miss choice respecting `q ≤ q_max`. -/
structure StepChoice (q_max : ℝ) where
  coopProb : ℝ
  missProb : ℝ
  coop_nonneg : 0 ≤ coopProb
  coop_le_one : coopProb ≤ 1
  miss_nonneg : 0 ≤ missProb
  miss_le_qmax : missProb ≤ q_max

/-- Arbitrary history-dependent non-stationary policy over internal memory type `H`. -/
structure PolicySpec (H : Type*) (q_max : ℝ) where
  nextHist : ℕ → H → PublicState → Bool → H
  choose : ℕ → H → PublicState → StepChoice q_max

/-- Exact finite-horizon discounted expected payoff against grim-trigger peers on `PublicState`.
`z = .Punish` yields `-β_κ` perpetually; `z = .Cooperate` gives `c * (β_α + δ V_next(.Cooperate))`
plus `(1 - c) * (β_D + δ ((1 - q) V_next(.Punish) + q V_next(.Cooperate)))`. -/
noncomputable def evalHorizon {H : Type*} {q_max : ℝ}
    (p : GovernanceParams) (δ : ℝ) (π : PolicySpec H q_max) :
    ℕ → ℕ → H → PublicState → ℝ
  | 0, _, _, _ => 0
  | T + 1, t, h, .Punish =>
      -p.beta_kappa + δ * evalHorizon p δ π T (t + 1) (π.nextHist t h .Punish false) .Punish
  | T + 1, t, h, .Cooperate =>
      let act := π.choose t h .Cooperate
      let c := act.coopProb
      let q := act.missProb
      let h_coop := π.nextHist t h .Cooperate true
      let h_det := π.nextHist t h .Cooperate true
      let h_miss := π.nextHist t h .Cooperate false
      c * (p.beta_alpha + δ * evalHorizon p δ π T (t + 1) h_coop .Cooperate) +
        (1 - c) * (p.beta_D + δ *
          ((1 - q) * evalHorizon p δ π T (t + 1) h_det .Punish +
           q * evalHorizon p δ π T (t + 1) h_miss .Cooperate))

/-- **Exact punishment path identity (`T`-horizon base and transition)**:
In state `.Punish`, every history and non-stationary policy earns the exact discounted penalty
`V_P(δ) + δ^T * β_κ / (1 - δ)`. -/
theorem l41_punish_state_exact {H : Type*} {q_max : ℝ}
    (p : GovernanceParams) {δ : ℝ} (hδ1 : δ ≠ 1) (π : PolicySpec H q_max) :
    ∀ (T t : ℕ) (h : H),
      evalHorizon p δ π T t h .Punish = p.V_P δ + δ ^ T * (p.beta_kappa / (1 - δ)) := by
  intro T
  induction T with
  | zero =>
    intro t h
    simp only [evalHorizon, pow_zero, one_mul, V_P]
    ring
  | succ T ih =>
    intro t h
    simp only [evalHorizon]
    rw [ih (t + 1) (π.nextHist t h .Punish false)]
    have hne : 1 - δ ≠ 0 := sub_ne_zero.mpr hδ1.symm
    unfold V_P
    rw [pow_succ']
    field_simp [hne]
    ring

/-- Monotone stationary cooperation policy (`coopProb = 1` everywhere). -/
def alwaysCoopPolicy (q_max : ℝ) (hq : 0 ≤ q_max) : PolicySpec Unit q_max where
  nextHist _ _ _ _ := ()
  choose _ _ _ :=
    { coopProb := 1
      missProb := 0
      coop_nonneg := zero_le_one
      coop_le_one := le_rfl
      miss_nonneg := le_rfl
      miss_le_qmax := hq }

/-- Stationary full cooperation on `.Cooperate` achieves exact `V_C(δ) - δ^T * V_C(δ)`. -/
theorem l41_always_coop_exact {q_max : ℝ} (p : GovernanceParams) {δ : ℝ}
    (hδ1 : δ ≠ 1) (hq : 0 ≤ q_max) :
    ∀ (T t : ℕ),
      evalHorizon p δ (alwaysCoopPolicy q_max hq) T t () .Cooperate =
        p.V_C δ - δ ^ T * p.V_C δ := by
  intro T
  induction T with
  | zero =>
    intro t
    simp only [evalHorizon, pow_zero, one_mul, sub_self]
  | succ T ih =>
    intro t
    have ih_eq := ih (t + 1)
    have hact_c : ((alwaysCoopPolicy q_max hq).choose t () .Cooperate).coopProb = 1 := rfl
    have hnext : (alwaysCoopPolicy q_max hq).nextHist t () .Cooperate true = () := rfl
    have hev :
        evalHorizon p δ (alwaysCoopPolicy q_max hq) (T + 1) t () .Cooperate =
          p.beta_alpha + δ * evalHorizon p δ (alwaysCoopPolicy q_max hq) T (t + 1) () .Cooperate := by
      rw [evalHorizon]
      dsimp only
      rw [hact_c, hnext]
      ring
    rw [hev, ih_eq]
    have hne : 1 - δ ≠ 0 := sub_ne_zero.mpr hδ1.symm
    unfold V_C
    rw [pow_succ']
    field_simp [hne]
    ring

/-- **Leaf L4.1a (Uniform finite-horizon Robust-Blackwell upper bound over all internal histories)**:
Under `C1**(q_max)` (`δ ∈ [0, 1)`, `q_max ∈ [0, 1)`, `κ_eff > 0`), for ANY internal state type `H`,
ANY history transition `nextHist`, and ANY non-stationary history-dependent policy `π`, the `T`-period
expected discounted payoff in `.Cooperate` is uniformly bounded above by `V_C(δ) + δ^T β_κ / (1 - δ)`. -/
theorem l41_robust_blackwell_finite_horizon {H : Type*} {q_max : ℝ}
    (p : GovernanceParams) {δ : ℝ}
    (hκ : 0 < p.kappa_eff) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hq0 : 0 ≤ q_max) (hq1 : q_max < 1)
    (hic : p.C1StarStar q_max δ) (π : PolicySpec H q_max) :
    ∀ (T t : ℕ) (h : H),
      evalHorizon p δ π T t h .Cooperate ≤ p.V_C δ + δ ^ T * (p.beta_kappa / (1 - δ)) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have h1δ_ne : 1 - δ ≠ 0 := h1δ.ne'
  have hVP_le_VC : p.V_P δ ≤ p.V_C δ := by
    unfold V_P V_C
    exact div_le_div_of_nonneg_right (by linarith [p.beta_alpha_nonneg, p.beta_kappa_nonneg]) h1δ.le
  have h_one : p.V_one q_max δ ≤ p.V_C δ :=
    (p.thm1_c1starstar_iff_ic hκ hδ0 hδ1 hq0 hq1).1.mp hic
  intro T
  induction T with
  | zero =>
    intro t h
    simp only [evalHorizon, pow_zero, one_mul, V_C]
    have h1 : 0 ≤ p.beta_alpha / (1 - δ) := div_nonneg p.beta_alpha_nonneg h1δ.le
    have h2 : 0 ≤ p.beta_kappa / (1 - δ) := div_nonneg p.beta_kappa_nonneg h1δ.le
    linarith
  | succ T ih =>
    intro t h
    simp only [evalHorizon]
    set act := π.choose t h .Cooperate
    set c := act.coopProb
    set q := act.missProb
    have hc0 : 0 ≤ c := act.coop_nonneg
    have hc1 : c ≤ 1 := act.coop_le_one
    have h1c : 0 ≤ 1 - c := sub_nonneg.mpr hc1
    have hq_nonneg : 0 ≤ q := act.miss_nonneg
    have hq_le : q ≤ q_max := act.miss_le_qmax
    have h_pun := l41_punish_state_exact p hδ1.ne π T (t + 1) (π.nextHist t h .Cooperate true)
    have h_coop_ih := ih (t + 1) (π.nextHist t h .Cooperate true)
    have h_miss_ih := ih (t + 1) (π.nextHist t h .Cooperate false)
    set R : ℝ := δ ^ T * (p.beta_kappa / (1 - δ))
    have hpow : δ ^ (T + 1) = δ * δ ^ T := pow_succ' δ T
    have hR_next : δ * R = δ ^ (T + 1) * (p.beta_kappa / (1 - δ)) := by
      dsimp [R]
      rw [hpow]
      ring
    have hbranch1 :
        p.beta_alpha + δ * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate true) .Cooperate ≤
          p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ)) := by
      have hmul := mul_le_mul_of_nonneg_left h_coop_ih hδ0
      have hdist1 : δ * (p.V_C δ + R) = δ * p.V_C δ + δ * R := by ring
      have hVC_eq : p.beta_alpha + δ * p.V_C δ = p.V_C δ := by
        unfold V_C
        field_simp [h1δ_ne]
        ring
      linarith [hmul, hdist1, hVC_eq, hR_next]
    have hbranch2 :
        p.beta_D + δ * ((1 - q) * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate true) .Punish +
          q * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate false) .Cooperate) ≤
          p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ)) := by
      have hmix_le :
          (1 - q) * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate true) .Punish +
            q * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate false) .Cooperate ≤
            (1 - q_max) * p.V_P δ + q_max * p.V_C δ + R := by
        have hstep1 :
            (1 - q) * (p.V_P δ + R) + q * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate false) .Cooperate ≤
              (1 - q) * (p.V_P δ + R) + q * (p.V_C δ + R) := by
          have hmul := mul_le_mul_of_nonneg_left h_miss_ih hq_nonneg
          linarith
        have hsimp1 : (1 - q) * (p.V_P δ + R) + q * (p.V_C δ + R) =
            (1 - q) * p.V_P δ + q * p.V_C δ + R := by ring
        have hqdiff :
            ((1 - q_max) * p.V_P δ + q_max * p.V_C δ) - ((1 - q) * p.V_P δ + q * p.V_C δ) =
              (q_max - q) * (p.V_C δ - p.V_P δ) := by ring
        have hmono_q : 0 ≤ (q_max - q) * (p.V_C δ - p.V_P δ) :=
          mul_nonneg (sub_nonneg.mpr hq_le) (sub_nonneg.mpr hVP_le_VC)
        rw [h_pun]
        linarith [hstep1, hsimp1, hqdiff, hmono_q]
      have hmul := mul_le_mul_of_nonneg_left hmix_le hδ0
      have hdist2 :
          δ * ((1 - q_max) * p.V_P δ + q_max * p.V_C δ + R) =
            δ * ((1 - q_max) * p.V_P δ + q_max * p.V_C δ) + δ * R := by ring
      have hVone_def : p.V_one q_max δ = p.beta_D + δ * ((1 - q_max) * p.V_P δ + q_max * p.V_C δ) := rfl
      linarith [hmul, hdist2, hVone_def, hR_next, h_one]
    have hcomb1 :
        c * (p.beta_alpha + δ * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate true) .Cooperate) ≤
          c * (p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ))) :=
      mul_le_mul_of_nonneg_left hbranch1 hc0
    have hcomb2 :
        (1 - c) * (p.beta_D + δ * ((1 - q) * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate true) .Punish +
          q * evalHorizon p δ π T (t + 1) (π.nextHist t h .Cooperate false) .Cooperate)) ≤
          (1 - c) * (p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ))) :=
      mul_le_mul_of_nonneg_left hbranch2 h1c
    have hsplit :
        c * (p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ))) +
          (1 - c) * (p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ))) =
            p.V_C δ + δ ^ (T + 1) * (p.beta_kappa / (1 - δ)) := by ring
    linarith [hcomb1, hcomb2, hsplit]

/-- **Leaf L4.1b (Uniform infinite-horizon Blackwell complexity-immunity)**:
For every tolerance `ε > 0`, there exists horizon `T0` such that across ALL future horizons `T ≥ T0`,
ALL internal memory types `H`, and ALL arbitrarily complex non-stationary policies `π`,
expected discounted payoff cannot exceed `V_C(δ) + ε` (matched asymptotically by `alwaysCoopPolicy`). -/
theorem l41_robust_blackwell_asymptotic_optimality
    (p : GovernanceParams) {δ q_max ε : ℝ}
    (hκ : 0 < p.kappa_eff) (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hq0 : 0 ≤ q_max) (hq1 : q_max < 1)
    (hic : p.C1StarStar q_max δ) (hε : 0 < ε) :
    ∃ T0 : ℕ, ∀ (T : ℕ), T0 ≤ T →
      (∀ {H : Type} (π : PolicySpec H q_max) (h0 : H),
        evalHorizon p δ π T 0 h0 .Cooperate ≤ p.V_C δ + ε) ∧
      (p.V_C δ - ε ≤ evalHorizon p δ (alwaysCoopPolicy q_max hq0) T 0 () .Cooperate) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  let B : ℝ := max (p.beta_kappa / (1 - δ)) (p.V_C δ) + 1
  have hBpos : 0 < B := by
    have h1 : 0 ≤ p.beta_kappa / (1 - δ) := div_nonneg p.beta_kappa_nonneg h1δ.le
    have h2 : 0 ≤ p.V_C δ := div_nonneg p.beta_alpha_nonneg h1δ.le
    linarith [le_max_left (p.beta_kappa / (1 - δ)) (p.V_C δ)]
  rcases exists_pow_lt_of_lt_one (div_pos hε hBpos) hδ1 with ⟨T0, hT0⟩
  refine ⟨T0, ?_⟩
  intro T hT
  have hδT_le : δ ^ T ≤ δ ^ T0 := pow_le_pow_of_le_one hδ0 hδ1.le hT
  have hδT_lt : δ ^ T < ε / B := lt_of_le_of_lt hδT_le hT0
  have hδT_mul : δ ^ T * B < ε := (lt_div_iff₀ hBpos).mp hδT_lt
  have hK_le : p.beta_kappa / (1 - δ) ≤ B := by
    linarith [le_max_left (p.beta_kappa / (1 - δ)) (p.V_C δ)]
  have hVC_le : p.V_C δ ≤ B := by
    linarith [le_max_right (p.beta_kappa / (1 - δ)) (p.V_C δ)]
  have hδT_nonneg : 0 ≤ δ ^ T := pow_nonneg hδ0 T
  constructor
  · intro H π h0
    have hfin := l41_robust_blackwell_finite_horizon p hκ hδ0 hδ1 hq0 hq1 hic π T 0 h0
    have hres : δ ^ T * (p.beta_kappa / (1 - δ)) ≤ ε := by
      have : δ ^ T * (p.beta_kappa / (1 - δ)) ≤ δ ^ T * B := mul_le_mul_of_nonneg_left hK_le hδT_nonneg
      linarith
    linarith
  · rw [l41_always_coop_exact p hδ1.ne hq0]
    have hresVC : δ ^ T * p.V_C δ ≤ ε := by
      have : δ ^ T * p.V_C δ ≤ δ ^ T * B := mul_le_mul_of_nonneg_left hVC_le hδT_nonneg
      linarith
    linarith

/-- **Leaf L4.1c (Necessity of bounded stage temptation & false-alarm closed-system closure)**:
1. Without an upper cap on single-period defection burst `B_burst`, violating `V_one q δ ≤ V_C δ`
   strictly breaks Blackwell immunity (`V_C δ < V_one q δ`).
2. Under coalition/false-alarm noise `q_m + r_m < 1` and `δ*(q_m, r_m) ≤ δ`, one-shot defection
   remains strictly or weakly below perpetual false-alarm cooperation `V_C_falseAlarm`. -/
theorem l41_burst_necessity_and_false_alarm_closure
    (p : GovernanceParams) {q_m r_m δ : ℝ}
    (hg : 0 < p.gap) (hκ : 0 < p.kappa_eff)
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hq0 : 0 ≤ q_m) (hq1 : q_m < 1) (hr0 : 0 ≤ r_m) (hr1 : r_m < 1)
    (hqr : q_m + r_m < 1)
    (hic : deltaStarFalseAlarm p q_m r_m ≤ δ) :
    (¬ p.C1StarStar q_m δ → p.V_C δ < p.V_one q_m δ) ∧
      p.V_D q_m δ ≤ V_C_falseAlarm p δ r_m := by
  constructor
  · intro hnot
    by_contra hle
    push Not at hle
    exact hnot ((p.thm1_c1starstar_iff_ic hκ hδ0 hδ1 hq0 hq1).1.mpr hle)
  · exact ((supp_s3_false_alarm_complete p hg hκ hδ0 hδ1 hq0 hq1 hr0 hr1).2.2.1 hqr).1.mpr hic

end BlackwellImmunity

end WeakLeviathan
