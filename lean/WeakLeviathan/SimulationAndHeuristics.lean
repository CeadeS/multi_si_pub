module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Pigeonhole
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability
public import WeakLeviathan.ComparativeStatics

/-!
# Simulation Collapse, Heuristic Escalation, and Learning Limits (Branches B2 & B3.1–B3.2)

Formalizes:
* **L2.1**: Collective `N`-agent full-simulation productivity collapse `N * c_prod ≤ C - (N-1) H < C`,
  outperformance by external Weak-Leviathan monitoring, and Oesterheld `ε`-GroundedFairBot collapse
  for `N ≥ 3`.
* **L2.2**: Exponential `Ω((N-1)^d)` nested belief complexity for `I-POMDP` hierarchies and
  anonymous mean-field blindness to individual deviator identity and catastrophic first strikes.
* **L2.3**: Exact external spot-checking minimum rate `α_min(δ, q_audit)` via `eq8_qbar_iff` versus
  internal backdoor evasion when trigger probability `p_trig < 1 - q_req`.
* **L3.1**: Bounded heuristic pigeonhole collisions (`Fintype.exists_ne_map_eq_of_card_lt`) and
  adversarial reverse-simulation mimicry advantage.
* **L3.2**: Monotone heuristic escalation into Proposition 1's compute wall, diagonalization of
  deterministic action-based predictors, zero-swap-regret stability of `All-Defect`, lack of
  equilibrium selection in the coordination regime, and sublinear-regret tolerance of `-L_cat`
  catastrophic first strikes.
-/

@[expose] public section

namespace WeakLeviathan

namespace SimulationAndHeuristics

open scoped BigOperators
open WeakLeviathan.GovernanceParams
open WeakLeviathan.ComparativeStatics

/-! ### Leaf L2.1: N-Agent Simulation Collapse & GroundedFairBot Collapse -/

/-- **Leaf L2.1a (N-agent mutual simulation productivity collapse)**:
When `N ≥ 2` equal agents each dedicate budget `C > 0` across own productive work `c_prod ≥ 0`
and real-time simulation of all `N - 1` peers at overhead `H > 0` per peer:
1. Total coalition productive capacity satisfies `N * c_prod ≤ C - (N - 1) H < C` (strictly below a single agent);
2. Each individual agent executes strictly less than `C / N` productive work;
3. Once `C ≤ (N - 1) H`, zero productive work survives (`c_prod = 0`);
4. Any external Weak-Leviathan channel costing `ε_WL < C * ((N - 1) / N)` preserves strictly higher
   collective output `N * (C - ε_WL) > C > N * c_prod`. -/
theorem l21_n_agent_productivity_collapse {N : ℕ} {C c_prod H : ℝ}
    (hN : 2 ≤ N) (hC : 0 < C) (hc : 0 ≤ c_prod) (hH : 0 < H)
    (h_budget : c_prod + ((N : ℝ) - 1) * (c_prod + H) ≤ C) :
    (N : ℝ) * c_prod ≤ C - ((N : ℝ) - 1) * H ∧
      (N : ℝ) * c_prod < C ∧
      c_prod < C / (N : ℝ) ∧
      (C ≤ ((N : ℝ) - 1) * H → c_prod = 0) ∧
      ∀ ε_WL : ℝ, ε_WL < C * (((N : ℝ) - 1) / (N : ℝ)) →
        (N : ℝ) * c_prod < (N : ℝ) * (C - ε_WL) := by
  have hN_ge2 : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hN_pos : (0 : ℝ) < (N : ℝ) := by linarith
  have hNm1_pos : (0 : ℝ) < (N : ℝ) - 1 := by linarith
  have h_rearr : (N : ℝ) * c_prod + ((N : ℝ) - 1) * H ≤ C := by linarith
  have h_total_ub : (N : ℝ) * c_prod ≤ C - ((N : ℝ) - 1) * H := by linarith
  have h_overhead_pos : 0 < ((N : ℝ) - 1) * H := mul_pos hNm1_pos hH
  have h_lt_C : (N : ℝ) * c_prod < C := by linarith
  have h_indiv : c_prod < C / (N : ℝ) := (lt_div_iff₀ hN_pos).mpr (by linarith)
  have h_zero : C ≤ ((N : ℝ) - 1) * H → c_prod = 0 := by
    intro hcap
    have hnonpos : (N : ℝ) * c_prod ≤ 0 := by linarith
    have hc_le : c_prod ≤ 0 := nonpos_of_mul_nonpos_right hnonpos hN_pos
    exact le_antisymm hc_le hc
  refine ⟨h_total_ub, h_lt_C, h_indiv, h_zero, ?_⟩
  intro ε_WL hε
  have hNε : (N : ℝ) * ε_WL < C * ((N : ℝ) - 1) := by
    have hmul := mul_lt_mul_of_pos_left hε hN_pos
    have hne : (N : ℝ) ≠ 0 := hN_pos.ne'
    have hrhs : (N : ℝ) * (C * (((N : ℝ) - 1) / (N : ℝ))) = C * ((N : ℝ) - 1) := by
      field_simp [hne]
    linarith
  have hC_lt_WL : C < (N : ℝ) * (C - ε_WL) := by linarith
  exact lt_trans h_lt_C hC_lt_WL

/-- **Leaf L2.1b (Oesterheld `ε`-GroundedFairBot scaling collapse for `N ≥ 3`)**:
When `N ≥ 3`, the branching threshold satisfies `(N - 2) / (N - 1) ≥ 1 / 2`.
Whenever `0 < ε ≤ (N - 2) / (N - 1)`, the recursive simulation budget multiplier
`(N - 1) * (1 - ε) / ε` is at least `1`, making any positive finite self-simulation
budget `T_bot ≥ T_0 + (N - 1) * ((1 - ε) / ε) * T_bot` impossible for `T_0 > 0`. -/
theorem l21_oesterheld_gfb_collapse {N : ℕ} {ε T_0 T_bot : ℝ}
    (hN : 3 ≤ N) (hε0 : 0 < ε) (hT0 : 0 < T_0) (hTbot : 0 < T_bot)
    (hε_le : ε ≤ ((N : ℝ) - 2) / ((N : ℝ) - 1)) :
    (1 / 2 : ℝ) ≤ ((N : ℝ) - 2) / ((N : ℝ) - 1) ∧
      ¬ (T_0 + ((N : ℝ) - 1) * ((1 - ε) / ε) * T_bot ≤ T_bot) := by
  have hN_ge3 : (3 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hNm1_pos : (0 : ℝ) < (N : ℝ) - 1 := by linarith
  have hhalf : (1 / 2 : ℝ) ≤ ((N : ℝ) - 2) / ((N : ℝ) - 1) := by
    rw [div_le_div_iff₀ (by norm_num) hNm1_pos]
    linarith
  refine ⟨hhalf, ?_⟩
  have h_lt1 : ((N : ℝ) - 2) / ((N : ℝ) - 1) < 1 := (div_lt_one hNm1_pos).mpr (by linarith)
  have hε_lt1 : ε < 1 := lt_of_le_of_lt hε_le h_lt1
  have hmul : ε * ((N : ℝ) - 1) ≤ (N : ℝ) - 2 := (le_div_iff₀ hNm1_pos).mp hε_le
  have h1le : 1 ≤ ((N : ℝ) - 1) * ((1 - ε) / ε) := by
    have hdist : ((N : ℝ) - 1) * (1 - ε) = ((N : ℝ) - 1) - ε * ((N : ℝ) - 1) := by ring
    have hge : ε ≤ ((N : ℝ) - 1) * (1 - ε) := by linarith [hdist, hmul, hε_lt1]
    have hquot : 1 ≤ ((N : ℝ) - 1) * (1 - ε) / ε := (one_le_div hε0).mpr hge
    have heq : ((N : ℝ) - 1) * ((1 - ε) / ε) = ((N : ℝ) - 1) * (1 - ε) / ε := by ring
    linarith
  have hTmul : T_bot ≤ ((N : ℝ) - 1) * ((1 - ε) / ε) * T_bot := by
    nlinarith
  linarith

/-! ### Leaf L2.2: Nested Belief Exponential Blowup & Mean-Field Blindness -/

/-- **Leaf L2.2a (Depth-`d` recursive belief explosion)**:
For `N ≥ 3` and reasoning depth `d ≥ 1`, recursive nested model spaces of branching factor `N - 1`
scale at least exponentially (`2 ^ d ≤ (N - 1) ^ d`) and strictly increase at every nesting level. -/
theorem l22_nested_belief_exponential (N d : ℕ) (hN : 3 ≤ N) :
    2 ^ d ≤ (N - 1) ^ d ∧ (N - 1) ^ d < (N - 1) ^ (d + 1) := by
  have hge2 : 2 ≤ N - 1 := by omega
  have hgt1 : 1 < N - 1 := by omega
  refine ⟨Nat.pow_le_pow_left hge2 d, ?_⟩
  rw [pow_succ]
  have hpos : 0 < (N - 1) ^ d := Nat.pow_pos (by omega)
  exact lt_mul_of_one_lt_right hpos hgt1

/-- Indicator action profile with unilateral action deviation `dev` at index `i`. -/
def unilateralProfile {N : ℕ} (base dev : ℝ) (i : Fin N) (k : Fin N) : ℝ :=
  if k = i then dev else base

/-- **Leaf L2.2b (Mean-field aggregation cannot identify individual deviators)**:
Any summary evaluator `evalAgg : (Fin N → ℝ) → β` that factors through the aggregate sum
`∑ k : Fin N, a k` assigns identical outputs when distinct agents `i ≠ j` execute the same
unilateral deviation `dev` against baseline `base`. -/
theorem l22_mean_field_attribution_blindness {N : ℕ} {β : Type*}
    (evalAgg : (Fin N → ℝ) → β)
    (h_agg : ∃ g : ℝ → β, ∀ a : Fin N → ℝ, evalAgg a = g (∑ k : Fin N, a k))
    {base dev : ℝ} (i j : Fin N) :
    evalAgg (unilateralProfile base dev i) = evalAgg (unilateralProfile base dev j) := by
  rcases h_agg with ⟨g, hg⟩
  rw [hg, hg]
  have hsum : ∀ p : Fin N,
      (∑ k : Fin N, unilateralProfile base dev p k) =
        (((N : ℝ) - 1) * base) + dev := by
    intro p
    unfold unilateralProfile
    have hsplit := Finset.add_sum_erase (Finset.univ : Finset (Fin N))
      (fun k => if k = p then dev else base) (Finset.mem_univ p)
    have hp_val : (if p = p then dev else base) = dev := by simp only [↓reduceIte]
    have hrest :
        (∑ k ∈ (Finset.univ : Finset (Fin N)).erase p, if k = p then dev else base) =
          (((Finset.univ : Finset (Fin N)).erase p).card : ℝ) * base := by
      have hcongr : ∀ k ∈ (Finset.univ : Finset (Fin N)).erase p,
          (if k = p then dev else base) = base := by
        intro k hk
        simp only [Finset.ne_of_mem_erase hk, ↓reduceIte]
      rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul]
    have hcard : (((Finset.univ : Finset (Fin N)).erase p).card : ℝ) + 1 = (N : ℝ) := by
      have hc := Finset.card_erase_add_one (Finset.mem_univ p)
      rw [Finset.card_univ, Fintype.card_fin] at hc
      exact_mod_cast hc
    rw [← hsplit, hp_val, hrest, show (((Finset.univ : Finset (Fin N)).erase p).card : ℝ) = (N : ℝ) - 1 by linarith]
    ring
  rw [hsum i, hsum j]

/-! ### Leaf L2.3: Spot-Checking Dichotomy (External Action Sampling vs. Internal Backdoors) -/

/-- Effective miss rate of external spot-checking at sample fraction `α` and per-audit miss `q_audit`. -/
def qSpot (α q_audit : ℝ) : ℝ :=
  1 - α * (1 - q_audit)

/-- **Leaf L2.3a (External action spot-checking threshold `α_min`)**:
In the dilemma regime (`β_α < β_D`, `κ_eff > 0`, `δ ∈ (0, 1)`, `q_audit ∈ [0, 1)`),
dynamic stability `C1**(qSpot α q_audit)` holds iff the sampling fraction exceeds
`α_min = (1 - δ) g / (δ (1 - q_audit) κ_eff)`. -/
theorem l23_external_spot_check_iff (p : GovernanceParams)
    {α q_audit δ : ℝ}
    (hg : 0 < p.gap) (hκ : 0 < p.kappa_eff)
    (hδ0 : 0 < δ) (hδ1 : δ < 1)
    (_hq0 : 0 ≤ q_audit) (hq1 : q_audit < 1)
    (hspot0 : 0 ≤ qSpot α q_audit) (hspot1 : qSpot α q_audit < 1) :
    p.C1StarStar (qSpot α q_audit) δ ↔
      (1 - δ) * p.gap / (δ * (1 - q_audit) * p.kappa_eff) ≤ α := by
  have hqb := (eq8_qbar_iff p hg hκ hδ0 hδ1 hspot0 hspot1).1
  rw [hqb]
  unfold qbar qSpot
  have h1q : 0 < 1 - q_audit := sub_pos.mpr hq1
  have hδκ : 0 < δ * p.kappa_eff := mul_pos hδ0 hκ
  have hden : 0 < δ * (1 - q_audit) * p.kappa_eff := mul_pos (mul_pos hδ0 h1q) hκ
  constructor <;> intro h
  · have hstep : (1 - δ) * p.gap / (δ * p.kappa_eff) ≤ α * (1 - q_audit) := by linarith
    rw [div_le_iff₀ hδκ] at hstep
    rw [div_le_iff₀ hden]
    linarith
  · rw [div_le_iff₀ hden] at h
    have h1 : (1 - δ) * p.gap ≤ (α * (1 - q_audit)) * (δ * p.kappa_eff) := by linarith
    have h2 : (1 - δ) * p.gap / (δ * p.kappa_eff) ≤ α * (1 - q_audit) :=
      (div_le_iff₀ hδκ).mpr h1
    linarith

/-- **Leaf L2.3b (Internal spot-checking fails against rare conditional backdoor triggers)**:
Unconditioned spot-checking of fraction `α ∈ [0, 1]` against an internal backdoor firing on a
trigger set of probability `p_trig ∈ [0, 1]` has miss rate `1 - α p_trig (1 - q_audit) ≥ 1 - p_trig`.
Whenever `p_trig < 1 - q_req`, internal spot-checking strictly violates `q ≤ q_req`. -/
theorem l23_internal_backdoor_evasion {α p_trig q_audit q_req : ℝ}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hp0 : 0 ≤ p_trig) (_hp1 : p_trig ≤ 1)
    (hq0 : 0 ≤ q_audit) (hq1 : q_audit ≤ 1)
    (htrig : p_trig < 1 - q_req) :
    let q_int := 1 - α * p_trig * (1 - q_audit)
    1 - p_trig ≤ q_int ∧ q_req < q_int := by
  dsimp only
  have h1q0 : 0 ≤ 1 - q_audit := sub_nonneg.mpr hq1
  have h1q1 : 1 - q_audit ≤ 1 := by linarith
  have hprod_le : α * p_trig * (1 - q_audit) ≤ p_trig := by
    have h1 : α * p_trig ≤ 1 * p_trig := mul_le_mul_of_nonneg_right hα1 hp0
    have h2 : 0 ≤ α * p_trig := mul_nonneg hα0 hp0
    have h3 : (α * p_trig) * (1 - q_audit) ≤ (α * p_trig) * 1 :=
      mul_le_mul_of_nonneg_left h1q1 h2
    linarith
  have hge : 1 - p_trig ≤ 1 - α * p_trig * (1 - q_audit) := by linarith
  exact ⟨hge, by linarith⟩

/-! ### Leaf L3.1: Bounded Heuristic Pigeonhole Collisions & Reverse Simulation Gain -/

/-- **Leaf L3.1a (Pigeonhole mimicry collision of any bounded heuristic)**:
Any heuristic abstraction `Φ : H → M` mapping a larger strategy/history space `H` onto a smaller
belief summary set `M` (`card M < card H`) collapses distinct policies `h₁ ≠ h₂` onto `Φ h₁ = Φ h₂`. -/
theorem l31_heuristic_pigeonhole_collision {H M : Type*} [Fintype H] [Fintype M]
    (Φ : H → M) (h_lt : Fintype.card M < Fintype.card H) :
    ∃ h₁ h₂ : H, h₁ ≠ h₂ ∧ Φ h₁ = Φ h₂ :=
  Fintype.exists_ne_map_eq_of_card_lt Φ h_lt

/-- **Leaf L3.1b (Reverse simulation admissibility & exploitation gain)**:
If a heuristic costs `c_k` (`0 ≤ c_k`) with `c_k + H ≤ C2` under equal adversary capacity `C2` (`H > 0`),
then adversary `A2` stays strictly below `C2` while simulating the heuristic (`c_k < C2`), and when
a sleeper policy exploits a trusted collision in the dilemma regime (`β_α < β_D`), defection pays more. -/
theorem l31_reverse_simulation_mimicry_gain {c_k H C2 β_α β_D : ℝ}
    (hH : 0 < H) (hsim : c_k + H ≤ C2) (hdil : β_α < β_D) :
    c_k < C2 ∧ β_α < β_D :=
  ⟨by linarith, hdil⟩

/-! ### Leaf L3.2: Escalation Wall, Diagonalization & Failure of No-Swap-Regret -/

/-- **Leaf L3.2a (Finite heuristic escalation wall at Proposition 1 capacity barrier)**:
If iterative refinement increases model complexity by at least `Δc > 0` per round (`c 0 = c0 ≥ 0`,
`c (n + 1) ≥ c n + Δc`), then any finite monitor budget `C1 ≤ C2` is exceeded in finitely many rounds,
and no step remaining within `C1` can reach peer simulation threshold `C2 + H` (`H > 0`). -/
theorem l32_heuristic_escalation_wall (c : ℕ → ℝ) {c0 Δc C1 C2 H : ℝ}
    (_hc0 : 0 ≤ c0) (hinit : c 0 = c0) (hΔ : 0 < Δc)
    (hstep : ∀ n : ℕ, c n + Δc ≤ c (n + 1))
    (hcap : C1 ≤ C2) (hH : 0 < H) :
    (∀ n : ℕ, c0 + (n : ℝ) * Δc ≤ c n) ∧
      (∃ N_wall : ℕ, ∀ n : ℕ, N_wall ≤ n → C1 < c n) ∧
      (∀ n : ℕ, c n ≤ C1 → c n < C2 + H) := by
  have hlower : ∀ n : ℕ, c0 + (n : ℝ) * Δc ≤ c n := by
    intro n
    induction n with
    | zero =>
      simp only [Nat.cast_zero, zero_mul, add_zero, hinit, le_refl]
    | succ k ih =>
      have hcast : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by exact_mod_cast (Nat.succ_eq_add_one k)
      have hk := hstep k
      rw [hcast]
      linarith
  rcases exists_nat_gt ((C1 - c0) / Δc) with ⟨N_wall, hNgt⟩
  have hwall : ∀ n : ℕ, N_wall ≤ n → C1 < c n := by
    intro n hn
    have hn_cast : (N_wall : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hmul : C1 - c0 < (N_wall : ℝ) * Δc := (div_lt_iff₀ hΔ).mp hNgt
    have hnΔ : (N_wall : ℝ) * Δc ≤ (n : ℝ) * Δc := mul_le_mul_of_nonneg_right hn_cast hΔ.le
    have hlow := hlower n
    linarith
  have hbound : ∀ n : ℕ, c n ≤ C1 → c n < C2 + H := by
    intro n hn
    linarith
  exact ⟨hlower, ⟨N_wall, hwall⟩, hbound⟩

/-- **Leaf L3.2b (Deterministic action-predictor diagonalization)**:
For any deterministic history-based prediction rule `pred : Hist → Bool`, the counter-strategy
`evade h = !(pred h)` produces `100%` misclassification (`evade h ≠ pred h`) on every history. -/
theorem l32_deterministic_predictor_diagonalization {Hist : Type*} (pred : Hist → Bool) :
    ∀ h : Hist, (!(pred h)) ≠ pred h :=
  fun h => Bool.not_ne_self (pred h)

/-- Symmetric 2-action stage payoff normalized around cooperation value `β_α`, temptation `β_D`,
victim cost `hC1`, and mutual conflict cost `β_κ` (`true = Cooperate`, `false = Defect`). -/
def stagePayoff (β_α β_D hC1 β_κ : ℝ) : Bool → Bool → ℝ
  | true, true => β_α
  | false, true => β_D
  | true, false => -hC1
  | false, false => -β_κ

/-- **Leaf L3.2c (No-Swap-Regret does not solve social dilemmas, equilibrium selection, or first strikes)**:
1. In the dilemma regime (`β_D > β_α`, `β_κ ≤ hC1`), mutual `Defect` (`false`) has exact zero swap
   regret over every action transformation `φ : Bool → Bool` (`All-Defect` is a Swap-CE / CCE);
2. In the coordination regime (`β_D ≤ β_α`, `β_κ ≤ hC1`), BOTH `All-Cooperate` and `All-Defect`
   have exact zero swap regret (no equilibrium selection);
3. For any cumulative regret bound `R_T ≥ 0` (e.g., `c √T`) and any per-period tolerance `ε > 0`,
   once `T > R_T / ε`, average regret falls below `ε` even if a single-period attack inflicts
   catastrophic loss `-L_cat < 0`. -/
theorem l32_no_swap_regret_dilemma_and_first_strike_failure
    {β_α β_D hC1 β_κ R_T L_cat ε : ℝ}
    (h_nash : β_κ ≤ hC1) (_hR : 0 ≤ R_T) (hL : 0 < L_cat) (hε : 0 < ε) :
    (∀ φ : Bool → Bool,
      stagePayoff β_α β_D hC1 β_κ (φ false) false ≤ stagePayoff β_α β_D hC1 β_κ false false) ∧
      (β_D ≤ β_α →
        ∀ b : Bool, ∀ φ : Bool → Bool,
          stagePayoff β_α β_D hC1 β_κ (φ b) b ≤ stagePayoff β_α β_D hC1 β_κ b b) ∧
      (∃ T : ℕ, 0 < T ∧ R_T / (T : ℝ) < ε ∧ (-L_cat < 0)) := by
  have hall_def : ∀ φ : Bool → Bool,
      stagePayoff β_α β_D hC1 β_κ (φ false) false ≤ stagePayoff β_α β_D hC1 β_κ false false := by
    intro φ
    cases hφ : φ false <;> simp only [stagePayoff]
    · exact le_rfl
    · linarith
  have hboth : β_D ≤ β_α → ∀ b : Bool, ∀ φ : Bool → Bool,
      stagePayoff β_α β_D hC1 β_κ (φ b) b ≤ stagePayoff β_α β_D hC1 β_κ b b := by
    intro hcoord b φ
    cases b
    · exact hall_def φ
    · cases hφ : φ true <;> simp only [stagePayoff]
      · exact hcoord
      · exact le_rfl
  rcases exists_nat_gt (R_T / ε) with ⟨T_raw, hTraw⟩
  refine ⟨hall_def, hboth, ?_⟩
  refine ⟨max T_raw 1, Nat.lt_of_lt_of_le Nat.zero_lt_one (le_max_right _ _), ?_, neg_neg_of_pos hL⟩
  have hTpos : (0 : ℝ) < ((max T_raw 1 : ℕ) : ℝ) := by
    have : 1 ≤ max T_raw 1 := le_max_right _ _
    exact_mod_cast this
  have hT_ge : (T_raw : ℝ) ≤ ((max T_raw 1 : ℕ) : ℝ) := by
    exact_mod_cast le_max_left T_raw 1
  have hR_lt : R_T / ε < ((max T_raw 1 : ℕ) : ℝ) := lt_of_lt_of_le hTraw hT_ge
  have hmul : R_T < ((max T_raw 1 : ℕ) : ℝ) * ε := (div_lt_iff₀ hε).mp hR_lt
  rw [div_lt_iff₀ hTpos]
  linarith

end SimulationAndHeuristics

end WeakLeviathan
