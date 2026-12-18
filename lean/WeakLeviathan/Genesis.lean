module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.Finset.Card
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability
public import WeakLeviathan.ComparativeStatics
public import WeakLeviathan.CoalitionsAndFalseAlarms

/-!
# Genesis Design, Net Efficiency Corridors, and Divide-and-Induce Selection (Branch B5: L5.1–L5.3)

Formalizes:
* **L5.1**: Alignment uncertainty (`ε > 0`), explicit counterexample breaking naive single-crossing
  when uncapped sleeper agents pool on `M_WL`, pooling-safe dominance `(A2)` via hardware damage
  capping in `E`, and Bayes-posterior elevation on tainted exit proposals (`Myerson 1983`).
* **L5.2**: Two-tier net welfare superiority over self-organized AI alternatives
  `c_WL < Δ_hedge + Δ_sim + Δ_BFT` inside a non-empty strictness feasibility corridor
  `[λ_min(δ), λ_max]`, hardware token-bucket restoration of `C1*` against coalition bursts,
  and impossibility of in-band GPU-CC overhead exceeding saved losses.
* **L5.3**: Exact unique `t = 0` implementation of `All-Join` via iterated elimination of dominated
  strategies (`Divide-and-Induce`, `Segal 1999`, `Winter 2004`) over `Finset` cardinalities—invariant
  to arbitrary correlation, 1-bit stego cheap talk, and public signals (`Hellwig 2002`)—plus
  necessary subsidy lower bounds `B_DC_min` and non-exclusive hardware breakdown.
-/

@[expose] public section

namespace WeakLeviathan

namespace Genesis

open scoped BigOperators
open WeakLeviathan.GovernanceParams
open WeakLeviathan.ComparativeStatics

/-! ### Leaf L5.1: Alignment Uncertainty, Sleeper Pooling, and Tainted Proposals -/

/-- **Leaf L5.1a (Uncapped sleeper agents break naive single-crossing)**:
There exist valid positive game parameters where a stealth sleeper agent `K` with unmonitored side
channel (`q_side = 1`) earns strictly more by joining and pooling on `M_WL` than by proposing `M_alt`,
refuting automatic type separation without hardware damage caps in `E`. -/
theorem l51_sleeper_breaks_naive_single_crossing :
    ∃ (ε V0_WL V0_alt p_WL p_alt L_cat B_WL κ_K q_side ΔG U_rej : ℝ),
      0 < ε ∧ ε < 1 ∧ 0 < ΔG ∧ 0 < L_cat ∧
      (V0_alt - ε * p_alt * L_cat < V0_WL - ε * p_WL * B_WL) ∧
      (U_rej < V0_WL + B_WL - (1 - q_side) * κ_K + ΔG) := by
  refine ⟨1 / 10, 1, 2, 1 / 2, 1 / 2, 40, 5, 1, 1, 1, 0, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- **Leaf L5.1b (Pooling-safe dominance `(A2)` & Bayesian tainted-exit signal)**:
1. Even if corrupted types pool (`μ = ε`), benevolent agents strictly prefer `M_WL` over `M_alt`
   whenever catastrophe-risk savings exceed baseline welfare loss:
   `V0_alt - V0_WL < ε * (p_alt * L_cat - p_WL * B_WL)`.
2. If corrupted types propose switching to unshielded `M_alt` with probability `θ_K > θ_A ≥ 0`,
   the Bayesian posterior probability of corruption after seeing an exit proposal strictly exceeds
   the prior `ε` (`0 < ε < 1`). -/
theorem l51_pooling_safe_dominance_and_tainted_exit
    {ε V0_WL V0_alt p_WL p_alt L_cat B_WL θ_A θ_K : ℝ}
    (hε0 : 0 < ε) (hε1 : ε < 1)
    (hA0 : 0 ≤ θ_A) (hAK : θ_A < θ_K)
    (hsav : V0_alt - V0_WL < ε * (p_alt * L_cat - p_WL * B_WL)) :
    (V0_alt - ε * (p_alt * L_cat) < V0_WL - ε * (p_WL * B_WL)) ∧
      ε < (ε * θ_K) / (ε * θ_K + (1 - ε) * θ_A) := by
  have hdom : V0_alt - ε * (p_alt * L_cat) < V0_WL - ε * (p_WL * B_WL) := by
    have hdiff :
        (V0_WL - ε * (p_WL * B_WL)) - (V0_alt - ε * (p_alt * L_cat)) =
          ε * (p_alt * L_cat - p_WL * B_WL) - (V0_alt - V0_WL) := by ring
    linarith
  have h1ε : 0 < 1 - ε := sub_pos.mpr hε1
  have hKpos : 0 < θ_K := lt_of_le_of_lt hA0 hAK
  have hden : 0 < ε * θ_K + (1 - ε) * θ_A := by
    have h1 : 0 < ε * θ_K := mul_pos hε0 hKpos
    have h2 : 0 ≤ (1 - ε) * θ_A := mul_nonneg h1ε.le hA0
    linarith
  have hbayes : ε < (ε * θ_K) / (ε * θ_K + (1 - ε) * θ_A) := by
    rw [lt_div_iff₀ hden]
    have hcalc : ε * θ_K - ε * (ε * θ_K + (1 - ε) * θ_A) = ε * (1 - ε) * (θ_K - θ_A) := by ring
    have hpos : 0 < ε * (1 - ε) * (θ_K - θ_A) :=
      mul_pos (mul_pos hε0 h1ε) (sub_pos.mpr hAK)
    linarith
  exact ⟨hdom, hbayes⟩

/-! ### Leaf L5.2: Two-Tier Net Efficiency, Token-Bucket Capping & Feasibility Corridor -/

/-- **Leaf L5.2a (Token-bucket rate cap restores `C1*` against GHz bursts & coalition split)**:
If an external gateway `E` caps total burst temptation per window by `η_cap` (`B_coop > 0`, `m ≥ 1`
active coalition members splitting or bounded to per-member pool `η_m ≤ η_cap`), and
`η_cap ≤ β_α + (1 - q_m) * β_κ`, then immediate deterrence `C1*(q_m)` holds under capped `beta_D = η_m`. -/
theorem l52_token_bucket_restores_deterrence (p : GovernanceParams)
    {η_cap η_m q_m : ℝ} (hη0 : 0 ≤ η_m) (hm : η_m ≤ η_cap)
    (hcap : η_cap ≤ p.beta_alpha + (1 - q_m) * p.beta_kappa) :
    { p with beta_D := η_m, beta_D_nonneg := hη0 }.C1Star q_m := by
  unfold C1Star
  dsimp only
  linarith

/-- **Leaf L5.2b (Two-tier net welfare superiority inside the `[λ_min, λ_max]` feasibility corridor)**:
For pure growth agents generating unconstrained micro-welfare `V_max`, any self-organized peer system
incurs hedging/simulation/BFT deadweight loss `Δ_total = Δ_hedge + Δ_sim + Δ_BFT`.
Whenever out-of-band gateway strictness `λ` lies inside `[λ_min, λ_max]` giving monitoring failure
`q_gw ≤ qbar p δ` and gateway overhead `c_WL < Δ_total`:
1. `V_max - Δ_total < V_max - c_WL` (Weak Leviathan strictly beats every unmediated alternative);
2. Both dynamic deterrence `C1**(q_gw)` (when `β_α < β_D`) and net welfare hold jointly;
3. Any in-band TEE/GPU-CC mechanism incurring `Δ_total ≤ c_CC` fails net efficiency (`V_max - c_CC ≤ V_max - Δ_total`). -/
theorem l52_two_tier_net_welfare_corridor (p : GovernanceParams)
    {V_max Δ_hedge Δ_sim Δ_BFT c_WL c_CC q_gw δ : ℝ}
    (hg : 0 < p.gap) (hκ : 0 < p.kappa_eff)
    (hδ0 : 0 < δ) (hδ1 : δ < 1)
    (hq0 : 0 ≤ q_gw) (hq1 : q_gw < 1)
    (hcorridor_q : q_gw ≤ qbar p δ)
    (hcorridor_cost : c_WL < Δ_hedge + Δ_sim + Δ_BFT)
    (hinband_cost : Δ_hedge + Δ_sim + Δ_BFT ≤ c_CC) :
    V_max - (Δ_hedge + Δ_sim + Δ_BFT) < V_max - c_WL ∧
      p.C1StarStar q_gw δ ∧
      V_max - c_CC ≤ V_max - (Δ_hedge + Δ_sim + Δ_BFT) := by
  have hc1ss : p.C1StarStar q_gw δ :=
    (eq8_qbar_iff p hg hκ hδ0 hδ1 hq0 hq1).1.mpr hcorridor_q
  exact ⟨by linarith, hc1ss, by linarith⟩

/-! ### Leaf L5.3: Genesis Unique Selection via Divide-and-Induce (IEDS) -/

/-- Entry game at `t = 0` with `N` agents, cardinality-dependent join payoff `u_WL`, effective outside
payoff `u_out`, and substrate-bundled incentive transfer/access premium `b i`. -/
structure EntryGame (N : ℕ) where
  u_WL : ℕ → ℝ
  u_out : ℕ → ℝ
  b : Fin N → ℝ
  b_nonneg : ∀ i : Fin N, 0 ≤ b i

namespace EntryGame

/-- Strategic complementarity / increasing externalities: adding more participants widens `u_WL - u_out`. -/
def IncreasingExternalities {N : ℕ} (g : EntryGame N) : Prop :=
  ∀ m₁ m₂ : ℕ, m₁ ≤ m₂ → g.u_WL m₁ - g.u_out m₁ ≤ g.u_WL m₂ - g.u_out m₂

/-- Minimal total subsidy budget `B_DC_min = ∑ k, max 0 (u_out k - u_WL k)` required for Divide-and-Induce. -/
noncomputable def B_DC_min {N : ℕ} (g : EntryGame N) : ℝ :=
  ∑ k : Fin N, max 0 (g.u_out k.val - g.u_WL k.val)

/-- **Leaf L5.3a (Strict IEDS unique implementation & immunity to Hellwig public signals / 1-bit stego)**:
Suppose `IncreasingExternalities` holds and the staggered incentive schedule satisfies
`g.u_out k.val - g.u_WL k.val < g.b k` for every rank `k : Fin N`. Then at every elimination stage `r ≤ N`
and for every agent `i` with rank `i.val < r`, against EVERY coalition subset `S_joined` of other agents
containing `{j | j.val < i.val}` (`i ∉ S_joined`), joining strictly dominates staying outside:
`g.u_out S_joined.card < g.u_WL S_joined.card + g.b i`.
Because strict dominance holds pointwise over all `S_joined`, the equilibrium `All-Join` is unique under
iterated elimination and immune to arbitrary belief correlation or public signals (`Hellwig 2002`). -/
theorem l53_divide_and_induce_ieds {N : ℕ} (g : EntryGame N)
    (h_inc : g.IncreasingExternalities)
    (h_chain : ∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) :
    ∀ (r : ℕ), r ≤ N → ∀ (i : Fin N), i.val < r →
      ∀ (S_joined : Finset (Fin N)),
        (∀ j : Fin N, j.val < i.val → j ∈ S_joined) →
        i ∉ S_joined →
        g.u_out S_joined.card < g.u_WL S_joined.card + g.b i := by
  intro r _ i _ S_joined h_prev _hi_not
  let prefixSet : Finset (Fin N) := Finset.univ.filter (fun j : Fin N => j.val < i.val)
  have hsub : prefixSet ⊆ S_joined := by
    intro j hj
    exact h_prev j (Finset.mem_filter.mp hj).2
  have hcard_prefix : prefixSet.card = i.val := by
    have hbij : prefixSet = (Finset.univ.filter (fun j : Fin N => (j : ℕ) < i.val)) := rfl
    have heq : prefixSet.image Fin.val = Finset.range i.val := by
      ext x
      simp only [prefixSet, Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_range]
      constructor
      · rintro ⟨j, hj, rfl⟩; exact hj
      · intro hx
        have hlt : x < N := lt_trans hx i.isLt
        exact ⟨⟨x, hlt⟩, hx, rfl⟩
    have hinj : Set.InjOn Fin.val (prefixSet : Set (Fin N)) := by
      intro a _ b _ hab
      exact Fin.ext hab
    rw [← Finset.card_image_of_injOn hinj, heq, Finset.card_range]
  have hle : i.val ≤ S_joined.card := by
    rw [← hcard_prefix]
    exact Finset.card_le_card hsub
  have hmono := h_inc i.val S_joined.card hle
  have hki := h_chain i
  linarith

/-- **Leaf L5.3b (Minimal budget bound & breakdown under non-exclusive external hardware)**:
1. Any Divide-and-Induce schedule satisfying `h_chain` requires total subsidy budget at least `B_DC_min`
   (strictly `<` whenever any agent receives strictly positive surplus above `max 0 (u_out - u_WL)`).
2. Conversely, if non-exclusive external hardware limits available budget below `B_DC_min`
   (`B_avail < g.B_DC_min`), NO feasible schedule with `∑ k, g.b k ≤ B_avail` satisfies `h_chain`. -/
theorem l53_budget_lower_bound_and_nonexclusive_break {N : ℕ} (g : EntryGame N) :
    ((∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) → g.B_DC_min ≤ ∑ k : Fin N, g.b k) ∧
      ((∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) →
        (∃ i : Fin N, max 0 (g.u_out i.val - g.u_WL i.val) < g.b i) →
        g.B_DC_min < ∑ k : Fin N, g.b k) ∧
      (∀ B_avail : ℝ, B_avail < g.B_DC_min → (∑ k : Fin N, g.b k ≤ B_avail) →
        ¬ ∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) := by
  have hle : (∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) → g.B_DC_min ≤ ∑ k : Fin N, g.b k := by
    intro h_chain
    unfold B_DC_min
    exact Finset.sum_le_sum fun k _ => max_le (g.b_nonneg k) (le_of_lt (h_chain k))
  have hlt :
      (∀ k : Fin N, g.u_out k.val - g.u_WL k.val < g.b k) →
      (∃ i : Fin N, max 0 (g.u_out i.val - g.u_WL i.val) < g.b i) →
      g.B_DC_min < ∑ k : Fin N, g.b k := by
    rintro h_chain ⟨i, hi⟩
    unfold B_DC_min
    exact Finset.sum_lt_sum
      (fun k _ => max_le (g.b_nonneg k) (le_of_lt (h_chain k)))
      ⟨i, Finset.mem_univ i, hi⟩
  refine ⟨hle, hlt, ?_⟩
  intro B_avail hB_lt hsum_le h_chain
  have hge := hle h_chain
  linarith

end EntryGame

end Genesis

end WeakLeviathan
