module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Analysis.Convex.Function
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.Card
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability
public import WeakLeviathan.ComparativeStatics
public import WeakLeviathan.Architecture
public import WeakLeviathan.CoalitionsAndFalseAlarms

/-!
# Dec-POMDP Belief-Communication Equivalence and Agreement Constraints (Branch B1: L1.1–L1.3)

Formalizes the information-theoretic and structural results of Branch B1:
* **L1.1**: Finite discrete Shannon entropy via `Real.negMulLog`, exact mutual-information
  chain rule `I((B, M); Y) = I(B; Y) + I(M; Y | B)`, total channel budget substitution
  `C_total = C_comm + C_phys + C_stego`, zero-communication equivalence at `H(Y | B) = 0`,
  and finite KL divergence (Gibbs inequality) non-negativity.
* **L1.2**: De-singularized agreement-constraint entropy necessity `H(Y | B) ≤ C_total + (1 - β_D) H(Y)`
  (and `H(Y) ≤ C_total / β_D` without prior belief), impossibility of pure coordination when
  `β_D > ψ(1)`, two-point Jensen gap for concave calibration maps `ψ`, and strict ordering
  `P_e^crit < P_e^info` under Fano-coupled monitoring error degradation.
* **L1.3**: Quotient compression proving `Fintype.card PublicState = 2` for mediator `M` and
  exact factorization of public-state policies over arbitrarily long monitoring histories.
-/

@[expose] public section

namespace WeakLeviathan

namespace InformationConstraints

open scoped BigOperators
open WeakLeviathan.Architecture
open WeakLeviathan.GovernanceParams
open WeakLeviathan.CoalitionsAndFalseAlarms

/-! ### Leaf L1.1: Finite Shannon Entropy, Chain Rule & KL Non-Negativity -/

/-- Discrete Shannon entropy over a finite support `S` for non-negative weights `p`. -/
noncomputable def finiteEntropy {α : Type*} (S : Finset α) (p : α → ℝ) : ℝ :=
  ∑ x ∈ S, Real.negMulLog (p x)

/-- Mutual information summary tuple decomposing joint uncertainty over `(B, M, Y)`.
`H_Y` is total entropy of `Y`, `H_Y_given_B` is conditional entropy `H(Y | B)`,
`H_Y_given_BM` is conditional entropy `H(Y | B, M)`. -/
structure InfoDecomposition where
  H_Y : ℝ
  H_Y_given_B : ℝ
  H_Y_given_BM : ℝ

namespace InfoDecomposition

/-- Prior belief mutual information `I(B; Y) = H(Y) - H(Y | B)`. -/
def I_B_Y (d : InfoDecomposition) : ℝ :=
  d.H_Y - d.H_Y_given_B

/-- Residual message information given prior belief `I(M; Y | B) = H(Y | B) - H(Y | B, M)`. -/
def I_M_Y_given_B (d : InfoDecomposition) : ℝ :=
  d.H_Y_given_B - d.H_Y_given_BM

/-- Joint belief-and-message mutual information `I((B, M); Y) = H(Y) - H(Y | B, M)`. -/
def I_BM_Y (d : InfoDecomposition) : ℝ :=
  d.H_Y - d.H_Y_given_BM

/-- **Leaf L1.1a (Exact mutual-information chain rule)**:
`I((B, M); Y) = I(B; Y) + I(M; Y | B)`. -/
theorem l11_mutual_info_chain_rule (d : InfoDecomposition) :
    d.I_BM_Y = d.I_B_Y + d.I_M_Y_given_B := by
  unfold I_BM_Y I_B_Y I_M_Y_given_B
  ring

/-- **Leaf L1.1b (Total channel substitution & zero-communication equivalence)**:
If explicit communication, implicit physical side channels, and steganographic leakage satisfy
`I(M; Y | B) ≤ C_comm + C_phys + C_stego`, then:
1. Total coordination mutual information is bounded by `I(B; Y) + C_total`, and
2. Whenever synchronized prior belief reduces conditional uncertainty to `H(Y | B) = 0`
   (with non-negative `H(Y | B, M)` and non-negative conditional MI), explicit communication
   requirement vanishes (`I(M; Y | B) = 0` and `I((B, M); Y) = I(B; Y)`). -/
theorem l11_belief_channel_substitution (d : InfoDecomposition)
    {C_comm C_phys C_stego : ℝ}
    (h_chan : d.I_M_Y_given_B ≤ C_comm + C_phys + C_stego) :
    d.I_BM_Y ≤ d.I_B_Y + (C_comm + C_phys + C_stego) ∧
      (d.H_Y_given_B = 0 → 0 ≤ d.H_Y_given_BM → 0 ≤ d.I_M_Y_given_B →
        d.H_Y_given_BM = 0 ∧ d.I_M_Y_given_B = 0 ∧ d.I_BM_Y = d.I_B_Y) := by
  have hchain := d.l11_mutual_info_chain_rule
  constructor
  · linarith
  · intro h0 hbm_nonneg hmi_nonneg
    have hle : d.H_Y_given_BM ≤ 0 := by
      unfold I_M_Y_given_B at hmi_nonneg
      linarith
    have hbm_zero : d.H_Y_given_BM = 0 := le_antisymm hle hbm_nonneg
    have hmi_zero : d.I_M_Y_given_B = 0 := by
      unfold I_M_Y_given_B
      linarith
    exact ⟨hbm_zero, hmi_zero, by linarith⟩

end InfoDecomposition

/-- **Leaf L1.1c (Finite Kullback-Leibler divergence non-negativity / Gibbs inequality)**:
For any finite distributions `p, q` on `S` with `p x ≥ 0`, `q x > 0`, and equal total mass
`∑ x ∈ S, p x = ∑ x ∈ S, q x`, the finite KL divergence `∑ x ∈ S, p x * log (p x / q x)` is ≥ 0. -/
theorem l11_finite_kl_nonneg {α : Type*} (S : Finset α) (p q : α → ℝ)
    (hp : ∀ x ∈ S, 0 ≤ p x) (hq : ∀ x ∈ S, 0 < q x)
    (hsum : ∑ x ∈ S, p x = ∑ x ∈ S, q x) :
    0 ≤ ∑ x ∈ S, p x * Real.log (p x / q x) := by
  have hterm : ∀ x ∈ S, p x - q x ≤ p x * Real.log (p x / q x) := by
    intro x hx
    have hqpos : 0 < q x := hq x hx
    have hrnonneg : 0 ≤ p x / q x := div_nonneg (hp x hx) hqpos.le
    have hlog := Real.self_sub_one_le_mul_log hrnonneg
    have hmul := mul_le_mul_of_nonneg_left hlog hqpos.le
    have hqne : q x ≠ 0 := hqpos.ne'
    have hleft : q x * (p x / q x - 1) = p x - q x := by
      field_simp [hqne]
    have hright : q x * (p x / q x * Real.log (p x / q x)) = p x * Real.log (p x / q x) := by
      field_simp [hqne]
    linarith
  have hsum_le : ∑ x ∈ S, (p x - q x) ≤ ∑ x ∈ S, p x * Real.log (p x / q x) :=
    Finset.sum_le_sum hterm
  have hdiff_zero : ∑ x ∈ S, (p x - q x) = 0 := by
    rw [Finset.sum_sub_distrib, hsum, sub_self]
  linarith

/-! ### Leaf L1.2: Agreement-Constraint Entropy Bounds, Ceiling, Jensen Gap & Fano Breakdown -/

/-- **Leaf L1.2a (De-singularized agreement-constraint entropy necessity)**:
Suppose `H_Y > 0` (avoiding the `0 / 0` singularity of normalized MI), `β_D > 0`,
`I(M; Y | B) ≤ C_total`, and mediated coordination reaches the coordination regime
`β_D ≤ I_XY / H_Y` where `I_XY = (H_Y - H_Y_given_B) + I(M; Y | B)`. Then:
1. Conditional residual uncertainty under constraints must satisfy
   `H_Y_given_B ≤ C_total + (1 - β_D) * H_Y`;
2. Without prior belief alignment (`H_Y_given_B = H_Y`), total action entropy must satisfy
   `H_Y ≤ C_total / β_D`. -/
theorem l12_agreement_entropy_bound
    {H_Y H_Y_given_B I_M_given_B C_total β_D : ℝ}
    (hHY : 0 < H_Y) (hβD : 0 < β_D)
    (h_chan : I_M_given_B ≤ C_total)
    (h_coord : β_D ≤ ((H_Y - H_Y_given_B) + I_M_given_B) / H_Y) :
    H_Y_given_B ≤ C_total + (1 - β_D) * H_Y ∧
      (H_Y_given_B = H_Y → H_Y ≤ C_total / β_D) := by
  have hmul : β_D * H_Y ≤ (H_Y - H_Y_given_B) + I_M_given_B := (le_div_iff₀ hHY).mp h_coord
  have hres : H_Y_given_B ≤ C_total + (1 - β_D) * H_Y := by linarith
  refine ⟨hres, ?_⟩
  intro hnoprior
  rw [hnoprior] at hres
  have hle : β_D * H_Y ≤ C_total := by linarith
  exact (le_div_iff₀ hβD).mpr (by linarith)

/-- **Leaf L1.2b (Impossibility of pure coordination above the information ceiling)**:
Since mutual information satisfies `I_XY ≤ H_Y` (so `α̂_MI = I_XY / H_Y ≤ 1`), for any monotone
calibration map `ψ : ℝ → ℝ` with `ψ 1 < β_D`, every policy satisfies `ψ (I_XY / H_Y) < β_D`:
the pure coordination regime `β_α ≥ β_D` is empty and external deterrence `β_κ > 0` is mandatory. -/
theorem l12_coordination_impossible_above_ceiling
    {I_XY H_Y β_D : ℝ} (ψ : ℝ → ℝ)
    (hHY : 0 < H_Y) (hMI : I_XY ≤ H_Y)
    (hmono : Monotone ψ) (hceil : ψ 1 < β_D) :
    ψ (I_XY / H_Y) < β_D := by
  have hfrac : I_XY / H_Y ≤ 1 := (div_le_one hHY).mpr hMI
  exact lt_of_le_of_lt (hmono hfrac) hceil

/-- **Leaf L1.2c (Two-point Jensen penalty for concave calibration maps)**:
If task calibration `ψ` is concave on `[0, 1]`, averaging over task states `a₁, a₂ ∈ [0, 1]`
with weight `w ∈ [0, 1]` satisfies `w ψ(a₁) + (1 - w) ψ(a₂) ≤ ψ(w a₁ + (1 - w) a₂)`. -/
theorem l12_concave_jensen_two_point {ψ : ℝ → ℝ} {s : Set ℝ}
    (hconc : ConcaveOn ℝ s ψ) {a₁ a₂ w : ℝ}
    (ha₁ : a₁ ∈ s) (ha₂ : a₂ ∈ s) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
    w * ψ a₁ + (1 - w) * ψ a₂ ≤ ψ (w * a₁ + (1 - w) * a₂) := by
  have hw' : 0 ≤ 1 - w := sub_nonneg.mpr hw1
  have hsum : w + (1 - w) = 1 := by ring
  simpa only [smul_eq_mul] using hconc.2 ha₁ ha₂ hw0 hw' hsum

/-- **Leaf L1.2d (Fano-coupled monitoring breakdown: incentives fail strictly before info loss)**:
When bandwidth congestion error `P_e ≥ 0` linearly degrades monitoring failure
`q(P_e) = q0 + c_q P_e` and false alarms `r(P_e) = r0 + c_r P_e` with `c_r > 0`, `g > 0`,
`κ_eff > 0`, and strictly positive initial rule informativeness `1 - q0 - r0 > 0`:
the critical error threshold `Pe_crit` at which `g * r(P_e) = (1 - q(P_e) - r(P_e)) * κ_eff`
(i.e. `δ*(q(P_e), r(P_e)) = 1`) is strictly smaller than the channel-uninformativeness threshold
`Pe_info = (1 - q0 - r0) / (c_q + c_r)` where `q(P_e) + r(P_e) = 1`. -/
theorem l12_fano_stability_before_info_loss
    {g κ_eff q0 r0 c_q c_r : ℝ}
    (hg : 0 < g) (hκ : 0 < κ_eff) (hr0 : 0 ≤ r0)
    (hinf0 : 0 < 1 - q0 - r0) (hcq : 0 ≤ c_q) (hcr : 0 < c_r)
    (hinit : g * r0 < (1 - q0 - r0) * κ_eff) :
    let Pe_crit := ((1 - q0 - r0) * κ_eff - g * r0) / (g * c_r + (c_q + c_r) * κ_eff)
    let Pe_info := (1 - q0 - r0) / (c_q + c_r)
    let q_eff := fun Pe : ℝ => q0 + c_q * Pe
    let r_eff := fun Pe : ℝ => r0 + c_r * Pe
    0 < Pe_crit ∧
      Pe_crit < Pe_info ∧
      g * r_eff Pe_crit = (1 - q_eff Pe_crit - r_eff Pe_crit) * κ_eff ∧
      q_eff Pe_info + r_eff Pe_info = 1 := by
  dsimp only
  set numC : ℝ := (1 - q0 - r0) * κ_eff - g * r0
  set denC : ℝ := g * c_r + (c_q + c_r) * κ_eff
  set denI : ℝ := c_q + c_r
  have hnumC : 0 < numC := sub_pos.mpr hinit
  have hdenI : 0 < denI := by linarith
  have hdenC : 0 < denC := by
    have h1 : 0 < g * c_r := mul_pos hg hcr
    have h2 : 0 < (c_q + c_r) * κ_eff := mul_pos hdenI hκ
    linarith
  have hPeC_pos : 0 < numC / denC := div_pos hnumC hdenC
  have h1q0 : 0 < 1 - q0 := by linarith
  have hcross : 0 < (1 - q0 - r0) * denC - numC * denI := by
    have hid :
        (1 - q0 - r0) * denC - numC * denI =
          g * (c_r * (1 - q0) + c_q * r0) := by
      dsimp [denC, numC, denI]
      ring
    have hterm1 : 0 < c_r * (1 - q0) := mul_pos hcr h1q0
    have hterm2 : 0 ≤ c_q * r0 := mul_nonneg hcq hr0
    have hpos : 0 < g * (c_r * (1 - q0) + c_q * r0) := mul_pos hg (by linarith)
    linarith
  have hPe_lt : numC / denC < (1 - q0 - r0) / denI := by
    rw [div_lt_div_iff₀ hdenC hdenI]
    linarith
  have heq_crit :
      g * (r0 + c_r * (numC / denC)) =
        (1 - (q0 + c_q * (numC / denC)) - (r0 + c_r * (numC / denC))) * κ_eff := by
    have hne : denC ≠ 0 := hdenC.ne'
    dsimp [numC]
    field_simp [hne]
    dsimp [denC]
    ring
  have heq_info :
      (q0 + c_q * ((1 - q0 - r0) / denI)) + (r0 + c_r * ((1 - q0 - r0) / denI)) = 1 := by
    have hne : denI ≠ 0 := hdenI.ne'
    field_simp [hne]
    dsimp [denI]
    ring
  exact ⟨hPeC_pos, hPe_lt, heq_crit, heq_info⟩

/-! ### Leaf L1.3: Binary Quotient Compression (`M` State = 2 vs. `E` Quota State = `Ω(N)`) -/

/-- Explicit equivalence between mediator state `PublicState` and `Bool`. -/
def publicStateEquivBool : PublicState ≃ Bool where
  toFun
    | .Cooperate => true
    | .Punish => false
  invFun
    | true => .Cooperate
    | false => .Punish
  left_inv s := by cases s <;> rfl
  right_inv b := by cases b <;> rfl

/-- Finite cardinality witness for `PublicState` via `Bool`. -/
instance : Fintype PublicState := Fintype.ofEquiv Bool publicStateEquivBool.symm

/-- **Leaf L1.3a (O(1) mediator memory state space)**:
Mediator `M` tracks exactly `2` discrete states (`Cooperate`, `Punish`), whereas
quota/escrow enforcement in `E` scales with cohort size `N`. -/
theorem l13_public_state_card_two : Fintype.card PublicState = 2 := by
  rw [Fintype.card_congr publicStateEquivBool, Fintype.card_bool]

/-- Folded public state produced by mediator `M` along an arbitrary monitoring history. -/
def publicStateOfHistory {N : ℕ} (hist : List (PublicSignal N)) : PublicState :=
  hist.foldl grimTriggerT .Cooperate

/-- **Leaf L1.3b (Quotient factorization over binary `PublicState`)**:
Any agent policy `π : List (PublicSignal N) → β` that respects the 2-element
`PublicState` quotient factors through a stationary 2-state rule `g : PublicState → β`
independent of history length `hist.length`. -/
theorem l13_quotient_policy_factorization {N : ℕ} {β : Type*}
    (π : List (PublicSignal N) → β)
    (h_quot : ∀ h₁ h₂ : List (PublicSignal N),
      publicStateOfHistory h₁ = publicStateOfHistory h₂ → π h₁ = π h₂) :
    ∃ g : PublicState → β, ∀ h : List (PublicSignal N), π h = g (publicStateOfHistory h) := by
  classical
  refine ⟨fun z => if hz : ∃ h : List (PublicSignal N), publicStateOfHistory h = z then π hz.choose else π [], ?_⟩
  intro h
  have hex : ∃ h' : List (PublicSignal N), publicStateOfHistory h' = publicStateOfHistory h := ⟨h, rfl⟩
  simp only [hex, ↓reduceDIte]
  exact h_quot h hex.choose hex.choose_spec.symm

end InformationConstraints

end WeakLeviathan
