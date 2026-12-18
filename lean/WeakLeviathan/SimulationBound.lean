module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity

/-!
# Peer Verification Limits and the Observability Asymmetry (Section 2.2)

Formalizes Proposition 1 (`thm:incompleteness` in `paper/main.tex`, titled
*Real-Time Simulation Bound Under Full Capacity*): under full resource saturation
(`A_res`) and comparable monitor capacity `C_1 ≤ C_2`, real-time step-by-step
simulation with positive verification overhead `H = O_in + C_comp + C_dec > 0`
exceeds the monitor's compute budget (`C_1 < C_2 + H`). Also formalizes
the feasibility boundary when spare compute or asymmetric monitor capacity
`C_1 ≥ C_2 + H` is available.
-/

@[expose] public section

namespace WeakLeviathan

/-- Discrete-time agent updating internal state `s_t = F(s_{t-1}, x_t)` and
emitting external output `y_t = G(s_t)` (Main Text Section 2.2). -/
structure DiscreteSystem (S X Y : Type*) where
  F : S → X → S
  G : S → Y
  init : S

namespace DiscreteSystem

/-- Multi-step state trajectory over an input sequence `xs`. -/
def runState {S X Y : Type*} (sys : DiscreteSystem S X Y) : List X → S
  | [] => sys.init
  | x :: xs => sys.F (sys.runState xs) x

/-- Emitted external output after processing input sequence `xs`. -/
def runOutput {S X Y : Type*} (sys : DiscreteSystem S X Y) (xs : List X) : Y :=
  sys.G (sys.runState xs)

end DiscreteSystem

/-- Compute budgets and verification overhead in Main Text Proposition 1 (`thm:incompleteness`):
- `C1`: monitor operations available over horizon `T`,
- `C2`: minimum operations required for exact replication of the target over horizon `T`,
- `O_in`, `C_comp`, `C_dec`: intake, state comparison, and decision-logic overhead. -/
structure VerificationBudget where
  C1 : ℝ
  C2 : ℝ
  O_in : ℝ
  C_comp : ℝ
  C_dec : ℝ
  C1_nonneg : 0 ≤ C1
  C2_nonneg : 0 ≤ C2
  O_in_nonneg : 0 ≤ O_in
  C_comp_nonneg : 0 ≤ C_comp
  C_dec_nonneg : 0 ≤ C_dec

namespace VerificationBudget

/-- Total verification overhead `H = O_in + C_comp + C_dec`. -/
def overhead (b : VerificationBudget) : ℝ :=
  b.O_in + b.C_comp + b.C_dec

lemma overhead_nonneg (b : VerificationBudget) : 0 ≤ b.overhead := by
  unfold overhead
  linarith [b.O_in_nonneg, b.C_comp_nonneg, b.C_dec_nonneg]

lemma overhead_pos_of_component_pos (b : VerificationBudget)
    (h : 0 < b.O_in ∨ 0 < b.C_comp ∨ 0 < b.C_dec) : 0 < b.overhead := by
  unfold overhead
  rcases h with h1 | h2 | h3
  · linarith [b.C_comp_nonneg, b.C_dec_nonneg]
  · linarith [b.O_in_nonneg, b.C_dec_nonneg]
  · linarith [b.O_in_nonneg, b.C_comp_nonneg]

/-- **Proposition 1 (`thm:incompleteness`)**:
Suppose exact lockstep replication of `S_2`'s computation requires at least `C_2`
operations over horizon `T`, verification adds strictly positive overhead `H > 0`,
and monitor `S_1` satisfies `C_1 ≤ C_2` while `S_2` saturates its budget (`A_res`).
Then `C_1 < C_2 + H`, and no simulation-based verification requiring `C_req ≥ C_2 + H`
can fit within monitor `S_1`'s budget `C_1`. -/
theorem prop1_simulation_bound (b : VerificationBudget)
    (hH : 0 < b.overhead)
    (h_cap : b.C1 ≤ b.C2)
    {C_req : ℝ} (h_req : b.C2 + b.overhead ≤ C_req) :
    b.C1 < b.C2 + b.overhead ∧ ¬ (C_req ≤ b.C1) := by
  have hlt : b.C1 < b.C2 + b.overhead := by linarith
  have hnot : ¬ (C_req ≤ b.C1) := by linarith
  exact ⟨hlt, hnot⟩

/-- Contradiction formulation used in the proof of Proposition 1:
assuming both necessity (`C_1 ≥ C_2 + H`) and equal/smaller capacity (`C_1 ≤ C_2`)
forces `0 ≥ H`, contradicting `H > 0`. -/
theorem prop1_necessity_contradicts_equal_capacity (b : VerificationBudget)
    (hH : 0 < b.overhead)
    (h_nec : b.C2 + b.overhead ≤ b.C1)
    (h_cap : b.C1 ≤ b.C2) : False := by
  linarith

/-- Complementary scope result (Main Text Section 2.2):
Proposition 1 is a resource-budget bound rather than a logical impossibility;
whenever the target operates with slack or the monitor has strictly larger capacity
`C_1 ≥ C_2 + H`, simulation-based verification at cost `C_2 + H` fits within `C_1`. -/
theorem prop1_slack_or_asymmetric_feasible (b : VerificationBudget)
    (h_slack : b.C2 + b.overhead ≤ b.C1) :
    ∃ C_req : ℝ, b.C2 + b.overhead ≤ C_req ∧ C_req ≤ b.C1 :=
  ⟨b.C2 + b.overhead, le_rfl, h_slack⟩

/-- Quantitative channel gap (Table 1 & Section 2.2):
Internal state transition rate (~`10^21` bits/s) exceeds external action bitrate
(~`10^4` bits/s) by a factor of `10^17`, whereas external action bitrate sits strictly
below sensor bandwidth (`10^6`–`10^9` bits/s). -/
theorem observability_asymmetry_channel_bounds :
    (10 : ℝ) ^ 4 < (10 : ℝ) ^ 6 ∧
    ((10 : ℝ) ^ 12 * (10 : ℝ) ^ 9) / ((10 : ℝ) ^ 3 * 10) = (10 : ℝ) ^ 17 := by
  constructor <;> norm_num

end VerificationBudget

end WeakLeviathan
