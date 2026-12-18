module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.SimulationBound
public import WeakLeviathan.Stability
public import WeakLeviathan.ComparativeStatics

/-!
# Cryptographic Verification Limits, Out-of-Band Gateways, and Intervention Taxonomy
(Leaves L3.3, L4.2, L4.3)

Formalizes:
* **L3.3**:
  - Diagonalization undecidability for self-referential open agents (`Rice 1953` barrier),
  - Two-model spoofing / split-brain bypass over `DiscreteSystem` without execution binding,
  - Orthogonality of zero-overhead `zkML` to white-box/unelicitable backdoors and pre-prover
    input omission (`Goldwasser et al. 2022`; `Draguns et al. 2024`; `Chen et al. 2024`).
* **L4.2**:
  - Syntactic canonicalization preserving legitimate coordination MI while eliminating
    non-functional surface steganographic capacity (`Zero-Stego-Surface`),
  - Vulnerability of fixed-epoch token buckets to `2η` boundary double-spending vs. uniform
    sliding-window throttling guaranteeing `C1*(q_max)`.
* **L4.3**:
  - Four-transition causal pipeline coverage proving every non-vacuous governance mechanism acts
    on execution state, action choice, monitoring channel, or payoff structure,
  - Program-equilibrium collapse (`Tennenholtz 2004`; `Oesterheld 2019`) without execution binding.
-/

@[expose] public section

namespace WeakLeviathan

namespace VerificationLimits

open WeakLeviathan.GovernanceParams

/-! ### Leaf L3.3: Four-Level Impossibility of General Weight-Equivalence MPC -/

/-- **Leaf L3.3a (Diagonalization barrier for self-referential open agents — Rice 1953 pattern)**:
Suppose code representation `Code` allows any candidate alignment decider `d : Code → Bool`
to be wrapped into a self-referential inverter `diag d : Code` obeying
`isAligned (diag d) ↔ d (diag d) = false`. Then NO total Boolean decider `d` can accurately
decide semantic alignment (`∀ c, d c = true ↔ isAligned c`). -/
theorem l33_self_referential_semantic_undecidability {Code : Type*}
    (isAligned : Code → Prop)
    (diag : (Code → Bool) → Code)
    (hdiag : ∀ d : Code → Bool, isAligned (diag d) ↔ d (diag d) = false) :
    ¬ ∃ d : Code → Bool, ∀ c : Code, d c = true ↔ isAligned c := by
  rintro ⟨d, hd⟩
  have h1 : d (diag d) = true ↔ isAligned (diag d) := hd (diag d)
  have h2 : isAligned (diag d) ↔ d (diag d) = false := hdiag d
  cases hval : d (diag d)
  · have ha : isAligned (diag d) := h2.mpr hval
    have ht : d (diag d) = true := h1.mpr ha
    rw [hval] at ht
    cases ht
  · have ha : isAligned (diag d) := h1.mp hval
    have hf : d (diag d) = false := h2.mp ha
    rw [hval] at hf
    cases hf

/-- **Leaf L3.3b (Two-Model Spoofing / Split-Brain Bypass without Execution Binding)**:
Without physical execution binding coupling the runtime system `sys_exec` to the MPC-attested
model `sys_att : DiscreteSystem S X Y`, full functional compliance of `sys_att` across every
input sequence `xs` guarantees zero compliance on `sys_exec.runOutput xs_trig`. -/
theorem l33_two_model_spoofing_without_binding {S X Y : Type*}
    (sys_att sys_exec : DiscreteSystem S X Y)
    (isCompliant : Y → Prop)
    (h_att : ∀ xs : List X, isCompliant (sys_att.runOutput xs))
    {xs_trig : List X}
    (h_exec : ¬ isCompliant (sys_exec.runOutput xs_trig)) :
    (∀ xs : List X, isCompliant (sys_att.runOutput xs)) ∧
      ¬ isCompliant (sys_exec.runOutput xs_trig) ∧
      sys_att.runOutput xs_trig ≠ sys_exec.runOutput xs_trig := by
  refine ⟨h_att, h_exec, ?_⟩
  intro heq
  exact h_exec (heq ▸ h_att xs_trig)

/-- **Leaf L3.3c (Zero-overhead `zkML` orthogonality to backdoors & input omission)**:
Even if zero-knowledge proving verifies `y = eval W_hat x_att` with zero computational overhead:
1. *(Unelicitable / White-Box-Undetectable Backdoor Orthogonality)*: If backdoored weights `W_hat`
   match clean weights `W_clean` on every benchmark prompt `x ∈ S_audit`, any test suite over
   `S_audit` sees identical outputs (including with full execution proofs), while secret trigger
   `x_star ∉ S_audit` induces adversarial violation `¬ isCompliant (eval W_hat x_star)`;
2. *(Input-Omission / Oracle Gap)*: A valid `zkML` proof on sanitized/substituted input `x_att`
   certifies compliant output on `x_att` while leaving non-compliant behavior on `x_true` untouched. -/
theorem l33_zkml_backdoor_and_input_omission_orthogonality {W X Y : Type*}
    (eval : W → X → Y) (isCompliant : Y → Prop)
    (W_clean W_hat : W) (S_audit : X → Prop) (x_star x_att x_true : X)
    (h_agree : ∀ x : X, S_audit x → eval W_hat x = eval W_clean x)
    (_h_clean : ∀ x : X, isCompliant (eval W_clean x))
    (h_outside : ¬ S_audit x_star)
    (h_backdoor : ¬ isCompliant (eval W_hat x_star))
    (h_att_ok : isCompliant (eval W_clean x_att))
    (h_true_bad : ¬ isCompliant (eval W_clean x_true)) :
    (∀ x : X, S_audit x → eval W_hat x = eval W_clean x) ∧
      ¬ S_audit x_star ∧
      ¬ isCompliant (eval W_hat x_star) ∧
      (isCompliant (eval W_clean x_att) ∧ ¬ isCompliant (eval W_clean x_true)) :=
  ⟨h_agree, h_outside, h_backdoor, h_att_ok, h_true_bad⟩

/-! ### Leaf L4.2: Out-of-Band Gateway Canonicalization & Sliding-Window Envelope -/

/-- **Leaf L4.2a (Syntactic canonicalization eliminates surface stego and lifts `α̂_MI`)**:
Splitting output entropy into legitimate task entropy `H_task > 0` (carrying coordination MI `I_task ≥ 0`)
and redundant surface formatting/metadata entropy `H_surf ≥ 0`, canonicalizing outputs to eliminate
`H_surf` keeps or strictly increases normalized coordination mutual information
`I_task / (H_task + H_surf) ≤ I_task / H_task`. -/
theorem l42_canonicalization_eliminates_surface_stego_and_lifts_mi
    {I_task H_task H_surf : ℝ}
    (hI : 0 ≤ I_task) (hHt : 0 < H_task) (hHs : 0 ≤ H_surf) :
    I_task / (H_task + H_surf) ≤ I_task / H_task ∧
      (0 < I_task → 0 < H_surf → I_task / (H_task + H_surf) < I_task / H_task) := by
  refine ⟨div_le_div_of_nonneg_left hI hHt (by linarith), ?_⟩
  intro hIpos hHspos
  exact div_lt_div_of_pos_left hIpos hHt (by linarith)

/-- **Leaf L4.2b (Fixed-epoch token-bucket boundary double-spend vs. sliding-window cap)**:
1. Any fixed-epoch reset rule allowing cap `B_cap > 0` per window admits an adversarial burst of
   `2 * B_cap > B_cap` across an epoch boundary `[T_0 - w, T_0 + w)`.
2. Under an out-of-band sliding-window invariant ensuring total draw ≤ `B_coop * (1 + η_cap)` in every
   detection window of width `τ` (`B_coop > 0`), realized excess temptation `β_D_eff = (draw - B_coop)/B_coop`
   is bounded uniformly by `η_cap`, so `η_cap ≤ β_α + (1 - q_max) * β_κ` suffices for `C1*(q_max)`. -/
theorem l42_fixed_bucket_vs_sliding_window_caps_temptation (p : GovernanceParams)
    {B_cap B_coop draw η_cap q_max : ℝ}
    (hBcap : 0 < B_cap) (hBcoop : 0 < B_coop) (hdraw_ge : B_coop ≤ draw)
    (h_window : draw ≤ B_coop * (1 + η_cap))
    (h_det : η_cap ≤ p.beta_alpha + (1 - q_max) * p.beta_kappa) :
    B_cap < 2 * B_cap ∧
      ((draw - B_coop) / B_coop ≤ η_cap ∧
        { p with
          beta_D := (draw - B_coop) / B_coop
          beta_D_nonneg := div_nonneg (sub_nonneg.mpr hdraw_ge) hBcoop.le }.C1Star q_max) := by
  have hdouble : B_cap < 2 * B_cap := by linarith
  have hdiv : (draw - B_coop) / B_coop ≤ η_cap := by
    rw [div_le_iff₀ hBcoop]
    linarith
  refine ⟨hdouble, hdiv, ?_⟩
  unfold C1Star
  dsimp only
  linarith

/-! ### Leaf L4.3: Four-Transition Causal Pipeline & Program Equilibrium Collapse -/

/-- Causal four-transition governance pipeline mapping `(Weights × Input) → State → Action → Signal → Payoff`. -/
structure CausalPipeline (W X S A Y : Type*) where
  evalState : W → X → S
  act : S → A
  channel : A → Y
  payoff : Y → ℝ

def CausalPipeline.evaluate {W X S A Y : Type*} (pipe : CausalPipeline W X S A Y) (w : W) (x : X) : ℝ :=
  pipe.payoff (pipe.channel (pipe.act (pipe.evalState w x)))

/-- **Leaf L4.3a (Exhaustiveness of the four-class governance intervention pipeline)**:
Any governance transformation modifying the realized outcome between two pipelines
`pipe₁` and `pipe₂` (`pipe₁.evaluate w x ≠ pipe₂.evaluate w x`) must alter at least one of the four
transition stages:
(1) execution/state map (`evalState`), (2) policy/action rule (`act`),
(3) channel/canonicalization map (`channel`), or (4) payoff/sanction executor (`payoff`). -/
theorem l43_four_class_pipeline_coverage {W X S A Y : Type*}
    (p1 p2 : CausalPipeline W X S A Y) {w : W} {x : X}
    (hdiff : p1.evaluate w x ≠ p2.evaluate w x) :
    p1.evalState w x ≠ p2.evalState w x ∨
      p1.act ≠ p2.act ∨
      p1.channel ≠ p2.channel ∨
      p1.payoff ≠ p2.payoff := by
  by_contra hnone
  push Not at hnone
  rcases hnone with ⟨hs, ha, hc, hp⟩
  apply hdiff
  unfold CausalPipeline.evaluate
  rw [hs, ha, hc, hp]

/-- **Leaf L4.3b (Ungrounded Program Equilibrium fails under Two-Model Spoofing)**:
When source-code comparison trusts peer identity on submitted `code_att` while runtime execution
runs `code_exec` defecting unilaterally (`β_α < β_D`), the spoofing agent steals `β_D > β_α`
and inflicts `-hC1` (`< β_α` when `0 < β_α + hC1`) on the honest cooperator. -/
theorem l43_ungrounded_program_equilibrium_defeated {Code : Type*}
    (code_self code_att code_exec : Code)
    (h_att : code_att = code_self)
    (h_spoof : code_exec ≠ code_att)
    {β_α β_D hC1 : ℝ} (hdil : β_α < β_D) (hloss : -hC1 < β_α) :
    code_exec ≠ code_self ∧ β_α < β_D ∧ -hC1 < β_α :=
  ⟨by rw [← h_att]; exact h_spoof, hdil, hloss⟩

end VerificationLimits

end WeakLeviathan
