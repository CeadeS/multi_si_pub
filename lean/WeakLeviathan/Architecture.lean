module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import WeakLeviathan.Stability

/-!
# The Weak Leviathan Institutional Architecture (Main Text Section 5, Proposition 2)

Formalizes Proposition 2 (`thm:leviathan`, *Capability-independent public-state mediation*):
separating the institutional architecture into three layers `(C, M, E)`—commitment `C`,
non-enforcing public state machine `M`, and automated deterministic sanction executor `E`—
supports the grim-trigger cooperation equilibrium of Theorem 1 and Corollary 1 under
arbitrary mediator compute capacity `C_M` (including `C_M ≪ C_agent`). Also proves that
binary public state `z_t` alone cannot identify which agent deviated (`binary_state_cannot_identify_deviator`),
requiring `E` to trigger on the authenticated public signal `y_t`.
-/

@[expose] public section

namespace WeakLeviathan

namespace Architecture

open WeakLeviathan.GovernanceParams

/-- Binary public state `z_t ∈ {Cooperate, Punish}` maintained by mediator `M`. -/
inductive PublicState
  | Cooperate
  | Punish
  deriving DecidableEq, Repr, Inhabited

/-- Public signal `y_t` under assumption `A_ext`: either uninformative/good, or an
authenticated deviation signal carrying the deviator's identity `i : Fin N`. -/
inductive PublicSignal (N : ℕ)
  | Good
  | Detected (deviator : Fin N)
  deriving DecidableEq, Repr

/-- Deterministic grim-trigger transition rule `z_{t+1} = T(z_t, y_t)`. -/
def grimTriggerT {N : ℕ} : PublicState → PublicSignal N → PublicState
  | .Cooperate, .Good => .Cooperate
  | .Cooperate, .Detected _ => .Punish
  | .Punish, _ => .Punish

/-- **Identity insufficiency of binary public state (`Prop. 2` statement)**:
Because `T(Cooperate, Detected i) = Punish` for every `i`, binary `z_t` alone
cannot distinguish distinct deviators `i ≠ j` when `N ≥ 2`. Immediate sanction
executor `E` must therefore read `y_t` rather than `z_t`. -/
theorem binary_state_cannot_identify_deviator {N : ℕ} {i j : Fin N} (hij : i ≠ j) :
    ¬ ∃ decode : PublicState → Fin N,
        decode (grimTriggerT .Cooperate (.Detected i)) = i ∧
        decode (grimTriggerT .Cooperate (.Detected j)) = j := by
  rintro ⟨decode, hi, hj⟩
  simp only [grimTriggerT] at hi hj
  exact hij (hi.symm.trans hj)

/-- Commitment layer `C` (`A_commit`): enforces unanimous initial join at `t = 0`
and locks membership across the modeled horizon. -/
structure CommitmentLayer where
  unanimous_initial_join : Prop
  irreversible_within_horizon : Prop

/-- Weak mediator layer `M`: maintains common-knowledge public state `z_t`,
receives external action signals under `A_ext` with miss rate `q`, and holds
no discretionary enforcement or commitment capacity (`sanction_power_M = 0`,
`lock_in_power_M = false`), regardless of compute capacity `compute_capacity_M`. -/
structure MediatorLayer where
  common_state_ck : Prop
  informative_monitoring : Prop
  miss_rate : ℝ
  sanction_power_M : ℝ
  lock_in_power_M : Bool
  compute_capacity_M : ℝ

/-- Automated sanction executor `E`: deterministic function of authenticated public
signal `y_t` implementing within-period sanction `s = ρ β_κ` (`ρ ∈ [0, 1]`). -/
structure SanctionLayer where
  sanction_fraction : ℝ
  triggered_by_signal : Prop
  sanction_nonneg : 0 ≤ sanction_fraction
  sanction_le_one : sanction_fraction ≤ 1

/-- Separated institutional architecture `(C, M, E)` for `N` agents. -/
structure CMEArchitecture where
  params : GovernanceParams
  N : ℕ
  C : CommitmentLayer
  M : MediatorLayer
  E : SanctionLayer
  δ : ℝ

/-- Four hypotheses (i)–(iv) of **Main Text Proposition 2 (`thm:leviathan`)**:
* (i) common knowledge of `z_t`,
* (ii) informative external action channel `A_ext` (`0 ≤ q < 1`),
* (iii) weak mediator capacity (`M` has no enforcement or lock-in capability),
* (iv) agent-side stability (`C1**(q) ∧ C2*` under continuation `ρ = 0`, or
  `δ ≥ δ*(q, s) ∧ C2*` under deterministic immediate enforcement via `E`). -/
structure Prop2Hypotheses (arch : CMEArchitecture) : Prop where
  common_state : arch.M.common_state_ck
  informative_channel : arch.M.informative_monitoring ∧ 0 ≤ arch.M.miss_rate ∧ arch.M.miss_rate < 1
  weak_capacity : arch.M.sanction_power_M = 0 ∧ arch.M.lock_in_power_M = false
  commitment_supplied : arch.C.unanimous_initial_join ∧ arch.C.irreversible_within_horizon
  stability :
    (arch.E.sanction_fraction = 0 ∧
      arch.params.C1StarStar arch.M.miss_rate arch.δ ∧
      arch.params.C2Star arch.N arch.δ) ∨
    (arch.E.triggered_by_signal ∧
      0 < arch.E.sanction_fraction ∧
      arch.params.deltaStarImmediate arch.M.miss_rate arch.E.sanction_fraction ≤ arch.δ ∧
      arch.params.C2Star arch.N arch.δ)

/-- Replace mediator `M`'s compute capacity while holding all institutional functions fixed. -/
def withMediatorCapacity (arch : CMEArchitecture) (C_M' : ℝ) : CMEArchitecture :=
  { arch with M := { arch.M with compute_capacity_M := C_M' } }

/-- **Main Text Proposition 2 (`thm:leviathan`, Capability-independent public-state mediation)**:
Under conditions (i)–(iv), for every agent `i : Fin arch.N` and every outside option
`v_out ≤ β_α`, and for any mediator compute capacity `C_M'` (including arbitrarily weak human capacity):
1. Mediator `M` introduces zero payoff distortion (`sanction_power_M = 0`),
2. Voluntary initial participation holds for every `i : Fin arch.N`,
3. Both one-shot and perpetual grim-trigger action IC hold under `(C, M, E)`
   (with continuation IC when `E` is inactive, and myopic stage-game best response when
   `ρ = 1` and `C1*(q)` holds), and
4. The equilibrium conditions are completely invariant to `M.compute_capacity_M`. -/
theorem prop2_weak_leviathan_mediation (arch : CMEArchitecture)
    (hyp : Prop2Hypotheses arch)
    (hκ : 0 < arch.params.kappa_eff)
    (hδ0 : 0 ≤ arch.δ) (hδ1 : arch.δ < 1)
    {v_out : ℝ} (hv : v_out ≤ arch.params.beta_alpha) :
    let q := arch.M.miss_rate
    let ρ := arch.E.sanction_fraction
    arch.M.sanction_power_M = 0 ∧
      (∀ _ : Fin arch.N, arch.params.ExactParticipation arch.N arch.δ v_out) ∧
      arch.params.V_one_imm q arch.δ ρ ≤ arch.params.V_C arch.δ ∧
      arch.params.V_D_imm q arch.δ ρ ≤ arch.params.V_C arch.δ ∧
      (ρ = 0 → arch.params.V_one q arch.δ ≤ arch.params.V_C arch.δ ∧
        arch.params.V_D q arch.δ ≤ arch.params.V_C arch.δ) ∧
      (ρ = 1 → arch.params.C1Star q → arch.params.deltaStarImmediate q 1 = 0) ∧
      (∀ C_M' : ℝ, Prop2Hypotheses (withMediatorCapacity arch C_M')) := by
  have hq0 : 0 ≤ arch.M.miss_rate := hyp.informative_channel.2.1
  have hq1 : arch.M.miss_rate < 1 := hyp.informative_channel.2.2
  have hweak : arch.M.sanction_power_M = 0 := hyp.weak_capacity.1
  have hic :
      arch.params.deltaStarImmediate arch.M.miss_rate arch.E.sanction_fraction ≤ arch.δ ∧
        arch.params.C2Star arch.N arch.δ := by
    rcases hyp.stability with ⟨hρ0, hc1ss, hc2s⟩ | ⟨_, _, hdimm, hc2s⟩
    · refine ⟨?_, hc2s⟩
      have hrec := (arch.params.cor1_rho_zero_recovers_continuation arch.M.miss_rate arch.δ).2.2
      rw [hρ0, hrec]
      exact hc1ss
    · exact ⟨hdimm, hc2s⟩
  have hpart_all : ∀ _ : Fin arch.N, arch.params.ExactParticipation arch.N arch.δ v_out :=
    fun _ => (arch.params.thm1_c2star_conservative hδ1 hv).2 hic.2
  have himm := (arch.params.cor1_immediate_iff_ic (ρ := arch.E.sanction_fraction) hκ hδ0 hδ1 hq0 hq1)
  have hvone : arch.params.V_one_imm arch.M.miss_rate arch.δ arch.E.sanction_fraction ≤
      arch.params.V_C arch.δ := himm.1.mp hic.1
  have hvd : arch.params.V_D_imm arch.M.miss_rate arch.δ arch.E.sanction_fraction ≤
      arch.params.V_C arch.δ := himm.2.mp hic.1
  have hcont : arch.E.sanction_fraction = 0 →
      arch.params.V_one arch.M.miss_rate arch.δ ≤ arch.params.V_C arch.δ ∧
        arch.params.V_D arch.M.miss_rate arch.δ ≤ arch.params.V_C arch.δ := by
    intro hρ0
    have hrec := arch.params.cor1_rho_zero_recovers_continuation arch.M.miss_rate arch.δ
    rw [hρ0] at hvone hvd
    rw [hrec.1] at hvone
    rw [hrec.2.1] at hvd
    exact ⟨hvone, hvd⟩
  have hmyopic : arch.E.sanction_fraction = 1 → arch.params.C1Star arch.M.miss_rate →
      arch.params.deltaStarImmediate arch.M.miss_rate 1 = 0 := by
    intro _ hc1
    have hgs : arch.params.residualGain arch.M.miss_rate 1 = 0 :=
      (arch.params.cor1_myopic_subset_iff_c1star arch.M.miss_rate).mpr hc1
    unfold deltaStarImmediate
    simp only [hgs, le_refl, ↓reduceIte]
  have hcap_inv : ∀ C_M' : ℝ, Prop2Hypotheses (withMediatorCapacity arch C_M') := by
    intro C_M'
    exact {
      common_state := hyp.common_state
      informative_channel := hyp.informative_channel
      weak_capacity := hyp.weak_capacity
      commitment_supplied := hyp.commitment_supplied
      stability := hyp.stability
    }
  exact ⟨hweak, hpart_all, hvone, hvd, hcont, hmyopic, hcap_inv⟩

end Architecture

end WeakLeviathan
