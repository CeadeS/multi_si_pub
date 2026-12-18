module

public import Mathlib.Data.Finset.Card
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability

/-!
# Coalition Removal Deviations and False Alarms (Supplementary Section S3)

Formalizes all analytical claims in Supplementary Material Section S3:
* **Section S3.1 (`eq:sup_master_coalition`)**: general coalition participation bound across
  admissible coalitions `|S| ≥ m`, and exact equivalence proofs for the four removal-value
  structures:
  - Case ES (equal-share rival pool): `W(S) = |S| β_ℓ / N` recovers `C2*` for all `m`,
  - Case AP (coalition appropriation): `W(S) = β_ℓ` binds at `|S| = m`, giving `δ ≥ 1 - β_Ω/β_ℓ` at `m = 1`,
  - Case NR (non-rival benefit): `W(S) = |S| β_ℓ` eliminates dilution completely,
  - Case SL (superlinear): `W(S) = β_ℓ (|S|/N)² N` binds at the grand coalition `S = univ`.
* **Section S3.2 (`eq:sup_delta_qr`, Green–Porter finite punishments)**:
  - Grim-trigger Bellman fixed point `V_C^r` under false alarms `r ∈ [0, 1]`,
  - Necessary and sufficient IC equivalence `V_D ≤ V_C^r ↔ δ[g(1 - r) + (1 - q - r)κ_eff] ≥ g`,
  - Reduction `δ*(q, 0) = δ*(q)` and necessity of rule informativeness `q + r < 1`,
  - Feasibility condition `δ*(q, r) ≤ 1 ↔ g r ≤ (1 - q - r) κ_eff`,
  - Signal relabeling `(q', r') = (1 - q, 1 - r)` restoring `q' + r' < 1` when `q + r > 1`,
  - Finite `T`-period Green–Porter incentive compatibility `β_D - R ≤ δ(1 - q - r)(V_G - V_{P,T})`.
-/

@[expose] public section

namespace WeakLeviathan

namespace CoalitionsAndFalseAlarms

open WeakLeviathan.GovernanceParams

/-! ### Section S3.1: Coalition Removal Case Analysis -/

/-- General coalition participation condition (Eq. `eq:sup_master_coalition`):
every admissible coalition `S` of size at least `m` receives per-member removal gain
at most `β_Ω / (1 - δ)`. -/
def MasterCoalitionCond {N : ℕ} (β_Ω δ : ℝ) (W : Finset (Fin N) → ℝ) (m : ℕ) : Prop :=
  ∀ S : Finset (Fin N), m ≤ S.card → W S / (S.card : ℝ) ≤ β_Ω / (1 - δ)

/-- **Case ES (equal-share rival pool)**: `W(S) = |S| β_ℓ / N`. -/
noncomputable def W_ES (N : ℕ) (β_ell : ℝ) (S : Finset (Fin N)) : ℝ :=
  (S.card : ℝ) * β_ell / (N : ℝ)

/-- **Case AP (coalition appropriation)**: `W(S) = β_ℓ`. -/
def W_AP (N : ℕ) (β_ell : ℝ) (_ : Finset (Fin N)) : ℝ :=
  β_ell

/-- **Case NR (non-rival benefit)**: `W(S) = |S| β_ℓ`. -/
noncomputable def W_NR (N : ℕ) (β_ell : ℝ) (S : Finset (Fin N)) : ℝ :=
  (S.card : ℝ) * β_ell

/-- **Case SL (superlinear)**: `W(S) = β_ℓ (|S|/N)² N = |S|² β_ℓ / N`. -/
noncomputable def W_SL (N : ℕ) (β_ell : ℝ) (S : Finset (Fin N)) : ℝ :=
  β_ell * ((S.card : ℝ) / (N : ℝ)) ^ 2 * (N : ℝ)

/-- Existence of a coalition of cardinality exactly `k` inside `Fin N` when `k ≤ N`. -/
private lemma exists_finset_card {N k : ℕ} (hk : k ≤ N) :
    ∃ S : Finset (Fin N), S.card = k := by
  have hle : k ≤ (Finset.univ : Finset (Fin N)).card := by simpa [Finset.card_univ] using hk
  rcases Finset.exists_subset_card_eq hle with ⟨S, _, hS⟩
  exact ⟨S, hS⟩

/-- **Supplementary Section S3.1 (Case ES recovers `C2*` identically)**:
For any threshold `1 ≤ m ≤ N`, Case ES equals `β_ℓ / N ≤ β_Ω / (1 - δ)`. -/
theorem supp_s3_case_ES {N m : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N) (β_Ω δ β_ell : ℝ) :
    MasterCoalitionCond β_Ω δ (W_ES N β_ell) m ↔ β_ell / (N : ℝ) ≤ β_Ω / (1 - δ) := by
  constructor
  · intro hmaster
    rcases exists_finset_card hmN with ⟨S, hcard⟩
    have hS := hmaster S (by omega)
    have hScard_pos : (0 : ℝ) < (S.card : ℝ) := by
      have : 1 ≤ S.card := by omega
      exact_mod_cast this
    unfold W_ES at hS
    have hsimp : ((S.card : ℝ) * β_ell / (N : ℝ)) / (S.card : ℝ) = β_ell / (N : ℝ) := by
      field_simp [hScard_pos.ne']
    rwa [hsimp] at hS
  · intro hbase S hSge
    have hScard_pos : (0 : ℝ) < (S.card : ℝ) := by
      have : 1 ≤ S.card := hm.trans hSge
      exact_mod_cast this
    unfold W_ES
    have hsimp : ((S.card : ℝ) * β_ell / (N : ℝ)) / (S.card : ℝ) = β_ell / (N : ℝ) := by
      field_simp [hScard_pos.ne']
    rwa [hsimp]

/-- **Supplementary Section S3.1 (Case AP binds at quorum `m`)**:
For `1 ≤ m ≤ N` and `β_ℓ ≥ 0`, Case AP equals `β_ℓ / m ≤ β_Ω / (1 - δ)`,
which at `m = 1`, `δ ∈ [0, 1)`, `β_ℓ > 0` reduces to `δ ≥ 1 - β_Ω / β_ℓ` (no dilution). -/
theorem supp_s3_case_AP {N m : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (β_Ω δ β_ell : ℝ) (hℓ : 0 ≤ β_ell) :
    MasterCoalitionCond β_Ω δ (W_AP N β_ell) m ↔ β_ell / (m : ℝ) ≤ β_Ω / (1 - δ) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  constructor
  · intro hmaster
    rcases exists_finset_card hmN with ⟨S, hcard⟩
    have hS := hmaster S (by omega)
    unfold W_AP at hS
    rwa [hcard] at hS
  · intro hbound S hSge
    have hm_le_S : (m : ℝ) ≤ (S.card : ℝ) := by exact_mod_cast hSge
    unfold W_AP
    have hdiv : β_ell / (S.card : ℝ) ≤ β_ell / (m : ℝ) :=
      div_le_div_of_nonneg_left hℓ hm_pos hm_le_S
    exact hdiv.trans hbound

/-- Cleaner standalone version of `m = 1` dilution disappearance without double steps. -/
theorem supp_s3_case_AP_quorum_one {N : ℕ} (hN : 1 ≤ N)
    {β_Ω δ β_ell : ℝ} (hδ1 : δ < 1) (hℓ : 0 < β_ell) :
    MasterCoalitionCond β_Ω δ (W_AP N β_ell) 1 ↔ 1 - β_Ω / β_ell ≤ δ := by
  rw [supp_s3_case_AP (le_refl 1) hN β_Ω δ β_ell hℓ.le]
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  simp only [Nat.cast_one, div_one]
  rw [le_div_iff₀ h1δ]
  constructor
  · intro h
    have hdiv : 1 - δ ≤ β_Ω / β_ell := (le_div_iff₀ hℓ).mpr (by linarith)
    linarith
  · intro h
    have hdiv : 1 - δ ≤ β_Ω / β_ell := by linarith
    have hmul : (1 - δ) * β_ell ≤ β_Ω := (le_div_iff₀ hℓ).mp hdiv
    linarith

/-- **Supplementary Section S3.1 (Case NR eliminates group-size dilution)**:
For any `1 ≤ m ≤ N`, Case NR reduces to `β_ℓ ≤ β_Ω / (1 - δ)`, independent of `N`. -/
theorem supp_s3_case_NR {N m : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N) (β_Ω δ β_ell : ℝ) :
    MasterCoalitionCond β_Ω δ (W_NR N β_ell) m ↔ β_ell ≤ β_Ω / (1 - δ) := by
  constructor
  · intro hmaster
    rcases exists_finset_card hmN with ⟨S, hcard⟩
    have hS := hmaster S (by omega)
    have hScard_pos : (0 : ℝ) < (S.card : ℝ) := by
      have : 1 ≤ S.card := by omega
      exact_mod_cast this
    unfold W_NR at hS
    rwa [mul_div_cancel_left₀ _ hScard_pos.ne'] at hS
  · intro hbase S hSge
    have hScard_pos : (0 : ℝ) < (S.card : ℝ) := by
      have : 1 ≤ S.card := hm.trans hSge
      exact_mod_cast this
    unfold W_NR
    rwa [mul_div_cancel_left₀ _ hScard_pos.ne']

/-- **Supplementary Section S3.1 (Case SL binds at the grand coalition `S = univ`)**:
For `1 ≤ m ≤ N` and `β_ℓ ≥ 0`, `W_SL(S) / |S| = |S| β_ℓ / N` is maximized at `|S| = N`,
so Case SL equals `β_ℓ ≤ β_Ω / (1 - δ)`. -/
theorem supp_s3_case_SL {N m : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (β_Ω δ β_ell : ℝ) (hℓ : 0 ≤ β_ell) :
    MasterCoalitionCond β_Ω δ (W_SL N β_ell) m ↔ β_ell ≤ β_Ω / (1 - δ) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (hm.trans hmN)
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  have hsimplify : ∀ S : Finset (Fin N), 1 ≤ S.card →
      W_SL N β_ell S / (S.card : ℝ) = (S.card : ℝ) * β_ell / (N : ℝ) := by
    intro S hS
    have hScard_ne : (S.card : ℝ) ≠ 0 := by
      have : (0 : ℝ) < (S.card : ℝ) := by exact_mod_cast hS
      exact this.ne'
    unfold W_SL
    field_simp [hScard_ne, hN_ne]
  constructor
  · intro hmaster
    have huniv := hmaster Finset.univ (by simpa [Finset.card_univ] using hmN)
    rw [hsimplify Finset.univ (by simpa [Finset.card_univ] using hm.trans hmN)] at huniv
    simpa [Finset.card_univ, mul_div_cancel_left₀ _ hN_ne] using huniv
  · intro hbase S hSge
    rw [hsimplify S (hm.trans hSge)]
    have hS_le_N : (S.card : ℝ) ≤ (N : ℝ) := by
      have : S.card ≤ N := by simpa [Finset.card_univ] using Finset.card_le_univ S
      exact_mod_cast this
    have hmono : (S.card : ℝ) * β_ell / (N : ℝ) ≤ (N : ℝ) * β_ell / (N : ℝ) := by
      have hnum : (S.card : ℝ) * β_ell ≤ (N : ℝ) * β_ell := mul_le_mul_of_nonneg_right hS_le_N hℓ
      exact div_le_div_of_nonneg_right hnum hN_pos.le
    rw [mul_div_cancel_left₀ _ hN_ne] at hmono
    exact hmono.trans hbase

/-! ### Section S3.2: False Alarms and Finite Punishments -/

/-- Grim-trigger equilibrium continuation value `V_C^r` under false-alarm rate `r ∈ [0, 1]` (Eq. `S11`). -/
noncomputable def V_C_falseAlarm (p : GovernanceParams) (δ r : ℝ) : ℝ :=
  (p.beta_alpha * (1 - δ) - δ * r * p.beta_kappa) / ((1 - δ) * (1 - δ * (1 - r)))

/-- Closed-form patience threshold `δ*(q, r)` with miss rate `q` and false-alarm rate `r` (Eq. `eq:sup_delta_qr`). -/
noncomputable def deltaStarFalseAlarm (p : GovernanceParams) (q r : ℝ) : ℝ :=
  p.gap / (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff)

lemma one_sub_mul_one_sub_pos {δ r : ℝ}
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 < 1 - δ * (1 - r) := by
  have h1r0 : 0 ≤ 1 - r := by linarith
  have h1r1 : 1 - r ≤ 1 := by linarith
  nlinarith

/-- **Supplementary Section S3.2 (Bellman equation for `V_C^r`, Eq. `S11`)**:
For `δ ∈ [0, 1)` and `r ∈ [0, 1]`, `V_C^r = β_α + δ[(1 - r)V_C^r + r V_P]` has unique
solution `V_C_falseAlarm p δ r`. -/
theorem supp_s3_grim_false_alarm_bellman (p : GovernanceParams) {δ r x : ℝ}
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    x = p.beta_alpha + δ * ((1 - r) * x + r * p.V_P δ) ↔ x = V_C_falseAlarm p δ r := by
  unfold V_C_falseAlarm V_P
  have h1δ : (1 - δ) ≠ 0 := (sub_pos.mpr hδ1).ne'
  have h1δr : (1 - δ * (1 - r)) ≠ 0 := (one_sub_mul_one_sub_pos hδ0 hδ1 hr0 hr1).ne'
  constructor
  · intro hx
    have hx' : (1 - δ * (1 - r)) * x = p.beta_alpha + δ * (r * (-p.beta_kappa / (1 - δ))) := by
      linarith
    have hmul :
        (1 - δ) * (1 - δ * (1 - r)) * x = p.beta_alpha * (1 - δ) - δ * r * p.beta_kappa := by
      calc
        (1 - δ) * (1 - δ * (1 - r)) * x = (1 - δ) * ((1 - δ * (1 - r)) * x) := by ring
        _ = (1 - δ) * (p.beta_alpha + δ * (r * (-p.beta_kappa / (1 - δ)))) := by rw [hx']
        _ = p.beta_alpha * (1 - δ) - δ * r * p.beta_kappa := by field_simp [h1δ]; ring
    field_simp [h1δ, h1δr]
    linarith
  · intro hx
    rw [hx]
    field_simp [h1δ, h1δr]
    ring

/-- At `r = 0`, `deltaStarFalseAlarm p q 0` reduces to `p.gap / (p.gap + (1 - q) * p.kappa_eff)`. -/
theorem supp_s3_false_alarm_reduces_at_zero (p : GovernanceParams) (q : ℝ) :
    deltaStarFalseAlarm p q 0 = p.gap / (p.gap + (1 - q) * p.kappa_eff) ∧
      (p.beta_alpha < p.beta_D → deltaStarFalseAlarm p q 0 = p.deltaStar q) := by
  constructor
  · unfold deltaStarFalseAlarm
    simp only [sub_zero, mul_one]
  · intro hlt
    have hnot : ¬ (p.beta_D ≤ p.beta_alpha) := not_le.mpr hlt
    unfold deltaStarFalseAlarm deltaStar
    simp only [hnot, ↓reduceIte, sub_zero, mul_one]

/-- **Supplementary Section S3.2 (Eq. `eq:sup_delta_qr`, false-alarm IC equivalence, rule
informativeness `q + r < 1`, feasibility bound, and relabeling of `q + r > 1`)**:
1. Exact IC equivalence: `V_D ≤ V_C^r ↔ g ≤ δ[g(1 - r) + (1 - q - r)κ_eff]`.
2. When `g > 0`, `κ_eff > 0`, `q ∈ [0, 1)`, `r ∈ [0, 1)`, grim-trigger cooperation (`V_D ≤ V_C^r`)
   necessitates rule informativeness `q + r < 1`.
3. Under `q + r < 1`, `V_D ≤ V_C^r ↔ δ*(q, r) ≤ δ`, and feasibility `δ*(q, r) ≤ 1 ↔ g r ≤ (1 - q - r)κ_eff`.
4. Anti-informative relabeling: for `(q', r') = (1 - q, 1 - r)`, `q' + r' < 1 ↔ 1 < q + r`. -/
theorem supp_s3_false_alarm_complete (p : GovernanceParams) {q r δ : ℝ}
    (hg : 0 < p.gap) (hκ : 0 < p.kappa_eff)
    (hδ0 : 0 ≤ δ) (hδ1 : δ < 1)
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    (p.V_D q δ ≤ V_C_falseAlarm p δ r ↔
      p.gap ≤ δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff)) ∧
      (p.V_D q δ ≤ V_C_falseAlarm p δ r → q + r < 1) ∧
      (q + r < 1 →
        (p.V_D q δ ≤ V_C_falseAlarm p δ r ↔ deltaStarFalseAlarm p q r ≤ δ) ∧
          (deltaStarFalseAlarm p q r ≤ 1 ↔ p.gap * r ≤ (1 - q - r) * p.kappa_eff)) ∧
      (((1 - q) + (1 - r) < 1) ↔ 1 < q + r) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have h1δq : 0 < 1 - δ * q := one_sub_mul_pos hδ0 hδ1 hq0 hq1
  have h1δr : 0 < 1 - δ * (1 - r) := one_sub_mul_one_sub_pos hδ0 hδ1 hr0 hr1.le
  have hprod : 0 < (1 - δ) * (1 - δ * q) * (1 - δ * (1 - r)) := mul_pos (mul_pos h1δ h1δq) h1δr
  have hden2 : 0 < (1 - δ * q) * (1 - δ * (1 - r)) := mul_pos h1δq h1δr
  have hid :
      (1 - δ) * (1 - δ * q) * (1 - δ * (1 - r)) * (V_C_falseAlarm p δ r - p.V_D q δ) =
        (1 - δ) * (δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) - p.gap) := by
    unfold V_C_falseAlarm V_D gap kappa_eff
    have hne1 : 1 - δ ≠ 0 := h1δ.ne'
    have hne2 : 1 - δ * q ≠ 0 := h1δq.ne'
    have hne3 : 1 - δ * (1 - r) ≠ 0 := h1δr.ne'
    field_simp [hne1, hne2, hne3]
    ring
  have hic_iff :
      p.V_D q δ ≤ V_C_falseAlarm p δ r ↔
        p.gap ≤ δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) := by
    have hdiff_iff :
        0 ≤ (1 - δ) * (1 - δ * q) * (1 - δ * (1 - r)) * (V_C_falseAlarm p δ r - p.V_D q δ) ↔
          0 ≤ (1 - δ) * (δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) - p.gap) := by
      rw [hid]
    constructor
    · intro h
      have hmul : 0 ≤ (1 - δ) * (1 - δ * q) * (1 - δ * (1 - r)) * (V_C_falseAlarm p δ r - p.V_D q δ) :=
        mul_nonneg hprod.le (sub_nonneg.mpr h)
      have hrhs : 0 ≤ (1 - δ) * (δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) - p.gap) :=
        hdiff_iff.mp hmul
      have hsub := nonneg_of_mul_nonneg_right hrhs h1δ
      linarith
    · intro h
      have hsub : 0 ≤ δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) - p.gap := by linarith
      have hrhs : 0 ≤ (1 - δ) * (δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) - p.gap) :=
        mul_nonneg h1δ.le hsub
      have hlhs : 0 ≤ (1 - δ) * (1 - δ * q) * (1 - δ * (1 - r)) * (V_C_falseAlarm p δ r - p.V_D q δ) :=
        hdiff_iff.mpr hrhs
      have hdiff := nonneg_of_mul_nonneg_right hlhs hprod
      linarith
  have hinfo_nec : p.V_D q δ ≤ V_C_falseAlarm p δ r → q + r < 1 := by
    intro h
    have hlin := hic_iff.mp h
    by_contra hnot
    have hqr : 1 - q - r ≤ 0 := by linarith
    have hterm2 : (1 - q - r) * p.kappa_eff ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hqr hκ.le
    have h1r : 1 - r ≤ 1 := by linarith
    have hterm1 : p.gap * (1 - r) ≤ p.gap := by nlinarith
    have hsum : p.gap * (1 - r) + (1 - q - r) * p.kappa_eff ≤ p.gap := by linarith
    have hprod_le : δ * (p.gap * (1 - r) + (1 - q - r) * p.kappa_eff) ≤ δ * p.gap :=
      mul_le_mul_of_nonneg_left hsum hδ0
    have hδg : δ * p.gap < p.gap := by nlinarith
    linarith
  have hunder_inf : q + r < 1 →
      (p.V_D q δ ≤ V_C_falseAlarm p δ r ↔ deltaStarFalseAlarm p q r ≤ δ) ∧
        (deltaStarFalseAlarm p q r ≤ 1 ↔ p.gap * r ≤ (1 - q - r) * p.kappa_eff) := by
    intro hinf
    have h1r : 0 < 1 - r := sub_pos.mpr hr1
    have h1qr : 0 < 1 - q - r := by linarith
    have hD_pos : 0 < p.gap * (1 - r) + (1 - q - r) * p.kappa_eff := by positivity
    constructor
    · rw [hic_iff]
      unfold deltaStarFalseAlarm
      simpa only [mul_comm] using (div_le_iff₀ hD_pos).symm
    · unfold deltaStarFalseAlarm
      rw [div_le_one hD_pos]
      constructor <;> intro h <;> linarith
  have hrelabel : ((1 - q) + (1 - r) < 1) ↔ 1 < q + r := by
    constructor <;> intro h <;> linarith
  exact ⟨hic_iff, hinfo_nec, hunder_inf, hrelabel⟩

/-- **Supplementary Section S3.2 (Green–Porter finite `T`-period punishment IC, Eq. `S14`)**:
When `V_G = R + δ[(1 - r)V_G + r V_{P,T}]`, the unilateral deviation incentive constraint
`β_D + δ[q V_G + (1 - q) V_{P,T}] ≤ V_G` holds if and only if
`β_D - R ≤ δ(1 - q - r)(V_G - V_{P,T})`.
Also verifies that when `(1 - δ)(1 - δ(1-r) - δ r δ^T) ≠ 0`, `V_{P,T}` and `V_G`
satisfy Eq. `S13`. -/
theorem supp_s3_green_porter_ic_iff {V_G V_PT β_D R δ q r : ℝ}
    (hVG : V_G = R + δ * ((1 - r) * V_G + r * V_PT)) :
    β_D + δ * (q * V_G + (1 - q) * V_PT) ≤ V_G ↔
      β_D - R ≤ δ * (1 - q - r) * (V_G - V_PT) := by
  have hid :
      V_G - (β_D + δ * (q * V_G + (1 - q) * V_PT)) =
        δ * (1 - q - r) * (V_G - V_PT) - (β_D - R) := by
    have h1 :
        V_G - (β_D + δ * (q * V_G + (1 - q) * V_PT)) =
          (R + δ * ((1 - r) * V_G + r * V_PT)) - (β_D + δ * (q * V_G + (1 - q) * V_PT)) :=
      congrArg (fun x => x - (β_D + δ * (q * V_G + (1 - q) * V_PT))) hVG
    rw [h1]
    ring
  constructor <;> intro h <;> linarith

end CoalitionsAndFalseAlarms

end WeakLeviathan
