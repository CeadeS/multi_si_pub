module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import WeakLeviathan.Stability

/-!
# Comparative Statics, Tolerable Noise, and Scaling Analysis (Main Text Eqs. 8–9 & Supplementary Section S2)

Formalizes:
* Closed-form partial derivatives `∂δ*/∂κ_eff` (diminishing returns `1 : 1/4 : 1/121`
  at `q = 0`, `κ_eff ∈ {0, g, 10g}`) and `∂δ*/∂q` (monotonic degradation,
  bounded strictly below `1` for all `q < 1`).
* **Main Text Eq. (8) (`eq:qbar`)**: exact inversion `δ ≥ δ*(q) ↔ q ≤ qbar(δ)`,
  emptiness threshold `qbar(δ) ≥ 0 ↔ δ ≥ δ*(0)`, and interior round-trip `δ*(qbar(δ)) = δ`.
* **Main Text Eq. (9) (`eq:leverratio`)**: exact partial derivatives w.r.t. `β_α` and `β_κ`,
  and `|∂δ*/∂β_α| / |∂δ*/∂β_κ| = (g + κ_eff)/g > 1` independent of `q`.
* **Supplementary Section S2**: positive cross-derivative `∂²δ*/∂β_α∂β_κ = (1 - q)(D - 2gq)/D³`
  whenever `D > 2gq` (in particular for all `q ≤ 1/2`), right-derivative jump
  `1 / ((1 - q) κ_eff)` at `g → 0⁺`, `δ* = 0.1` and `δ* = 0.9` onset benchmarks,
  and normalized mutual information bound `I / H ≤ 1`.
-/

@[expose] public section

namespace WeakLeviathan

namespace ComparativeStatics

open WeakLeviathan.GovernanceParams

/-- Smooth threshold formula `δFormula g κ_eff q = g / (g + (1 - q) * κ_eff)` for `g > 0`. -/
noncomputable def deltaFormula (g κ_eff q : ℝ) : ℝ :=
  g / (g + (1 - q) * κ_eff)

/-- Exact partial derivative `∂δ*/∂κ_eff = -g(1 - q) / (g + (1 - q)κ_eff)² < 0`. -/
theorem deriv_deltaFormula_kappaEff {g κ_eff q : ℝ}
    (hg : 0 < g) (hq : q < 1) (hD : 0 < g + (1 - q) * κ_eff) :
    HasDerivAt (fun k => deltaFormula g k q)
      (-(g * (1 - q)) / (g + (1 - q) * κ_eff) ^ 2) κ_eff ∧
      -(g * (1 - q)) / (g + (1 - q) * κ_eff) ^ 2 < 0 := by
  have h1q : 0 < 1 - q := sub_pos.mpr hq
  have hdenom : HasDerivAt (fun k => g + (1 - q) * k) (1 - q) κ_eff := by
    have hmul : HasDerivAt (fun k => (1 - q) * k) (1 - q) κ_eff := by
      have hm := (hasDerivAt_id κ_eff).const_mul (1 - q)
      rwa [mul_one] at hm
    exact hmul.const_add g
  have hd_div := (hasDerivAt_const κ_eff g).div hdenom hD.ne'
  have hsimp :
      (0 * (g + (1 - q) * κ_eff) - g * (1 - q)) / (g + (1 - q) * κ_eff) ^ 2 =
        -(g * (1 - q)) / (g + (1 - q) * κ_eff) ^ 2 := by
    ring
  rw [hsimp] at hd_div
  refine ⟨hd_div, ?_⟩
  exact div_neg_of_neg_of_pos (neg_neg_of_pos (mul_pos hg h1q)) (sq_pos_of_pos hD)

/-- **Supplementary Section S2 (diminishing returns `1 : 1/4 : 1/121` at `q = 0`)**:
At `q = 0`, `|∂δ*/∂κ_eff|` equals `1/g` at `κ_eff = 0`, drops four-fold at `κ_eff = g`,
and drops by `121` at `κ_eff = 10g`. -/
theorem supp_s2_diminishing_returns_ratios {g : ℝ} (hg : 0 < g) :
    let mag := fun k : ℝ => g / (g + k) ^ 2
    mag 0 = 1 / g ∧ mag g = (1 / 4) * (1 / g) ∧ mag (10 * g) = (1 / 121) * (1 / g) := by
  dsimp only
  have hgne : g ≠ 0 := hg.ne'
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [hgne] <;> ring

/-- **Deterrence sensitivity w.r.t. detection-failure `q`**:
`∂δ*/∂q = g κ_eff / (g + (1 - q)κ_eff)² > 0`, `δ*(q)` increases strictly on `[0, 1]`,
stays strictly below `1` for every `q < 1`, and equals `1` at `q = 1`. -/
theorem deriv_deltaFormula_q {g κ_eff q : ℝ}
    (hg : 0 < g) (hκ : 0 < κ_eff) (hD : 0 < g + (1 - q) * κ_eff) :
    HasDerivAt (fun x => deltaFormula g κ_eff x)
      (g * κ_eff / (g + (1 - q) * κ_eff) ^ 2) q ∧
      0 < g * κ_eff / (g + (1 - q) * κ_eff) ^ 2 := by
  have h1q : HasDerivAt (fun x => g + (1 - x) * κ_eff) (-κ_eff) q := by
    have hsub : HasDerivAt (fun x : ℝ => 1 - x) (-1) q := by
      simpa using (hasDerivAt_id q).const_sub (1 : ℝ)
    have hmul := hsub.mul_const κ_eff
    have hadd := hmul.const_add g
    have hneg : -1 * κ_eff = -κ_eff := by ring
    rwa [hneg] at hadd
  have hd_div := (hasDerivAt_const q g).div h1q hD.ne'
  have hsimp :
      (0 * (g + (1 - q) * κ_eff) - g * (-κ_eff)) / (g + (1 - q) * κ_eff) ^ 2 =
        g * κ_eff / (g + (1 - q) * κ_eff) ^ 2 := by
    ring
  rw [hsimp] at hd_div
  exact ⟨hd_div, div_pos (mul_pos hg hκ) (sq_pos_of_pos hD)⟩

theorem deltaFormula_strictMono_q {g κ_eff q1 q2 : ℝ}
    (hg : 0 < g) (hκ : 0 < κ_eff) (hq1 : q1 < q2) (hq2 : q2 ≤ 1) :
    deltaFormula g κ_eff q1 < deltaFormula g κ_eff q2 ∧
      deltaFormula g κ_eff q1 < 1 ∧
      deltaFormula g κ_eff 1 = 1 := by
  have h1q2 : 0 ≤ 1 - q2 := sub_nonneg.mpr hq2
  have h1q1 : 0 < 1 - q1 := by linarith
  have hD1 : 0 < g + (1 - q1) * κ_eff := by positivity
  have hD2 : 0 < g + (1 - q2) * κ_eff := by positivity
  have hdiff :
      deltaFormula g κ_eff q2 - deltaFormula g κ_eff q1 =
        g * κ_eff * (q2 - q1) / ((g + (1 - q1) * κ_eff) * (g + (1 - q2) * κ_eff)) := by
    unfold deltaFormula
    field_simp [hD1.ne', hD2.ne']
    ring
  have hdiff_pos : 0 < deltaFormula g κ_eff q2 - deltaFormula g κ_eff q1 := by
    rw [hdiff]
    have hqdiff : 0 < q2 - q1 := sub_pos.mpr hq1
    positivity
  have hlt1 : deltaFormula g κ_eff q1 < 1 := by
    unfold deltaFormula
    rw [div_lt_one hD1]
    have : 0 < (1 - q1) * κ_eff := mul_pos h1q1 hκ
    linarith
  have hat1 : deltaFormula g κ_eff 1 = 1 := by
    unfold deltaFormula
    simp only [sub_self, zero_mul, add_zero]
    exact div_self hg.ne'
  exact ⟨sub_pos.mp hdiff_pos, hlt1, hat1⟩

/-- Maximum tolerable detection failure `qbar(δ)` (Main Text Eq. `eq:qbar`). -/
noncomputable def qbar (p : GovernanceParams) (δ : ℝ) : ℝ :=
  1 - (1 - δ) * p.gap / (δ * p.kappa_eff)

/-- **Main Text Eq. (8) (`eq:qbar`)**:
For `g > 0`, `κ_eff > 0`, `δ ∈ (0, 1)`, and `q ∈ [0, 1)`:
1. `C1**(q)` holds iff `q ≤ qbar(δ)`.
2. The admissible interval `[0, qbar(δ)]` is non-empty iff `δ ≥ δ*(0)`.
3. On the non-empty admissible interior (`0 ≤ qbar(δ)`), `qbar(δ) < 1` and `δ*(qbar(δ)) = δ`. -/
theorem eq8_qbar_iff (p : GovernanceParams) {δ q : ℝ}
    (hg : 0 < p.gap) (hκ : 0 < p.kappa_eff)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (_hq0 : 0 ≤ q) (hq1 : q < 1) :
    (p.C1StarStar q δ ↔ q ≤ qbar p δ) ∧
      (0 ≤ qbar p δ ↔ p.deltaStar 0 ≤ δ) ∧
      qbar p δ < 1 ∧
      (0 ≤ qbar p δ → p.deltaStar (qbar p δ) = δ) := by
  have h1δ : 0 < 1 - δ := sub_pos.mpr hδ1
  have h1q : 0 < 1 - q := sub_pos.mpr hq1
  have hnot : ¬ (p.beta_D ≤ p.beta_alpha) := by
    unfold gap at hg
    linarith
  have hD_pos : 0 < p.gap + (1 - q) * p.kappa_eff := by positivity
  have hδκ_pos : 0 < δ * p.kappa_eff := mul_pos hδ0 hκ
  have hqb_lt1 : qbar p δ < 1 := by
    unfold qbar
    have hpos : 0 < (1 - δ) * p.gap / (δ * p.kappa_eff) := by positivity
    linarith
  have hc1ss_iff : p.C1StarStar q δ ↔ q ≤ qbar p δ := by
    unfold C1StarStar deltaStar qbar
    simp only [hnot, ↓reduceIte]
    rw [div_le_iff₀ hD_pos]
    have hstep1 :
        p.gap ≤ δ * (p.gap + (1 - q) * p.kappa_eff) ↔
          (1 - δ) * p.gap ≤ (1 - q) * (δ * p.kappa_eff) := by
      constructor <;> intro h <;> linarith
    have hstep2 :
        (1 - δ) * p.gap ≤ (1 - q) * (δ * p.kappa_eff) ↔
          (1 - δ) * p.gap / (δ * p.kappa_eff) ≤ 1 - q := by
      exact (div_le_iff₀ hδκ_pos).symm
    have hstep3 :
        (1 - δ) * p.gap / (δ * p.kappa_eff) ≤ 1 - q ↔
          q ≤ 1 - (1 - δ) * p.gap / (δ * p.kappa_eff) := by
      constructor <;> intro h <;> linarith
    exact hstep1.trans (hstep2.trans hstep3)
  have h0_iff : 0 ≤ qbar p δ ↔ p.deltaStar 0 ≤ δ := by
    unfold qbar deltaStar
    simp only [hnot, ↓reduceIte, sub_zero, one_mul]
    have hD0 : 0 < p.gap + p.kappa_eff := by linarith
    rw [div_le_iff₀ hD0]
    have h1 : 0 ≤ 1 - (1 - δ) * p.gap / (δ * p.kappa_eff) ↔
        (1 - δ) * p.gap / (δ * p.kappa_eff) ≤ 1 := by
      constructor <;> intro h <;> linarith
    rw [h1, div_le_iff₀ hδκ_pos, one_mul]
    constructor <;> intro h <;> linarith
  have hround : 0 ≤ qbar p δ → p.deltaStar (qbar p δ) = δ := by
    intro _
    unfold deltaStar qbar
    simp only [hnot, ↓reduceIte]
    have hne1 : p.kappa_eff ≠ 0 := hκ.ne'
    have hne2 : δ * p.kappa_eff ≠ 0 := hδκ_pos.ne'
    have hden_eq :
        p.gap + (1 - (1 - (1 - δ) * p.gap / (δ * p.kappa_eff))) * p.kappa_eff =
          p.gap / δ := by
      field_simp [hne1, hne2, hδ0.ne']
      ring
    rw [hden_eq]
    field_simp [hg.ne', hδ0.ne']
  exact ⟨hc1ss_iff, h0_iff, hqb_lt1, hround⟩

/-- **Main Text Eq. (9) (`eq:leverratio`)**:
Explicit partial derivatives w.r.t. coordination value `β_α` and conflict cost `β_κ`:
`∂δ*/∂β_α = -(1 - q)(g + κ_eff) / D²` and `∂δ*/∂β_κ = -(1 - q) g / D²`,
yielding `|∂δ*/∂β_α| / |∂δ*/∂β_κ| = (g + κ_eff) / g > 1` independent of `q`. -/
theorem eq9_lever_ratio {β_α β_D β_κ q : ℝ}
    (hD_gt : β_α < β_D) (hκ : 0 < β_α + β_κ) (_hq0 : 0 ≤ q) (hq1 : q < 1) :
    let g : ℝ := β_D - β_α
    let κ_eff : ℝ := β_α + β_κ
    let D : ℝ := g + (1 - q) * κ_eff
    let f_alpha : ℝ → ℝ := fun a => (β_D - a) / ((β_D - a) + (1 - q) * (a + β_κ))
    let f_kappa : ℝ → ℝ := fun k => (β_D - β_α) / ((β_D - β_α) + (1 - q) * (β_α + k))
    let dα : ℝ := -((1 - q) * (g + κ_eff)) / D ^ 2
    let dκ : ℝ := -((1 - q) * g) / D ^ 2
    HasDerivAt f_alpha dα β_α ∧
      HasDerivAt f_kappa dκ β_κ ∧
      |dα| / |dκ| = (g + κ_eff) / g ∧
      1 < (g + κ_eff) / g := by
  dsimp only
  set g : ℝ := β_D - β_α
  set κ_eff : ℝ := β_α + β_κ
  set D : ℝ := g + (1 - q) * κ_eff
  have hg_pos : 0 < g := sub_pos.mpr hD_gt
  have h1q_pos : 0 < 1 - q := sub_pos.mpr hq1
  have hD_pos : 0 < D := by positivity
  have hnum_a : HasDerivAt (fun a : ℝ => β_D - a) (-1) β_α := by
    simpa using (hasDerivAt_id β_α).const_sub β_D
  have hden_a : HasDerivAt (fun a : ℝ => (β_D - a) + (1 - q) * (a + β_κ)) (-q) β_α := by
    have h1 : HasDerivAt (fun a : ℝ => β_D - a) (-1) β_α := hnum_a
    have ha : HasDerivAt (fun a : ℝ => a + β_κ) 1 β_α := (hasDerivAt_id β_α).add_const β_κ
    have h2 : HasDerivAt (fun a : ℝ => (1 - q) * (a + β_κ)) (1 - q) β_α := by
      have hm := ha.const_mul (1 - q)
      rwa [mul_one] at hm
    have hadd : HasDerivAt (fun a : ℝ => (β_D - a) + (1 - q) * (a + β_κ)) (-1 + (1 - q)) β_α :=
      h1.add h2
    have hq_eq : -1 + (1 - q) = -q := by ring
    rwa [hq_eq] at hadd
  have hd_alpha := hnum_a.div hden_a hD_pos.ne'
  have hsimp_a :
      ((-1) * D - g * (-q)) / D ^ 2 = -((1 - q) * (g + κ_eff)) / D ^ 2 := by
    dsimp [D, g, κ_eff]
    ring
  rw [hsimp_a] at hd_alpha
  have hden_k : HasDerivAt (fun k : ℝ => g + (1 - q) * (β_α + k)) (1 - q) β_κ := by
    have hk : HasDerivAt (fun k : ℝ => β_α + k) 1 β_κ := (hasDerivAt_id β_κ).const_add β_α
    have hmul : HasDerivAt (fun k : ℝ => (1 - q) * (β_α + k)) (1 - q) β_κ := by
      have hm := hk.const_mul (1 - q)
      rwa [mul_one] at hm
    exact hmul.const_add g
  have hd_kappa := (hasDerivAt_const β_κ g).div hden_k hD_pos.ne'
  have hsimp_k : (0 * D - g * (1 - q)) / D ^ 2 = -((1 - q) * g) / D ^ 2 := by ring
  rw [hsimp_k] at hd_kappa
  have hda_neg : -((1 - q) * (g + κ_eff)) / D ^ 2 < 0 := by
    have hnum_neg : -((1 - q) * (g + κ_eff)) < 0 := by nlinarith
    exact div_neg_of_neg_of_pos hnum_neg (sq_pos_of_pos hD_pos)
  have hdk_neg : -((1 - q) * g) / D ^ 2 < 0 := by
    have hnum_neg : -((1 - q) * g) < 0 := by nlinarith
    exact div_neg_of_neg_of_pos hnum_neg (sq_pos_of_pos hD_pos)
  have hratio :
      |-((1 - q) * (g + κ_eff)) / D ^ 2| / |-((1 - q) * g) / D ^ 2| = (g + κ_eff) / g := by
    rw [abs_of_neg hda_neg, abs_of_neg hdk_neg]
    have h1qne : 1 - q ≠ 0 := h1q_pos.ne'
    have hDne : D ≠ 0 := hD_pos.ne'
    have hgne : g ≠ 0 := hg_pos.ne'
    field_simp [h1qne, hDne, hgne]
  have hgt1 : 1 < (g + κ_eff) / g := by
    rw [lt_div_iff₀ hg_pos]
    linarith
  exact ⟨hd_alpha, hd_kappa, hratio, hgt1⟩

/-- **Supplementary Section S2 (Eq. `S8`, cross-derivative of `∂δ*/∂β_α` w.r.t. `β_κ`)**:
`∂²δ*/∂β_α∂β_κ = (1 - q)(D - 2gq) / D³` where `D = g + (1 - q)κ_eff`, which is
strictly positive whenever `D > 2gq` (and in particular whenever `q ≤ 1/2`, `g > 0`, `κ_eff > 0`). -/
theorem supp_s2_cross_derivative_substitutes {β_α β_D β_κ q : ℝ}
    (hD_gt : β_α < β_D) (hκ : 0 < β_α + β_κ) (_hq0 : 0 ≤ q) (hq1 : q < 1) :
    let g : ℝ := β_D - β_α
    let d_alpha_of_k : ℝ → ℝ := fun k => -((1 - q) * (g + (β_α + k))) / (g + (1 - q) * (β_α + k)) ^ 2
    let D : ℝ := g + (1 - q) * (β_α + β_κ)
    let cross : ℝ := (1 - q) * (D - 2 * g * q) / D ^ 3
    HasDerivAt d_alpha_of_k cross β_κ ∧
      (2 * g * q < D → 0 < cross) ∧
      (q ≤ 1 / 2 → 0 < cross) := by
  dsimp only
  set g : ℝ := β_D - β_α
  set D : ℝ := g + (1 - q) * (β_α + β_κ)
  have hg_pos : 0 < g := sub_pos.mpr hD_gt
  have h1q_pos : 0 < 1 - q := sub_pos.mpr hq1
  have hD_pos : 0 < D := by positivity
  have hnum : HasDerivAt (fun k : ℝ => -((1 - q) * (g + (β_α + k)))) (-(1 - q)) β_κ := by
    have h1 : HasDerivAt (fun k : ℝ => β_α + k) 1 β_κ := (hasDerivAt_id β_κ).const_add β_α
    have hk : HasDerivAt (fun k : ℝ => g + (β_α + k)) 1 β_κ := h1.const_add g
    have hm : HasDerivAt (fun k : ℝ => (1 - q) * (g + (β_α + k))) (1 - q) β_κ := by
      have h := hk.const_mul (1 - q)
      rwa [mul_one] at h
    exact hm.neg
  have hD_k : HasDerivAt (fun k : ℝ => g + (1 - q) * (β_α + k)) (1 - q) β_κ := by
    have h1 : HasDerivAt (fun k : ℝ => β_α + k) 1 β_κ := (hasDerivAt_id β_κ).const_add β_α
    have h2 : HasDerivAt (fun k : ℝ => (1 - q) * (β_α + k)) (1 - q) β_κ := by
      have hm := h1.const_mul (1 - q)
      rwa [mul_one] at hm
    exact h2.const_add g
  have hden : HasDerivAt (fun k : ℝ => (g + (1 - q) * (β_α + k)) ^ 2) (2 * D * (1 - q)) β_κ := by
    have hpow : HasDerivAt (fun k : ℝ => (g + (1 - q) * (β_α + k)) ^ 2)
        (((2 : ℕ) : ℝ) * (g + (1 - q) * (β_α + β_κ)) ^ (2 - 1) * (1 - q)) β_κ :=
      HasDerivAt.pow hD_k 2
    have hpow_eq : (((2 : ℕ) : ℝ) * (g + (1 - q) * (β_α + β_κ)) ^ (2 - 1) * (1 - q)) =
        2 * D * (1 - q) := by
      dsimp [D]
      norm_num
    rwa [hpow_eq] at hpow
  have hdiv := hnum.div hden (pow_ne_zero 2 hD_pos.ne')
  have hsimp :
      (-(1 - q) * D ^ 2 - (-((1 - q) * (g + (β_α + β_κ)))) * (2 * D * (1 - q))) / (D ^ 2) ^ 2 =
        (1 - q) * (D - 2 * g * q) / D ^ 3 := by
    have hDne : D ≠ 0 := hD_pos.ne'
    have hid_sub : D - 2 * g * q = (2 * (1 - q) * (g + (β_α + β_κ)) - D) := by
      dsimp [D, g]
      ring
    rw [hid_sub]
    field_simp [hDne]
    ring
  rw [hsimp] at hdiv
  refine ⟨hdiv, ?_, ?_⟩
  · intro hD_gt_2gq
    have h1 : 0 < D - 2 * g * q := sub_pos.mpr hD_gt_2gq
    positivity
  · intro hq_half
    have hD_gt_2gq : 2 * g * q < D := by
      dsimp [D]
      have hterm : 0 < (1 - q) * (β_α + β_κ) := mul_pos h1q_pos hκ
      have hgq : 2 * g * q ≤ g := by nlinarith
      linarith
    have h1 : 0 < D - 2 * g * q := sub_pos.mpr hD_gt_2gq
    positivity

/-- **Supplementary Section S2 (phase-transition right-derivative and benchmarks)**:
1. As `g → 0⁺`, `δ*(q)/g → 1 / ((1 - q) κ_eff)`.
2. `δFormula g κ_eff q = 1/10 ↔ g = (1 - q) * κ_eff / 9` and `9/10 ↔ g = 9 * (1 - q) * κ_eff`.
3. Normalized mutual information obeys `I / H ≤ 1` when `0 ≤ I ≤ H` and `0 < H`. -/
theorem supp_s2_boundary_jump_and_benchmarks {κ_eff q : ℝ}
    (hκ : 0 < κ_eff) (hq1 : q < 1) :
    Filter.Tendsto (fun g => deltaFormula g κ_eff q / g)
        (nhdsWithin 0 (Set.Ioi 0)) (nhds (1 / ((1 - q) * κ_eff))) ∧
      (∀ g > 0, deltaFormula g κ_eff q = 1 / 10 ↔ g = (1 - q) * κ_eff / 9) ∧
      (∀ g > 0, deltaFormula g κ_eff q = 9 / 10 ↔ g = 9 * ((1 - q) * κ_eff)) ∧
      (∀ I H : ℝ, 0 ≤ I → I ≤ H → 0 < H → I / H ≤ 1) := by
  have h1q : 0 < 1 - q := sub_pos.mpr hq1
  have hc_pos : 0 < (1 - q) * κ_eff := mul_pos h1q hκ
  have hlim :
      Filter.Tendsto (fun g => (g + (1 - q) * κ_eff)⁻¹)
        (nhdsWithin 0 (Set.Ioi 0)) (nhds (1 / ((1 - q) * κ_eff))) := by
    have hadd :
        Filter.Tendsto (fun g : ℝ => g + (1 - q) * κ_eff)
          (nhdsWithin 0 (Set.Ioi 0)) (nhds (0 + (1 - q) * κ_eff)) :=
      (continuousAt_id.add continuousAt_const).continuousWithinAt
    rw [zero_add] at hadd
    simpa only [one_div] using hadd.inv₀ hc_pos.ne'
  have heq_on :
      ∀ᶠ g in nhdsWithin (0 : ℝ) (Set.Ioi 0),
        deltaFormula g κ_eff q / g = (g + (1 - q) * κ_eff)⁻¹ := by
    rw [eventually_nhdsWithin_iff]
    refine Filter.Eventually.of_forall ?_
    intro g hg
    have hgne : g ≠ 0 := ne_of_gt hg
    unfold deltaFormula
    field_simp [hgne]
  refine ⟨hlim.congr' (heq_on.mono fun _ h => h.symm), ?_, ?_, ?_⟩
  · intro g hg
    have hD : 0 < g + (1 - q) * κ_eff := by positivity
    unfold deltaFormula
    rw [div_eq_iff hD.ne']
    constructor <;> intro h <;> linarith
  · intro g hg
    have hD : 0 < g + (1 - q) * κ_eff := by positivity
    unfold deltaFormula
    rw [div_eq_iff hD.ne']
    constructor <;> intro h <;> linarith
  · intro I H _ hIH hH
    exact (div_le_one hH).mpr hIH

end ComparativeStatics

end WeakLeviathan
