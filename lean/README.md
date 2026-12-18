# Lean 4 Formalization: *The Weak Leviathan*

Machine-checked Lean 4 (`v4.37.0` with Mathlib4) proofs of every analytical claim in the main manuscript (`paper/main.tex`) and Electronic Supplementary Material (`paper/supplementary.tex`).

## Quick Verification

```bash
cd lean
lake exe cache get
lake build
lake exe verify_proofs
lake env lean WeakLeviathan/Audit.lean
./scripts/verify_all_kernels.sh
```

Every theorem compiles under Lean's strict `module` system (`requiresModuleSystem := true`, `fixedToolchain := true`) and hardest compiler/linter flags (`warningAsError := true`, `autoImplicit := false`, `relaxedAutoImplicit := false`, `debug.skipKernelTC := false`, `linter.unusedVariables`, `linter.deprecated`, `linter.unusedTactic`, `linter.unreachableTactic`, `linter.unusedSimpArgs`, `linter.unnecessarySimpa`), with zero `sorry` placeholders, zero `admit`, and only standard Lean/Mathlib axioms (`propext`, `Classical.choice`, `Quot.sound`) across all **97/97** public theorems and lemmas.

`./scripts/verify_all_kernels.sh` (also executed in GitHub Actions by `.github/workflows/lean_verification.yml`) exports the transitive proof DAG via `leanexport` and verifies acceptance across all four independent bundled Lean 4 kernels plus both C++ kernels inside a `bubblewrap` sandbox (`lake check --paranoid`):
- `Lean default` (official C++ kernel via `leanchecker` and `--from-export`)
- `Lean paranoid` (hardened C++ kernel via `leanchecker-paranoid`)
- `nanoda` (independent Rust kernel with `"unpermitted_axiom_hard_error": true` allowing only `propext`, `Classical.choice`, `Quot.sound`)
- `lean4lean` (independent Lean 4 kernel)
- `con-leche` (soundness-proved Lean 4 kernel in `--verified` mode)
- `con-ron` (soundness-proved Rust kernel in `--verified` mode)

## Correspondence Table

| Paper Result | Lean Module | Key Declarations |
|---|---|---|
| Section 2.1 Lemma 1 (`lem:hedging`) | `WeakLeviathan/Hedging.lean` | `lemma1_payoff_diff_zero`, `lemma1_hedging_dominates_at_zero`, `lemma1_no_zero_hedging_ess`, `lemma1_replicator_instability_near_zero` |
| Supplementary Section S1 (interior & mutation) | `WeakLeviathan/Hedging.lean` | `supp_s1_saturation_limit`, `supp_s1_payoff_at_one_lt`, `supp_s1_interior_equilibrium_exists`, `supp_s1_asymptotic_stability_deriv`, `supp_s1_mutation_interior_rest_point_exists`, `supp_s1_mutation_persistence` |
| Section 2.2 Proposition 1 (`thm:incompleteness`) | `WeakLeviathan/SimulationBound.lean` | `prop1_simulation_bound`, `prop1_necessity_contradicts_equal_capacity`, `prop1_slack_or_asymmetric_feasible`, `observability_asymmetry_channel_bounds` |
| Section 2.3 Theorem 1 (`thm:tetralemma`) & Section S5.2 | `WeakLeviathan/SimulationAndHeuristics.lean` | `l21_n_agent_productivity_collapse`, `l21_oesterheld_gfb_collapse`, `l22_nested_belief_exponential`, `l22_mean_field_attribution_blindness`, `l23_external_spot_check_iff`, `l23_internal_backdoor_evasion`, `l31_heuristic_pigeonhole_collision`, `l31_reverse_simulation_mimicry_gain`, `l32_heuristic_escalation_wall`, `l32_deterministic_predictor_diagonalization`, `l32_no_swap_regret_dilemma_and_first_strike_failure` |
| Section 2.3 Theorem 1 (`thm:tetralemma`), Section 5.1 Theorem 4 (`thm:genesis`) & Section S5.2/S5.4 | `WeakLeviathan/VerificationLimits.lean` | `l33_self_referential_semantic_undecidability`, `l33_two_model_spoofing_without_binding`, `l33_zkml_backdoor_and_input_omission_orthogonality`, `l42_canonicalization_eliminates_surface_stego_and_lifts_mi`, `l42_fixed_bucket_vs_sliding_window_caps_temptation`, `l43_four_class_pipeline_coverage`, `l43_ungrounded_program_equilibrium_defeated` |
| Section 3.1 Lemma 2 (`lem:info_quotient`) & Section S5.1 | `WeakLeviathan/InformationConstraints.lean` | `InfoDecomposition.l11_mutual_info_chain_rule`, `InfoDecomposition.l11_belief_channel_substitution`, `l11_finite_kl_nonneg`, `l12_agreement_entropy_bound`, `l12_coordination_impossible_above_ceiling`, `l12_concave_jensen_two_point`, `l12_fano_stability_before_info_loss`, `l13_public_state_card_two`, `l13_quotient_policy_factorization` |
| Section 3.1 (stage game & irreversibility) | `WeakLeviathan/Stability.lean` | `victim_harm_sum`, `all_defect_stage_nash`, `irreversibility_essential`, `discounted_constant_tsum`, `oversight_cancels`, `perpetual_deviation_bellman_iff`, `one_shot_iff_perpetual_iff_linear` |
| Section 3.2 Theorem 2 (`thm:stability`) & Corollary 1 (`cor:regimes`) | `WeakLeviathan/Stability.lean` | `thm1_c1starstar_iff_ic`, `thm1_coordination_regime_robust`, `thm1_additive_core_unique`, `thm1_c2star_conservative`, `thm1_zero_outside_option_never_binds`, `thm1_joint_sufficiency`, `thm1_c1star_not_necessary_witness`, `cor1_immediate_iff_ic`, `cor1_myopic_subset_iff_c1star`, `cor1_neither_regime_implies_other` |
| Section 3.2 Theorem 3 (`thm:blackwell`) & Section S5.3 | `WeakLeviathan/BlackwellImmunity.lean` | `l41_punish_state_exact`, `l41_always_coop_exact`, `l41_robust_blackwell_finite_horizon`, `l41_robust_blackwell_asymptotic_optimality`, `l41_burst_necessity_and_false_alarm_closure` |
| Eqs. (8)–(9) & Supplementary Section S2 | `WeakLeviathan/ComparativeStatics.lean` | `deriv_deltaFormula_kappaEff`, `supp_s2_diminishing_returns_ratios`, `deriv_deltaFormula_q`, `deltaFormula_strictMono_q`, `eq8_qbar_iff`, `eq9_lever_ratio`, `supp_s2_cross_derivative_substitutes`, `supp_s2_boundary_jump_and_benchmarks` |
| Section 5 Proposition 2 (`thm:leviathan`) | `WeakLeviathan/Architecture.lean` | `binary_state_cannot_identify_deviator`, `prop2_weak_leviathan_mediation` |
| Section 5.1 Theorem 4 (`thm:genesis`) & Section S5.4 | `WeakLeviathan/Genesis.lean` | `l51_sleeper_breaks_naive_single_crossing`, `l51_pooling_safe_dominance_and_tainted_exit`, `l52_token_bucket_restores_deterrence`, `l52_two_tier_net_welfare_corridor`, `EntryGame.l53_divide_and_induce_ieds`, `EntryGame.l53_budget_lower_bound_and_nonexclusive_break` |
| Supplementary Section S3.1 (Cases ES, AP, NR, SL) | `WeakLeviathan/CoalitionsAndFalseAlarms.lean` | `supp_s3_case_ES`, `supp_s3_case_AP`, `supp_s3_case_AP_quorum_one`, `supp_s3_case_NR`, `supp_s3_case_SL` |
| Supplementary Section S3.2 (false alarms & Green–Porter) | `WeakLeviathan/CoalitionsAndFalseAlarms.lean` | `supp_s3_grim_false_alarm_bellman`, `supp_s3_false_alarm_complete`, `supp_s3_green_porter_ic_iff` |
