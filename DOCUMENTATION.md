# Documentation Map

A hierarchical guide to every component of the *Weak Leviathan* repository.

## 1. Entry points
- `README.md`: project overview, Lean 4 verification, LaTeX build, and full reproduction commands.
- `paper/main.pdf`: main Springer *AI & Society* manuscript (`38` pages; 6 figures, 4 tables).
- `paper/supplementary.pdf`: Electronic Supplementary Material (`15` pages; Sections S1–S5, Tables S1–S2, Figures S1–S2).
- `lean/README.md`: theorem-by-theorem mapping between the paper/ESM and all 11 Lean 4 proof modules.

## 2. Manuscript and ESM (`paper/`)
- `main.tex`: single-source manuscript organized sequentially into:
  - **Section 1 (`Introduction` & `Related Work`):** motivating questions, observability asymmetry preview, Hypothesis Flowchart (`Figure 1`).
  - **Section 2 (`Capability Limits and the Observability Asymmetry`):** strategic hedging (`Lemma 1`), simulation incompleteness (`Proposition 1`), four-way internal-verification tetralemma (`Theorem 1`), and channel compression (`Lemma 2`).
  - **Section 3 (`Action-Based Coordination and Stability Conditions`):** repeated-game model, $\textnormal{C1*}$/$\textnormal{C1**}$/$\textnormal{C2*}$ stability conditions (`Theorem 2`, `Corollary 1`), and uniform non-stationary Blackwell deterrence immunity (`Theorem 3`, `Figure 2`).
  - **Section 4 (`Stability Drivers and Behavioral Boundary Test`):** `2e5`-draw global stability volumes & Sobol variance decomposition (`Figure 3`) plus the 480-game one-shot LLM coordination-boundary experiment (`Section 4.2`, `Table 3`).
  - **Section 5 (`The Weak Leviathan: Institutional Architecture, Genesis Selection, and Policy Principles`):** separated `(C, M, E)` mediation (`Proposition 2`, `Figure 4`), canonicalized sliding-window corridor & Divide-and-Induce Genesis (`Theorem 4`, deterministic checks in `Figure 5`), and the 146-episode multi-round Linux code-sandbox governance arena across six open-weight models (`Section 5.2`, `Figure 6`), closing with policy design principles (`Section 5.3`).
  - **Section 6 (`Discussion and Conclusion`):** epistemic ledger (`Table 4`), limitations, and falsifiable predictions.
- `supplementary.tex`: Sections S1–S5 (interior/mutation hedging proofs, timescale & derivative derivations, coalition removal Cases ES/AP/NR/SL & false alarms, Sobol & $\pm 20\%$ sensitivity `Table S1`, extended tetralemma/Blackwell/Genesis derivations, `Section S5.5`/`Table S2` 146-episode code-sandbox protocol & cross-family table, and `Section S5.6` Lean 4 audit ledger).
- `ref.bib`, `sn-jnl.cls`, `sn-basic.bst`: references and Springer class/style files.

## 3. Formal verification (`lean/`)
- **11 strict `WeakLeviathan/*.lean` modules** compiled under Lean `v4.37.0` + Mathlib4 (`requiresModuleSystem=true`, `fixedToolchain=true`, `warningAsError=true`, strict implicit/linter flags, zero `sorry`).
- `WeakLeviathan/Audit.lean` & `VerifyMain.lean`: checks all **97/97** public declarations rely solely on standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
- `scripts/verify_all_kernels.sh` & `.github/workflows/lean_verification.yml`: exports transitive NDJSON closure and verifies all 6 kernels (`Lean default`, `Lean paranoid`, `nanoda`, `lean4lean`, `con-leche`, `con-ron`).

## 4. Reproduction and empirical pipelines (`reproduction/`)
- **Analytical & Monte Carlo drivers:** `run_revision_experiments.py`, `range_sensitivity_jair.py`, `run_q0_baseline.py`, `simulate_tetralemma_and_genesis.py`, `generate_figures.py`, `generate_governance_figures.py`.
- **Validators:** `validate_outputs.py`, `validate_proofs.py`, `validate_figures.py`, producing `documentation/PROOF_VALIDATION.md` and `documentation/FIGURE_VALIDATION.md`.
- **Canonical Monte Carlo outputs:** `documentation/revision_experiments_jair/{RESULTS,RANGE_SENSITIVITY}.{json,md}` and `RESULTS_q0.json` (plus deterministic tetralemma/corridor JSON in `outputs/tetralemma_genesis_metrics.json`). Any directory containing `STALE.md` is a superseded historical archive and must not be quoted.
- **One-shot boundary experiment (`experiments/prediction4/`):** `README.md`, `episodes.json` (`480` total, `476` valid), `analyze_p4.py`, `RESULTS_P4.md`.
- **Multi-round code-sandbox arena (`experiments/sandbox_world/`):**
  - `sandbox.py`, `environment.py`, `agents.py`, `run_arena.py`, `run_betty4_campaign.py`, `analyze_arena.py`, `generate_paper_figure.py`, `test_sandbox_world.py`.
  - Canonical 146-episode campaign data & report in `results_betty4/` (`all_episodes.json`, `CAMPAIGN_RESULTS.md`, `campaign_summary.pdf`, `campaign_status.json`, `router_models.json`).

## 5. Canonical numbers (quick reference)
- **Continuation stability:** $V_{\mathrm{dynamic}} = 95.8\%$ ($V_{\mathrm{immediate}} = 97.8\%$, $V_{\mathrm{myopic}} = 97.5\%$, $q=0$ baseline $96.3\%$; range sensitivity of $q \in [0, 0.3]$ is $0.004$).
- **One-shot behavioral test:** $90.6\%$ mediated / $93.8\%$ unmediated cooperation for $D < 60$; non-enforcing mediation raises dilemma ($D > 60$) cooperation from $12.8\%$ to $40.4\%$.
- **Multi-round code-sandbox arena ($n = 146$, `4,672` zero-error turns across 6 open-weight models):** `weak_leviathan` achieves `71.4%` (`20/28`) verified global completion (`69.2%` global / `61.5%` 4-dept completion under active `saboteur`+`sleeper` vs. `10.7%` / `11.5%` under `anarchy`), adversary lead `-16.5` (`-30.3` vs. `sleeper`), zero mutinies, and strips `740` syntax bits/episode; coordinator unfairness plus `agitator` induces `40.0%` P2P mutinies at $\theta = 0.70$.
