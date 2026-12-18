# The Weak Leviathan: Action-Based Mediation and Stability Conditions for Multi-Agent AI Governance

Manuscript sources, Electronic Supplementary Material, machine-checked Lean 4 proofs, and a deterministic + behavioral reproduction pipeline for *The Weak Leviathan: Action-Based Mediation and Stability Conditions for Multi-Agent AI Governance* (*AI & Society*, Springer Nature `sn-jnl`).

**Corresponding author:** Martin Hofmann (`martin.hofmann@tu-ilmenau.de`), Technische Universität Ilmenau  
**Co-authors:** Johannes Viehweg (Hochschule Zittau/Görlitz); Patrick Mäder (Technische Universität Ilmenau / FSU Jena / iDiv)

## Summary

Can autonomous AI systems developed by competing actors coordinate stably without a central omnipotent enforcer, and can slower human institutions govern agents far superior in compute speed and capacity? Under shared physical infrastructure interference, zero defensive hedging is never evolutionarily stable (Lemma 1). Real-time internal peer verification simultaneously fails across a four-way impossibility tetralemma (Proposition 1, Theorem 1): mutual full simulation collapses productive coalition output below one unmonitored agent, nested I-POMDP belief hierarchies scale exponentially while mean-field histograms lose individual deviator attribution, bounded heuristics fall to pigeonhole collisions and sleeper/diagonalization exploits while unmediated no-swap-regret learners collapse to mutual defection, and runtime cryptographic or GPU confidential-computing checks face backdoor, side-channel, and prover-overhead limits.

Yet external physical actions remain publicly observable. Canonicalized public signaling substitutes for peer-belief tracking and compresses coordination into a 1-bit public state (Lemma 2), yielding closed-form stability conditions for immediate within-period deterrence ($\textnormal{C1*}$), dynamic grim-trigger sustainability ($\textnormal{C1**}$), and conservative coalition participation ($\textnormal{C2*}$) under detection-failure probability $q$ (Theorem 2, Corollary 1) as well as uniform Blackwell optimality against arbitrary history-dependent, randomized non-stationary adversaries (Theorem 3). Global sensitivity over eight inputs (`2e5` draws) yields continuation volume $V_{\mathrm{dynamic}} = 95.8\%$ ($V_{\mathrm{immediate}} = 97.8\%$, $V_{\mathrm{myopic}} = 97.5\%$), showing realistic monitoring noise ($q \in [0, 0.3]$) reduces stability by only $0.5$ percentage points while outside options, institutional membership value ($\beta_\Omega$), and patience ($\delta$) dominate. Separating Genesis commitment via exclusive interoperability and sequential Divide-and-Induce entry subsidies ($t = 0$), a non-enforcing canonicalized public log, and automated sliding-window token-bucket sanctions operates inside a two-tier out-of-band cost corridor (Proposition 2, Theorem 4). All **97/97** analytical theorems are machine-checked in Lean 4 (`v4.37.0`) across **6 kernels**, complemented by deterministic tetralemma/corridor simulations, a 480-game one-shot boundary test (`reproduction/experiments/prediction4/`), and a 146-episode ($4{,}672$-turn) multi-round Linux code-sandbox evaluation across six open-weight models (`reproduction/experiments/sandbox_world/`).

See [`DOCUMENTATION.md`](./DOCUMENTATION.md) for a full repository map.

## Repository layout

```text
DOCUMENTATION.md                           Hierarchical documentation map
paper/                                     Springer AI & Society LaTeX sources & PDFs
  main.tex, main.pdf                       Main manuscript (38 pages; Sections 1-6, 6 figs, 4 tables)
  supplementary.tex, supplementary.pdf     Electronic Supplementary Material (15 pages; S1-S5, Tables S1-S2)
  ref.bib, sn-jnl.cls, sn-basic.bst        Bibliography & vendored Springer Nature template files
  figures/                                 Publication PDF figures (incl. flowchart & sandbox arena Fig 6)
lean/                                      Lean 4 formalization (v4.37.0 + Mathlib4; ZERO sorry)
  WeakLeviathan/*.lean                     11 proof modules + Audit.lean (97 theorems) & VerifyMain.lean
  scripts/verify_all_kernels.sh            Runs strict axiom audit + all 6 independent/C++ kernels
  README.md                                Theorem-to-paper correspondence ledger
reproduction/                              Deterministic scripts, validators, & empirical datasets
  run_revision_experiments.py              Monte Carlo & Sobol sensitivity pipeline (seed 0)
  range_sensitivity_jair.py                +/-20% range-sensitivity evaluation across 8 parameters
  run_q0_baseline.py                       Perfect-monitoring (q=0) baseline
  simulate_tetralemma_and_genesis.py       Deterministic tetralemma, adversarial DP, & corridor checks
  generate_figures.py, generate_governance_figures.py   Generate main/supplement analytical figures
  validate_outputs.py, validate_proofs.py, validate_figures.py   Numeric & invariant validators
  repro/                                   Core analytical models, metrics, & plotting helpers
  documentation/revision_experiments_jair/ Canonical JSON/MD stability & sensitivity outputs
  experiments/prediction4/                 480-game one-shot boundary experiment (protocol, episodes, script)
  experiments/sandbox_world/               146-episode multi-round Linux code-sandbox arena & results_betty4/
.github/workflows/lean_verification.yml    CI workflow enforcing 6-kernel Lean 4 verification
```

## Verify Lean 4 formal proofs

```bash
cd lean
lake exe cache get
lake build
lake exe verify_proofs
lake env lean WeakLeviathan/Audit.lean
./scripts/verify_all_kernels.sh
```

`./scripts/verify_all_kernels.sh` verifies zero `sorry`/custom axioms (`propext`, `Classical.choice`, `Quot.sound` only) across all 97 audited theorems and replays the proof DAG through `Lean default`, `Lean paranoid` (`leanchecker-paranoid`), `nanoda`, `lean4lean`, `con-leche`, and `con-ron`.

## Build the paper and ESM

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex supplementary && bibtex supplementary && pdflatex supplementary && pdflatex supplementary
# Or equivalently with Tectonic:
# tectonic main.tex && tectonic supplementary.tex
```

## Reproduce figures and empirical analyses

```bash
pip install -r reproduction/requirements.txt

python3 reproduction/run_revision_experiments.py --out-dir reproduction/documentation/revision_experiments_jair
python3 reproduction/range_sensitivity_jair.py
python3 reproduction/simulate_tetralemma_and_genesis.py
python3 reproduction/generate_figures.py --results reproduction/documentation/revision_experiments_jair/RESULTS.json --out-dir paper/figures
python3 reproduction/generate_governance_figures.py
python3 reproduction/experiments/sandbox_world/generate_paper_figure.py

python3 reproduction/validate_outputs.py --fig-dir paper/figures
python3 reproduction/validate_proofs.py
python3 reproduction/validate_figures.py
(cd reproduction/experiments/prediction4 && python3 analyze_p4.py)
python3 reproduction/experiments/sandbox_world/test_sandbox_world.py
```

## License and citation

Manuscript text, Lean proofs, and original reproduction code/datasets are © the authors. Vendored Springer `sn-jnl.cls` and style files remain subject to their respective LaTeX Project Public License (LPPL) terms. Until publication, please cite this repository and contact `martin.hofmann@tu-ilmenau.de`.
