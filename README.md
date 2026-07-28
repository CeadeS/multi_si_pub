# Game-Theoretic Stability Conditions for Multi-Agent AI Coordination Under Physical Constraints and Imperfect Monitoring

Manuscript sources and a fully scripted reproduction pipeline. Every quantitative
claim in the paper (stability volumes, range sensitivity, Sobol indices, and the
behavioral experiment) regenerates from the scripts in `reproduction/` (fixed seeds).

**Author:** Martin Hofmann (martin.hofmann@tu-ilmenau.de), Technische Universität Ilmenau
**Co-authors:** Johannes Viehweg (Hochschule Zittau/Görlitz); Patrick Mäder (TU Ilmenau / FSU Jena / iDiv)

## Summary

We analyze when multiple independently developed AI systems can coordinate stably,
under constraints no capability can remove: finite energy, finite information, finite
signal velocity. Unlike classical treatments, actions are not assumed to be perfectly
observed; a detection-failure probability q runs through every result. The paper shows
that some defensive hedging always pays when systems share an exploitable substrate,
that verifying a peer by full real-time simulation exceeds an equal peer's budget,
and that cooperation built on observed actions is stable under three explicit
conditions: dynamic sustainability (necessary and sufficient for the specified
grim-trigger strategy, with patience threshold delta*(q) = g / (g + (1-q) kappa_eff)),
a deliberately conservative participation bound (so reported stability regions are
certified lower bounds), and one-period deterrence (the strengthening that removes
the discount-factor dependence of action obedience where sanctions are
machine-executable). A weak, non-enforcing institution that keeps an authenticated
public record supplies the common signals this coordination needs; enforcement and
commitment live in separate automated layers. A first behavioral test (480 one-shot
games among current language-model agents) agrees with the theory's boundary.

See `DOCUMENTATION.md` for a hierarchical map of everything in this repository.

## Repository layout

```
DOCUMENTATION.md             Hierarchical documentation map (start here for docs)
paper/                       Manuscript sources (self-contained; all proofs in-paper)
  main.tex                   Article incl. appendices A-G and reproducibility checklist
  main.pdf                   Compiled PDF (38 pages)
  ref.bib                    Bibliography (biblatex)
  jair.cls, acmart.cls       Vendored journal class (ACM acmart-based)
  acmauthoryear.*, acmdatamodel.dbx  Vendored bibliography style files
  figures/                   PDF figures referenced by main.tex
reproduction/                Scripts and data to regenerate all figures and results
  run_revision_experiments.py  Monte Carlo / Sobol experiment driver (seed 0)
  range_sensitivity_jair.py    +/-20% range-sensitivity analysis (all 8 parameters)
  run_q0_baseline.py           Perfect-monitoring (q=0) baseline
  generate_figures.py          Regenerate every figure in paper/figures/
  validate_outputs.py          Reproduce and check the numerical results
  validate_proofs.py           Independent checks of the closed-form results
  validate_figures.py          Check generated figures against committed results
  repro/                       Reusable model, figure, and metric modules
  documentation/               Canonical experiment results and validation reports
  experiments/prediction4/     Behavioral test of Prediction 4 (protocol, raw episodes, analysis)
  requirements.txt             Python dependencies
```

## Build the paper

```
cd paper
pdflatex main && biber main && pdflatex main && pdflatex main
```

All class and bibliography style files are vendored in `paper/`, so no template
download is needed. The build requires a TeX distribution with `biber`
(e.g., TeX Live / TinyTeX).

## Reproduce figures and results

```
python -m venv .venv && . .venv/bin/activate
pip install -r reproduction/requirements.txt

python reproduction/run_revision_experiments.py --out-dir reproduction/documentation/revision_experiments_jair
python reproduction/range_sensitivity_jair.py
python reproduction/generate_figures.py --results reproduction/documentation/revision_experiments_jair/RESULTS.json --out-dir paper/figures
python reproduction/validate_outputs.py --fig-dir paper/figures
python reproduction/validate_proofs.py
python reproduction/validate_figures.py
python reproduction/experiments/prediction4/analyze_p4.py   # from within that directory
```

Key result artifacts:
- `reproduction/documentation/revision_experiments_jair/RESULTS.{json,md}`: certified continuation volume V_dynamic = 0.9582, myopic benchmark V_myopic = 0.9747, full immediate-regime volume V_immediate = 0.9777, and Sobol indices
- `reproduction/documentation/revision_experiments_jair/RANGE_SENSITIVITY.{json,md}`: range-sensitivity table
- `reproduction/documentation/{PROOF,FIGURE}_VALIDATION.md`: validation reports
- `reproduction/experiments/prediction4/RESULTS_P4.md`: behavioral experiment (476 valid episodes)

Directories marked with a `STALE.md` header contain superseded archives and must
not be quoted. All pipeline experiments are deterministic (seed 0); a from-scratch
rerun reproduces the committed results. The behavioral episodes are recorded raw in
`episodes.json`; the analysis is deterministic given that file.

## License and citation

The manuscript text and figures are © the authors. The vendored `acmart`-based class
and bibliography style files are redistributed under the LaTeX Project Public License
(LPPL). Until the article is published, please cite this repository and contact
martin.hofmann@tu-ilmenau.de.
