# Game-Theoretic Stability Conditions for Multi-Agent AI Coordination Under Physical Constraints

Manuscript sources, supplementary information, and a fully scripted reproduction
pipeline for the paper submitted to *PNAS Nexus*.

**Author:** Martin Hofmann (martin.hofmann@tu-ilmenau.de), Technische Universität Ilmenau
**Co-authors:** Johannes Viehweg (FH Kufstein Tirol); Patrick Mäder (TU Ilmenau / FSU Jena / iDiv)

## Summary

We analyze when multiple independently developed AI systems can coordinate stably,
subject to physical constraints from information theory, thermodynamics, and relativity.
The paper proves that strategic hedging is unavoidable, establishes a simulation
incompleteness result that rules out peer-to-peer internal verification, derives three
necessary-and-sufficient conditions for stable mediated coordination, and shows that
human institutions can mediate through observable weakness rather than superior capability.
All quantitative claims (stability volumes, sensitivity, Sobol indices) are reproducible
from the scripts in `reproduction/`.

## Repository layout

```
paper/                       Manuscript sources (PNAS Nexus / OUP template)
  main.tex                   Main article (oup-authoring-template)
  si.tex                     Supplementary Information (S-numbered)
  ref.bib                    Bibliography
  figures/                   Figures referenced by main.tex (4) and si.tex (8)
  main.pdf, si.pdf           Compiled PDFs
  oup-authoring-template.cls Vendored PNAS Nexus / OUP class
  oup-plain.bst              Vendored bibliography style (numbered)
reproduction/                Scripts and data to regenerate all figures and validate results
  generate_figures.py        Regenerate every figure in paper/figures/
  validate_figures.py        Check generated figures against the committed set
  validate_outputs.py        Reproduce and check the numerical results (volumes, sensitivity)
  validate_proofs.py         Symbolic checks of the analytical results
  run_revision_experiments.py  Monte Carlo / Sobol experiment driver
  repro/                     Reusable model, figure, and metric modules
  documentation/             Validation reports and experiment results
  requirements.txt           Python dependencies
```

## Build the paper

```
cd paper
tectonic -X compile main.tex
tectonic -X compile si.tex
```

The `oup-authoring-template` class and `oup-plain.bst` are bundled in `paper/`, so no
external template download is needed. A standard `pdflatex` + `bibtex` toolchain also works.
The PNAS Nexus masthead logo is added by the publisher at production and is intentionally
suppressed in local builds.

## Reproduce figures and results

```
python -m venv .venv && . .venv/bin/activate
pip install -r reproduction/requirements.txt

python reproduction/generate_figures.py     # regenerate paper/figures/
python reproduction/validate_figures.py      # verify figures
python reproduction/validate_outputs.py      # verify numerical results
python reproduction/validate_proofs.py       # verify analytical results
```

Validation reports are written under `reproduction/documentation/`.

## License and citation

The manuscript text and figures are © the authors. The `oup-authoring-template` class
and `oup-plain.bst` are redistributed under the LaTeX Project Public License (LPPL).
Please cite the *PNAS Nexus* article once published; until then, cite this repository
and contact martin.hofmann@tu-ilmenau.de.
