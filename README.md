# Examples and checks for the PyMRM software paper

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23079496.svg)](https://doi.org/10.5281/zenodo.23079496)

This repository reproduces every figure and every quoted number of the paper

> E.A.J.F. Peters, M. van Sint Annaland, *PyMRM: composing multiphase reactor models from sparse
> operators* (SoftwareX, revised after review).

It is kept apart from the [PyMRM repository](https://github.com/computational-chemical-engineering/pymrm)
on purpose: the paper describes one released version, PyMRM 3.4.0, and this notebook is pinned to
it, while PyMRM itself moves on.

## Contents

| Path | What |
|---|---|
| `pymrm_softwarex_examples.ipynb` | The four examples of the paper with their checks, the architecture and NumJac figures, and the generator of `paper/numbers.tex` |
| `listings/counter_diffusion.py` | Example 1, counter-diffusion; printed in full as Listing 1 |
| `listings/sphere.py` | Example 2, diffusion and reaction in a catalyst particle |
| `listings/packed_bed.py` | Example 3, the packed bed of resolved particles, catalytic and adsorbing; excerpts are printed in Section 3.3 |
| `listings/channel.py` | Example 4, the channel with a catalytic wall, with upwind or TVD convection; excerpts are printed in Section 3.4 |
| `analysis/numjac_cost.py` | Revision 1: calls of the local term per NumJac Jacobian, its time and peak memory up to $10^6$ cells |
| `analysis/steep_front.py` | Revision 1: Newton's method with the exact TVD (van Leer) Jacobian on a steep front, 100 to 1600 cells |
| `analysis/two_phase.py` | Revision 1: a counter-current gas-liquid exchanger with the two phases on the trailing axis; balance errors and the exact solution |
| `analysis/graphical_abstract.py` | The graphical abstract, from the listings and `paper/numbers.tex` |
| `analysis/provenance.py` | Writes `paper/PROVENANCE.json`: commit, clean or dirty tree, CPU, Python and library versions, date |
| `paper/figures/` | The figures of the paper (generated) |
| `paper/numbers.tex` | Every quoted result as a LaTeX macro (generated); the notebook runs the three `analysis/` scripts and quotes their results |
| `requirements.txt`, `requirements-lock.txt` | The pinned PyMRM version, and the complete environment that produced `paper/` |

The verbatim excerpts in the paper are exact lines of the files in `listings/`.

## How to run

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt     # or requirements-lock.txt for the exact environment
    make paper                          # executes the notebook; a few minutes on a desktop computer
    make abstract                       # the graphical abstract

The notebook stops if the installed PyMRM is not the version in `requirements.txt`. Every
example ends with assertions on its checks (Jacobian against finite differences, backward error,
observed orders, exact limits), so a successful run is itself a test. Timings are medians of
five runs and depend on the machine; `paper/PROVENANCE.json` records the one used for the paper.

## Citation

Every release is archived on Zenodo. The DOI
[10.5281/zenodo.23079496](https://doi.org/10.5281/zenodo.23079496) always resolves to the latest
version; version 1.2.0 reproduces the revised paper and version 1.1.0 the paper as first submitted. Please cite it together
with the paper.

## Licence

MIT (`LICENSE`).
