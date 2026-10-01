# Examples and checks for the PyMRM software paper

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23079497.svg)](https://doi.org/10.5281/zenodo.23079497)

This repository reproduces every figure and every quoted number of the paper

> E.A.J.F. Peters, M. van Sint Annaland, *PyMRM: composing multiphase reactor models from sparse
> operators* (in preparation for SoftwareX).

It is kept apart from the [PyMRM repository](https://github.com/computational-chemical-engineering/pymrm)
on purpose: the paper describes one released version, and this notebook is pinned to it, while
PyMRM itself moves on.

## Contents

| Path | What |
|---|---|
| `pymrm_softwarex_examples.ipynb` | The four examples of the paper with their checks, the architecture and NumJac figures, and the generator of `paper/numbers.tex` |
| `listings/counter_diffusion.py` | The code listing printed in the paper (Section "Sample code snippets analysis"); the notebook runs this file and compares it with Example 2 |
| `paper/figures/` | The figures of the paper (generated) |
| `paper/numbers.tex` | Every quoted result as a LaTeX macro (generated) |
| `analysis/provenance.py` | Writes `paper/PROVENANCE.json` (commit, PyMRM version, host, date) |

## How to run

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    make paper          # executes the notebook; about one minute on a desktop computer

The notebook stops if the installed PyMRM is not the version in `requirements.txt`. Every
example ends with assertions on its checks (Jacobian against finite differences, backward error,
observed orders, exact limits), so a successful run is itself a test.

## Citation

Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.23079497. Please cite it
together with the paper.

## Licence

MIT (`LICENSE`).
