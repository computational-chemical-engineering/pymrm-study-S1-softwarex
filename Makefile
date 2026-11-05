PYTHON ?= python3

.PHONY: paper provenance abstract clean

# Execute the notebook: writes paper/figures/*.pdf and paper/numbers.tex. The notebook runs the
# programs in listings/, from which the paper prints Listing 1 and the excerpts of Section 3. The provenance
# is written first, so that it records the tree the outputs come from, not the executed notebook.
paper: provenance
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1800 \
	    pymrm_softwarex_examples.ipynb

# The graphical abstract (submitted as a separate file), from the listings and numbers.tex.
abstract:
	$(PYTHON) analysis/graphical_abstract.py

# Record what produced the outputs: git commit, dirty flag, pymrm version, host, date.
provenance:
	$(PYTHON) analysis/provenance.py paper/PROVENANCE.json

clean:
	rm -f paper/numbers.tex paper/figures/*.pdf
