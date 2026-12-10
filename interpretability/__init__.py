"""Interpretability analyses of the trained SSSP FPRM.

plots.py holds the plot functions; every other module here is a script, run from
the repo root, e.g. `python -m interpretability.inspect_attention --graph trap8`.
The probe graphs themselves live in sssp_data/probe_graphs.py, the linear probes in
the probes/ package. See docs/interpretability.md for an overview.
"""