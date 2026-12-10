"""Linear probes on the GraphFPRM's per-iteration node states.

Run every module from the repo root, e.g. python -m probes.linear; see docs/interpretability.md.

    collect.py      run the model on random graphs, save node states + labels (probes/data/)
    linear.py       fit one ridge-regression probe per iteration (or one shared), plot R^2
    costly_path.py  read the distance probes on cost_gap_graph, where the model fails
    steering.py     steer a vertex along the distance-probe direction (is it causal?)
"""
