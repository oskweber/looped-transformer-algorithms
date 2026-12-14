"""Shared evaluation helpers live in sssp_model; the old import paths still work."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import interpretability.analysis as analysis  # noqa: E402
import interpretability.plots as plots  # noqa: E402
import scripts.train_fprm as train_fprm  # noqa: E402
from sssp_model import evaluation, loss  # noqa: E402
from sssp_model.registry import load_checkpoint  # noqa: E402


def test_old_import_paths_give_the_shared_objects():
    for name in ("NO_CAP", "PAPER_FP_THRESH", "default_device", "evaluate", "format_metrics",
                 "iteration_cap", "to_device"):
        assert getattr(train_fprm, name) is getattr(evaluation, name), name
    assert analysis.NO_CAP == evaluation.NO_CAP
    assert analysis.EVAL_FP_THRESH == evaluation.PAPER_FP_THRESH == 0.1
    assert plots.stablemax is loss.stablemax


def test_load_checkpoint_returns_the_package():
    model, package = load_checkpoint("run4591")
    assert package["epoch"] == 7 and package["config"]["num_layers"] == model.config.num_layers == 1
    assert not model.training
