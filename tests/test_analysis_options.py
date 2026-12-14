"""--model and halting-mode options shared by the interpretability and probe scripts."""
import argparse
from pathlib import Path

import numpy as np
import pytest

from interpretability.analysis import (add_halting_arguments, halting_modes, mode_dir,
                                       predecessor_heads, records_from)
from sssp_data.probe_graphs import er_records_spec
from sssp_model.registry import available_models, load_model, model_slug, output_dir


def records():
    specs = er_records_spec(50, 8, 16, np.random.default_rng(0))
    return records_from([(a, w, s) for a, w, s, _ in specs])


def parse(*argv):
    parser = argparse.ArgumentParser()
    add_halting_arguments(parser)
    return parser.parse_args(list(argv))


def test_model_slug_and_output_dir():
    for spelling in ("run4591", "models/run4591", "models/run4591/best.pt"):
        assert model_slug(spelling) == "run4591"
        assert output_dir("outputs/x", spelling) == Path("outputs/x")     # default model: old place
    assert output_dir("outputs/x", "size_variants/base/seed0") == Path("outputs/x/size_variants_base_seed0")


def test_halting_modes():
    model = load_model("run4591", hooked=True)
    assert halting_modes(parse(), model) == [(f"budget{model.config.max_iter}",
                                              dict(max_steps=model.config.max_iter, converge=False, fp_thresh=0.1))]
    both = halting_modes(parse("--halting", "both"), model)
    assert [label for label, _ in both] == ["threshold", f"budget{model.config.max_iter}"]
    assert both[0][1]["converge"] and not both[1][1]["converge"]
    assert [label for label, _ in halting_modes(parse("--halting", "threshold"), model)] == ["threshold"]
    assert halting_modes(parse("--hard-cut", "16"), model) == [("budget16", dict(max_steps=16, converge=False, fp_thresh=0.1))]
    assert mode_dir(Path("o"), "threshold", both) == Path("o/threshold")
    assert mode_dir(Path("o"), "threshold", both[:1]) == Path("o")


def test_predecessor_heads(capsys):
    assert predecessor_heads(load_model("run4591", hooked=True), records(), "t") == [3]
    assert "WARNING" in capsys.readouterr().out          # head 1 sits at ~0.3: unclear band
    assert predecessor_heads(load_model("run4591", hooked=True), records(), "t", [1]) == [1]
    if "size_variants/base/seed0" in available_models():
        assert predecessor_heads(load_model("size_variants/base/seed0", hooked=True), records(), "t") == [3, 1]
    two_layer = [m for m in available_models() if load_model(m).config.num_layers > 1]
    if two_layer:
        with pytest.raises(SystemExit, match="1-layer models only"):
            predecessor_heads(load_model(two_layer[0], hooked=True), records(), "t")
