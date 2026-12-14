"""The current code must reproduce the outputs recorded before the branches were merged.

See capture.py for what is recorded and how. Integers (predictions, step counts)
must match exactly; floats within rtol 1e-5 / atol 1e-7, so the check survives
another machine or torch version. Models whose weights are not in this checkout
are skipped. To accept an intended change in behaviour, re-record with capture.py
and say so in the commit message.
"""

import json
import math
from pathlib import Path

import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture  # noqa: E402

REFERENCE = json.loads((Path(__file__).parent / "reference_outputs.json").read_text())
MODELS = capture.find_models(capture.ROOT)


def assert_close(actual, expected, where="output"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), f"{where}: keys differ"
        for key in expected:
            assert_close(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), f"{where}: length differs"
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_close(a, e, f"{where}[{i}]")
    elif isinstance(expected, bool) or isinstance(expected, int) or expected is None or isinstance(expected, str):
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
    else:
        if math.isnan(expected):
            assert math.isnan(actual), f"{where}: {actual} is not nan"
        else:
            assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), f"{where}: {actual} != {expected}"


def model_path(digest):
    if digest not in MODELS:
        pytest.skip(f"model {digest[:12]} ({REFERENCE['models'][digest]['paths'][0]}) not in this checkout")
    return MODELS[digest][0]


@pytest.mark.parametrize("digest", sorted(REFERENCE["models"]), ids=lambda d: d[:12])
def test_model_outputs(digest):
    expected = REFERENCE["models"][digest]
    model = capture.load(model_path(digest))
    assert_close(capture.model_outputs(model), expected["outputs"], "outputs")


@pytest.mark.parametrize("digest", sorted(REFERENCE["models"]), ids=lambda d: d[:12])
def test_train_evaluate(digest):
    model = capture.load(model_path(digest))
    assert_close(capture.train_evaluate(model), REFERENCE["models"][digest]["train_evaluate"], "train_evaluate")


def test_training_run():
    assert_close(capture.training_run(), REFERENCE["training"], "training")


def run_4591():
    path = capture.model_by_prefix(MODELS, capture.RUN_4591)
    if path is None:
        pytest.skip("run 4591 not in this checkout")
    return capture.hooked(path)


def test_probes():
    if not (capture.ROOT / "probes/linear.py").exists():
        pytest.skip("probes/ not in this checkout")
    assert_close(capture.probes(run_4591()), REFERENCE["probes"], "probes")


def test_patching():
    if not (capture.ROOT / "interpretability/patching.py").exists():
        pytest.skip("interpretability/patching.py not in this checkout")
    assert_close(capture.patching(run_4591()), REFERENCE["patching"], "patching")


def test_attention():
    if not (capture.ROOT / "interpretability/analysis.py").exists():
        pytest.skip("interpretability/analysis.py not in this checkout")
    assert_close(capture.attention(run_4591()), REFERENCE["attention"], "attention")
