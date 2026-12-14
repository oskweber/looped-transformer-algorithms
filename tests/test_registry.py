"""Model names: every models/<name>/best.pt loads by name, plain or hooked."""

import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_data import collate_padded, generate_examples  # noqa: E402
from sssp_model import GraphFPRM, HookedGraphFPRM, available_models, load_model  # noqa: E402
from sssp_model.registry import MODELS_DIR, model_path  # noqa: E402


def test_every_model_has_a_name():
    names = available_models()
    assert "run4591" in names and "experiments/train8-48_20epochs_seed2" in names
    assert len(names) == len(list(MODELS_DIR.rglob("best.pt")))


def test_no_generic_or_duplicate_models():
    assert not (MODELS_DIR / "fprm_sssp").exists()
    seen = {}
    for name in available_models():
        state = torch.load(model_path(name), map_location="cpu", weights_only=True)["model"]
        digest = hashlib.sha256(b"".join(state[k].numpy().tobytes() for k in sorted(state))).hexdigest()
        assert digest not in seen, f"{name} has the same weights as {seen.get(digest)}"
        seen[digest] = name


def test_name_folder_and_file_give_the_same_model():
    path = MODELS_DIR / "run4591" / "best.pt"
    assert model_path("run4591") == model_path(path.parent) == model_path(path) == path


def test_unknown_name_lists_the_available_ones():
    with pytest.raises(FileNotFoundError, match="run4591"):
        load_model("fprm_sssp")


@pytest.mark.parametrize("name", ["run4591", "experiments/train8-48_20epochs_seed2"])
def test_hooked_and_plain_compute_the_same(name):
    plain, hooked = load_model(name), load_model(name, hooked=True)
    assert type(plain) is GraphFPRM and isinstance(hooked, HookedGraphFPRM)
    assert not plain.training and not hooked.training
    batch = collate_padded(generate_examples(4, 8, 12, [0.2], seed=3))
    with torch.no_grad():
        a, b = plain(batch, max_steps=8), hooked(batch, max_steps=8)
    assert torch.equal(a["logits"], b["logits"]) and torch.equal(a["steps"], b["steps"])
    assert torch.equal(HookedGraphFPRM.from_checkpoint(name)(batch, max_steps=8)["logits"], a["logits"])
