"""Verify portable inference export without including private training arguments."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_weights import export_weights  # noqa: E402
from sssp_data import collate_padded, generate_examples  # noqa: E402
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402


def checkpoint(tmp_path, epoch=7, best_epoch=7):
    config = FPRMConfig(dim=16, pair_dim=8, num_heads=2, num_layers=1, max_iter=4, n_backwards=2)
    model = GraphFPRM(config).eval()
    path = tmp_path / "best.pt"
    torch.save(dict(model=model.state_dict(), config=asdict(config), epoch=epoch,
                    optimizer={"state": "omitted"}, scheduler={"state": "omitted"},
                    rng_state=torch.get_rng_state(), args={"private_argument": "/private/path"},
                    best_validation=dict(epoch=best_epoch, graph_acc=.95, pred_acc=.99),
                    validation=dict(graph_acc=.95, pred_acc=.99)), path)
    return path, model


def test_export_preserves_predictions_and_omits_training_state(tmp_path):
    path, original = checkpoint(tmp_path)
    out = tmp_path / "export"
    metadata = export_weights(path, out, run_id="4591", expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    package = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    assert set(package) == {"format_version", "model", "config", "epoch", "metadata"}
    assert "private_argument" not in json.dumps(package["metadata"])
    assert metadata["training_run"] == "4591" and metadata["epoch"] == 7
    assert metadata["weights_sha256"] == hashlib.sha256((out / "best.pt").read_bytes()).hexdigest()
    assert json.loads((out / "metadata.json").read_text()) == metadata
    restored = GraphFPRM(FPRMConfig(**package["config"])).eval()
    restored.load_state_dict(package["model"])
    batch = collate_padded(generate_examples(3, 3, 6, [0.3], seed=4))
    with torch.no_grad():
        torch.testing.assert_close(original(batch)["logits"], restored(batch)["logits"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="already exists"):
        export_weights(path, out)


def test_wrong_source_hash_rejects_export(tmp_path):
    path, _ = checkpoint(tmp_path)
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        export_weights(path, out, expected_sha256="0" * 64)
    assert not out.exists()


def test_last_epoch_mislabeled_as_best_is_rejected(tmp_path):
    path, _ = checkpoint(tmp_path, epoch=10, best_epoch=7)
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="recorded best epoch"):
        export_weights(path, out)
    assert not out.exists()
