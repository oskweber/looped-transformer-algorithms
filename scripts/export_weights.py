"""Export a trusted best checkpoint as a compact, weights_only-loadable model.

Example:
    python scripts/export_weights.py --checkpoint checkpoints/cluster_4591/best.pt \
        --out models/run4591 --run-id 4591

The folder under models/ is the model's name (see sssp_model/registry.py), so --out
is required: choose an explicit name, e.g. experiments/train8-48_20epochs_seed2.

The exported best.pt contains model weights, configuration, epoch and evaluation
metadata. Optimizer, scheduler, RNG state and command-line arguments are omitted.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sssp_model import FPRMConfig, GraphFPRM  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_weights(checkpoint_path, out, run_id=None, expected_sha256=None):
    checkpoint_path, out = Path(checkpoint_path), Path(out)
    if out.exists():
        raise ValueError(f"{out} already exists; choose a new export directory")
    if checkpoint_path.name != "best.pt":
        raise ValueError("Use the validation-selected best.pt checkpoint")
    source_hash = sha256(checkpoint_path)
    if expected_sha256 is not None and source_hash != expected_sha256.lower():
        raise ValueError("Source checkpoint SHA256 mismatch; verify the checkpoint before exporting")

    # Full training checkpoints contain Python objects; load trusted files only.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = FPRMConfig(**checkpoint["config"])
    model = GraphFPRM(config).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    epoch = int(checkpoint["epoch"])
    selected = checkpoint.get("best_validation")
    if selected is not None and selected["epoch"] != epoch:
        raise ValueError("Checkpoint epoch differs from its recorded best epoch; export best.pt rather than last.pt")
    weights = {name: value.detach().cpu().contiguous().clone() for name, value in model.state_dict().items()}
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Checkpoint contains nonfinite weights")
    metadata = dict(training_run=str(run_id) if run_id is not None else None,
                    epoch=epoch, parameters=sum(value.numel() for value in model.parameters()),
                    source_checkpoint_sha256=source_hash,
                    validation=checkpoint.get("validation"), best_validation=selected,
                    purpose="Inference/evaluation artifact; retain the original training checkpoint for resume.")
    # Keep only JSON primitives so the package can be loaded with weights_only=True.
    metadata = json.loads(json.dumps(metadata, allow_nan=False))
    artifact = dict(format_version=1, model=weights, config=asdict(config), epoch=epoch, metadata=metadata)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fprm-export-", dir=out.parent) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        path = stage / "best.pt"
        torch.save(artifact, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        restored = GraphFPRM(FPRMConfig(**loaded["config"])).eval()
        restored.load_state_dict(loaded["model"], strict=True)
        for name, value in restored.state_dict().items():
            if not torch.equal(value, weights[name]):
                raise ValueError(f"Export round-trip changed weights: {name}")
        model_card = dict(metadata, config=asdict(config), weights_file="best.pt",
                          weights_sha256=sha256(path), weights_bytes=path.stat().st_size,
                          load_with="torch.load(path, map_location='cpu', weights_only=True)")
        (stage / "metadata.json").write_text(json.dumps(model_card, indent=2, allow_nan=False) + "\n")
        if out.exists():
            raise ValueError(f"{out} was created during export; refusing to replace it")
        stage.rename(out)
    return model_card


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted validation-selected best.pt")
    parser.add_argument("--out", type=Path, required=True,
                        help="new folder, e.g. models/experiments/<name>; its path under models/ is the model name")
    parser.add_argument("--run-id", help="training run identifier, e.g. 4591")
    parser.add_argument("--expected-sha256", help="optional hash of the original training checkpoint")
    args = parser.parse_args()
    try:
        metadata = export_weights(args.checkpoint, args.out, args.run_id, args.expected_sha256)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Weights were not exported: {error}\n")
    print(f"Exported {metadata['parameters']:,} parameters from epoch {metadata['epoch']}.")
    print(f"Weights: {(args.out / 'best.pt').resolve()} ({metadata['weights_bytes'] / 1024:.1f} KiB)")
    print(f"Metadata: {(args.out / 'metadata.json').resolve()}")
    print(f"SHA256: {metadata['weights_sha256']}")


if __name__ == "__main__":
    main()
