"""Named models: every models/<name>/best.pt is the model called <name>.

The name is the folder path under models/, e.g. "run4591", "size_variants/deep/seed2"
or "experiments/train8-48_20epochs_seed2". There is no separate list of names, so
exporting a new model to models/<name>/ registers it. See models/README.md.

    from sssp_model import available_models, load_model
    model = load_model("run4591")                     # GraphFPRM, eval mode
    model = load_model("run4591", hooked=True)        # HookedGraphFPRM, same weights

Hooked and plain models compute the same thing; the hooked one only adds hook points.
"""

from pathlib import Path

import torch

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def available_models():
    """Sorted names of all models under models/."""
    return sorted(str(path.parent.relative_to(MODELS_DIR)) for path in MODELS_DIR.rglob("best.pt"))


def model_path(name_or_path):
    """Path of a model's best.pt, from its name, its folder or a file path.

    An existing file is used as given (e.g. a training checkpoint); otherwise the
    argument is read as a name or folder under models/.
    """
    given = Path(name_or_path)
    if given.is_file():
        return given
    if (given / "best.pt").is_file():
        return given / "best.pt"
    named = MODELS_DIR / given / "best.pt"
    if named.is_file():
        return named
    raise FileNotFoundError(f"No model {str(name_or_path)!r}. Available: {', '.join(available_models())}")


def load_checkpoint(name_or_path, device="cpu", hooked=False, full_checkpoint=False, model_class=None):
    """(model, package): the model in eval mode and the loaded file (epoch, config, ...).

    hooked=True returns a HookedGraphFPRM (needed for caching and interventions).
    full_checkpoint=True is needed for raw training checkpoints (best.pt / last.pt
    of a run), which require weights_only=False: trusted files only.
    model_class overrides the class (a GraphFPRM subclass).
    """
    from .fprm import FPRMConfig, GraphFPRM
    from .hooked import HookedGraphFPRM

    cls = model_class or (HookedGraphFPRM if hooked else GraphFPRM)
    package = torch.load(model_path(name_or_path), map_location="cpu", weights_only=not full_checkpoint)
    model = cls(FPRMConfig(**package["config"]))
    model.load_state_dict(package["model"], strict=True)
    return model.to(device).eval(), package


def load_model(name_or_path, device="cpu", hooked=False, full_checkpoint=False, model_class=None):
    """Load a model by name or path, in eval mode; see load_checkpoint for the options."""
    return load_checkpoint(name_or_path, device, hooked, full_checkpoint, model_class)[0]
