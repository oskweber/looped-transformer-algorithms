"""Looped relational model for the batches produced by sssp_data."""

from .fprm import FPRMConfig, GraphFPRM
from .loss import predecessor_loss
from .hooked import HookedGraphFPRM
from .registry import available_models, load_model
