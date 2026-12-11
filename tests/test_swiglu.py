"""SwiGLU scope, parameter budget, gradients and checkpoint compatibility."""

from dataclasses import asdict

import pytest
import torch
from torch import nn

from sssp_data import collate_padded, generate_examples
from sssp_model import FPRMConfig, GraphFPRM, predecessor_loss
from sssp_model.fprm import SwiGLUFeedForward


def test_swiglu_changes_only_feedforwards_and_retains_hidden_widths():
    config = FPRMConfig(dim=32, pair_dim=8, num_heads=4, num_layers=2)
    relu = GraphFPRM(config)
    swiglu = GraphFPRM(FPRMConfig(**dict(asdict(config), ff_activation="swiglu")))
    assert sum(p.numel() for p in relu.parameters()) == 24529
    assert sum(p.numel() for p in swiglu.parameters()) == 29041
    for layer in swiglu.layers:
        assert isinstance(layer.node_ff, SwiGLUFeedForward)
        assert isinstance(layer.pair_ff, SwiGLUFeedForward)
        assert layer.node_ff.gate.out_features == 64
        assert layer.pair_ff.gate.out_features == 16
        assert isinstance(layer.pair_msg[1], nn.ReLU)
    assert isinstance(swiglu.decoder[1], nn.ReLU)
    unchanged = lambda model: {k: v.shape for k, v in model.state_dict().items()
                               if '.node_ff.' not in k and '.pair_ff.' not in k}
    assert unchanged(relu) == unchanged(swiglu)


def test_swiglu_gradients_and_checkpoint_roundtrip():
    torch.manual_seed(2)
    config = FPRMConfig(dim=16, pair_dim=8, num_heads=4, num_layers=2,
                       max_iter=2, n_backwards=1, ff_activation="swiglu")
    model = GraphFPRM(config)
    batch = collate_padded(generate_examples(2, 4, 6, [0.4], seed=12))
    output = model(batch, early_stop=False)
    loss = predecessor_loss(output['logits'], batch)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        if '.gate.' in name:
            assert parameter.grad.abs().sum() > 0, name
    restored = GraphFPRM(FPRMConfig(**asdict(config)))
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(output['logits'], restored(batch, early_stop=False)['logits'])


def test_legacy_checkpoint_defaults_to_relu():
    config = asdict(FPRMConfig(dim=32, pair_dim=8, num_heads=4, num_layers=2))
    model = GraphFPRM(FPRMConfig(**config))
    del config['ff_activation']
    legacy = GraphFPRM(FPRMConfig(**config))
    legacy.load_state_dict(model.state_dict(), strict=True)
    assert isinstance(legacy.layers[0].node_ff[1], nn.ReLU)
    with pytest.raises(ValueError, match='ff_activation'):
        FPRMConfig(ff_activation='unknown')
