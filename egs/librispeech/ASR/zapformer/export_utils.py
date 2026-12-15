"""Preparation specific to torch.export; training modules stay unchanged."""

import copy

from torch import nn

from zapformer import AngularFreqBasis


def prepare_for_torch_export(model: nn.Module) -> nn.Module:
    """Return an eval copy with warmed angular bases registered as graph state.

    Call warmup_angular_freq_bases() before this function, using lengths that
    cover the export inputs.  Older non-strict exporters cannot capture plain
    tensor caches, especially when a basis module is shared across layers.
    Persistent buffers work across the supported exporters.  They belong only
    to this inference copy, never to the training model or its checkpoints.
    """
    model = copy.deepcopy(model).eval()
    for module in model.modules():
        if isinstance(module, AngularFreqBasis):
            cache = module._cached_basis
            if cache.numel() == 0:
                raise ValueError(
                    "Call warmup_angular_freq_bases() before preparing for torch.export"
                )
            del module._cached_basis
            module.register_buffer("_cached_basis", cache, persistent=True)
            module.register_buffer("freqs", module.freqs, persistent=True)
    return model
