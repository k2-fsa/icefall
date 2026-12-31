#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.
#
# See ../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

k2 = pytest.importorskip("k2")

from icefall.profiler import (  # noqa: E402
    FlopsProfiler,
    _add_flops_compute,
    _batch_norm_flops_compute,
    _mul_flops_compute,
    _upsample_flops_compute,
    get_model_profile,
    module_flop_count,
)


def _snapshot_patched_targets():
    targets = {}
    for name in (
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "relu",
        "prelu",
        "elu",
        "leaky_relu",
        "relu6",
        "gelu",
        "batch_norm",
        "layer_norm",
        "instance_norm",
        "group_norm",
        "avg_pool1d",
        "avg_pool2d",
        "avg_pool3d",
        "max_pool1d",
        "max_pool2d",
        "max_pool3d",
        "adaptive_avg_pool1d",
        "adaptive_avg_pool2d",
        "adaptive_avg_pool3d",
        "adaptive_max_pool1d",
        "adaptive_max_pool2d",
        "adaptive_max_pool3d",
        "upsample",
        "interpolate",
        "softmax",
        "sigmoid",
        "embedding",
    ):
        targets[(F, name)] = getattr(F, name)
    if hasattr(F, "silu"):
        targets[(F, "silu")] = F.silu

    for name in (
        "swoosh_l",
        "swoosh_r",
        "swoosh_l_forward",
        "swoosh_r_forward",
    ):
        targets[(k2, name)] = getattr(k2, name)

    for name in (
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "mul",
        "add",
        "sum",
        "einsum",
        "baddbmm",
        "tanh",
        "sigmoid",
    ):
        targets[(torch, name)] = getattr(torch, name)

    for name in (
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "mul",
        "add",
        "sum",
        "softmax",
        "sigmoid",
    ):
        targets[(torch.Tensor, name)] = getattr(torch.Tensor, name)

    return targets


def _assert_targets_restored(snapshot):
    for (owner, name), orig in snapshot.items():
        assert getattr(owner, name) is orig, f"{owner.__name__}.{name} was not restored"


def test_batch_norm_flops_compute_returns_int():
    x = torch.randn(2, 3, 4)
    weight = torch.ones(3)

    train_affine = _batch_norm_flops_compute(
        x, None, None, weight=weight, training=True
    )
    assert type(train_affine) is int
    assert train_affine == x.numel() * 5

    train_no_affine = _batch_norm_flops_compute(
        x, None, None, weight=None, training=True
    )
    assert type(train_no_affine) is int
    assert train_no_affine == x.numel() * 4

    eval_affine = _batch_norm_flops_compute(
        x, torch.zeros(3), torch.ones(3), weight=weight, training=False
    )
    assert type(eval_affine) is int
    assert eval_affine == x.numel() * 2

    eval_no_affine = _batch_norm_flops_compute(
        x, torch.zeros(3), torch.ones(3), weight=None, training=False
    )
    assert type(eval_no_affine) is int
    assert eval_no_affine == x.numel()

    model = nn.BatchNorm1d(3)
    model.train()
    prof = FlopsProfiler(model)
    prof.start_profile()
    try:
        _ = model(x)
        flops = prof.get_total_flops()
    finally:
        prof.end_profile()
    assert type(flops) is int
    assert flops == x.numel() * 5


def test_upsample_flops_compute_size_returns_int():
    x = torch.randn(1, 2, 2, 2)
    flops_tuple = _upsample_flops_compute(x, size=(4, 5))
    assert type(flops_tuple) is int
    assert flops_tuple == 40

    flops_list = _upsample_flops_compute(x, size=[4, 5])
    assert type(flops_list) is int
    assert flops_list == 40

    flops_int = _upsample_flops_compute(torch.randn(1, 2, 2), size=8)
    assert type(flops_int) is int
    assert flops_int == 16

    # Tuple size, scalar size, and equivalent scale_factor must all match.
    x_2d = torch.randn(2, 3, 2, 2)
    assert _upsample_flops_compute(x_2d, size=(4, 4)) == 96
    assert _upsample_flops_compute(x_2d, size=4) == 96
    assert _upsample_flops_compute(x_2d, scale_factor=2) == 96

    # 1D and 3D spatial shapes.
    x_1d = torch.randn(2, 3, 4)
    assert _upsample_flops_compute(x_1d, size=8) == 48
    assert _upsample_flops_compute(x_1d, size=(8,)) == 48

    x_3d = torch.randn(2, 3, 2, 2, 2)
    assert _upsample_flops_compute(x_3d, size=4) == 384
    assert _upsample_flops_compute(x_3d, size=(4, 4, 4)) == 384

    class _InterpSize(nn.Module):
        def forward(self, inp):
            return F.interpolate(inp, size=(4, 5))

    flops, _ = get_model_profile(_InterpSize(), args=(x,), as_string=False)
    assert type(flops) is int
    assert flops == F.interpolate(x, size=(4, 5)).numel() == 40


def test_upsample_flops_compute_scale_factor():
    # Scalar scale_factor on 4D tensor must use spatial dims (ndim - 2 = 2),
    # not batch size len(x).
    x_b1 = torch.randn(1, 1, 2, 2)
    flops_b1 = _upsample_flops_compute(x_b1, scale_factor=2)
    assert type(flops_b1) is int
    assert flops_b1 == 16

    x_b4 = torch.randn(4, 1, 2, 2)
    flops_b4 = _upsample_flops_compute(x_b4, scale_factor=2)
    assert type(flops_b4) is int
    assert flops_b4 == 64

    # Tuple scale_factor must work when batch size != spatial dims.
    flops_tuple = _upsample_flops_compute(x_b1, scale_factor=(2, 3))
    assert type(flops_tuple) is int
    assert flops_tuple == 24

    flops_list = _upsample_flops_compute(x_b1, scale_factor=[2, 3])
    assert type(flops_list) is int
    assert flops_list == 24

    # Each scaled spatial dim is truncated to int individually before multiplying,
    # matching PyTorch's ATen upsample output-size calculation.
    x_frac = torch.randn(1, 1, 4, 4)
    assert _upsample_flops_compute(x_frac, scale_factor=(1.5, 1.5)) == 36
    assert type(_upsample_flops_compute(x_frac, scale_factor=(1.5, 1.5))) is int
    assert _upsample_flops_compute(x_frac, scale_factor=1.5) == 36
    assert type(_upsample_flops_compute(x_frac, scale_factor=1.5)) is int

    x_trunc = torch.randn(1, 1, 3, 3)
    assert _upsample_flops_compute(x_trunc, scale_factor=1.1) == 9
    assert _upsample_flops_compute(x_trunc, scale_factor=(1.5, 1.5)) == 16
    assert (
        _upsample_flops_compute(x_trunc, scale_factor=1.1)
        == F.interpolate(x_trunc, scale_factor=1.1).numel()
    )
    assert (
        _upsample_flops_compute(x_trunc, scale_factor=(1.5, 1.5))
        == F.interpolate(x_trunc, scale_factor=(1.5, 1.5)).numel()
    )

    x_rect = torch.randn(1, 1, 3, 4)
    assert (
        _upsample_flops_compute(x_rect, scale_factor=(1.5, 1.2))
        == F.interpolate(x_rect, scale_factor=(1.5, 1.2)).numel()
        == 16
    )

    # 1D and 3D spatial shapes (integer and non-integer scaling).
    x_1d = torch.randn(2, 3, 4)
    assert _upsample_flops_compute(x_1d, scale_factor=2) == 48
    assert _upsample_flops_compute(x_1d, scale_factor=1.5) == 36

    x_3d_big = torch.randn(2, 3, 4, 4, 4)
    assert _upsample_flops_compute(x_3d_big, scale_factor=2) == 3072

    x_3d = torch.randn(2, 3, 2, 2, 2)
    assert (
        _upsample_flops_compute(x_3d, scale_factor=(1.5, 2.0, 1.5))
        == F.interpolate(x_3d, scale_factor=(1.5, 2.0, 1.5)).numel()
        == 216
    )

    class _InterpScale(nn.Module):
        def __init__(self, scale_factor):
            super().__init__()
            self.scale_factor = scale_factor

        def forward(self, inp):
            return F.interpolate(inp, scale_factor=self.scale_factor)

    flops_scalar, _ = get_model_profile(_InterpScale(2), args=(x_b4,), as_string=False)
    assert flops_scalar == F.interpolate(x_b4, scale_factor=2).numel()

    flops_pair, _ = get_model_profile(
        _InterpScale((2, 3)), args=(x_b1,), as_string=False
    )
    assert flops_pair == F.interpolate(x_b1, scale_factor=(2, 3)).numel()


def test_mul_and_add_flops_compute_no_stdout(capsys):
    a = torch.randn(2, 3)
    b = torch.randn(2, 3)

    assert _mul_flops_compute(a, b) == 6
    assert _add_flops_compute(a, b) == 6

    class _AddMulModel(nn.Module):
        def forward(self, x, y):
            return torch.add(torch.mul(x, y), y)

    flops, _ = get_model_profile(_AddMulModel(), args=(a, b), as_string=False)
    assert flops == 12

    captured = capsys.readouterr()
    assert captured.out == ""


def test_patch_and_reload_restores_all_functions():
    snapshot = _snapshot_patched_targets()
    model = nn.Linear(4, 2)
    x = torch.zeros(1, 4)

    flops, params = get_model_profile(model, args=(x,), as_string=False)
    assert flops == 16
    assert params == 10

    _assert_targets_restored(snapshot)
    assert torch.bmm is not torch.matmul
    with pytest.raises(RuntimeError):
        torch.bmm(torch.zeros(2, 2), torch.zeros(2, 2))


def test_get_model_profile_restores_on_exception():
    snapshot = _snapshot_patched_targets()

    class _FailingChild(nn.Module):
        def forward(self, x):
            _ = torch.tanh(F.relu(x))
            raise RuntimeError("boom")

    class _FailingParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = _FailingChild()

        def forward(self, x):
            return self.child(x)

    model = _FailingParent()
    with pytest.raises(RuntimeError, match="boom"):
        get_model_profile(model, args=(torch.zeros(2, 3),), as_string=False)

    _assert_targets_restored(snapshot)
    assert module_flop_count == []
    assert torch.bmm is not torch.matmul
    for module in model.modules():
        for attr in (
            "__flops__",
            "__params__",
            "__pre_hook_handle__",
            "__post_hook_handle__",
            "__flops_handle__",
        ):
            assert not hasattr(module, attr)

    # Subsequent profiling runs cleanly after the exception.
    flops, params = get_model_profile(
        nn.Linear(4, 2), args=(torch.zeros(1, 4),), as_string=False
    )
    assert flops == 16
    assert params == 10
    _assert_targets_restored(snapshot)
