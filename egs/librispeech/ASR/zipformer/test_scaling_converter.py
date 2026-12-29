#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.
#
# See ../../../../LICENSE for clarification regarding multiple authors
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

import io
import logging
import sys

import pytest
import torch
import torch.nn as nn
from scaling import (
    Balancer,
    ChunkCausalDepthwiseConv1d,
    Dropout3,
    ScaleGrad,
    SwooshL,
    SwooshLOnnx,
    SwooshR,
    SwooshROnnx,
    Whiten,
)
from scaling_converter import (
    NonStreamingChunkCausalDepthwiseConv1d,
    _get_torch_jit_script,
    convert_scaled_to_non_scaled,
)
from zipformer import CompactRelPositionalEncoding, SimpleDownsample

from icefall.utils import get_onnx_export_kwargs


class _DummyZipformerBlock(nn.Module):
    def __init__(self, channels: int = 8, kernel_size: int = 5):
        super().__init__()
        self.balancer = Balancer(channels, channel_dim=-1)
        self.dropout = Dropout3(0.0, shared_dim=1)
        self.scale_grad = ScaleGrad(0.5)
        self.whiten = Whiten(
            num_groups=1,
            whitening_limit=5.0,
            prob=(0.025, 0.25),
            grad_scale=0.01,
        )
        self.swoosh_l = SwooshL()
        self.swoosh_r = SwooshR()
        self.conv = ChunkCausalDepthwiseConv1d(channels, kernel_size=kernel_size)
        with torch.no_grad():
            torch.nn.init.normal_(self.conv.chunkwise_conv_scale, std=0.2)
        self.pos = CompactRelPositionalEncoding(channels, dropout_rate=0.0, max_len=64)
        self.downsample = SimpleDownsample(
            channels, downsample=2, dropout=0.0, causal=True
        )


def _assert_non_streaming_equivalence(
    orig: _DummyZipformerBlock, converted: _DummyZipformerBlock
) -> None:
    torch.manual_seed(0)
    with torch.no_grad():
        x_act = torch.randn(2, 10, 8)
        torch.testing.assert_close(
            converted.swoosh_l(x_act), orig.swoosh_l(x_act), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            converted.swoosh_r(x_act), orig.swoosh_r(x_act), atol=1e-5, rtol=1e-5
        )

        # Verify both seq_len < kernel_size and seq_len >= kernel_size branches.
        for seq_len in (3, 5, 12):
            x_conv = torch.randn(2, 8, seq_len)
            torch.testing.assert_close(
                converted.conv(x_conv),
                orig.conv(x_conv, chunk_size=-1),
                atol=1e-5,
                rtol=1e-5,
            )

        # Verify odd and even sequence lengths for positional encoding & downsampling.
        for seq_len in (3, 10, 17):
            x_seq = torch.randn(seq_len, 2, 8)
            torch.testing.assert_close(
                converted.pos(x_seq), orig.pos(x_seq), atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                converted.downsample(x_seq),
                orig.downsample(x_seq),
                atol=1e-5,
                rtol=1e-5,
            )


def test_convert_non_streaming_onnx_default():
    model = _DummyZipformerBlock().eval()
    converted = convert_scaled_to_non_scaled(model, inplace=False, is_onnx=True)

    # Original model must remain untouched when inplace=False.
    assert isinstance(model.balancer, Balancer)
    assert isinstance(model.swoosh_l, SwooshL)
    assert isinstance(model.conv, ChunkCausalDepthwiseConv1d)

    for attr in ("balancer", "dropout", "scale_grad", "whiten"):
        assert isinstance(getattr(converted, attr), nn.Identity)
    assert isinstance(converted.swoosh_l, SwooshLOnnx)
    assert isinstance(converted.swoosh_r, SwooshROnnx)

    # When TorchScript scripting is present (directly on torch.jit or via
    # torch.jit._script on PyTorch 2.16), the dynamic modules are scripted.
    if _get_torch_jit_script() is not None:
        assert isinstance(converted.conv, torch.jit.ScriptModule)
        assert isinstance(converted.pos, torch.jit.ScriptModule)
        assert isinstance(converted.downsample, torch.jit.ScriptModule)
    else:
        assert isinstance(converted.conv, NonStreamingChunkCausalDepthwiseConv1d)
        assert isinstance(converted.pos, CompactRelPositionalEncoding)
        assert isinstance(converted.downsample, SimpleDownsample)

    _assert_non_streaming_equivalence(model, converted)


def test_convert_prefers_public_torch_jit_script(monkeypatch):
    model = _DummyZipformerBlock().eval()
    called = []

    def _fake_script(module):
        called.append(type(module).__name__)
        return module

    monkeypatch.setattr(torch.jit, "script", _fake_script, raising=False)
    converted = convert_scaled_to_non_scaled(model, inplace=False, is_onnx=True)

    assert called == [
        "NonStreamingChunkCausalDepthwiseConv1d",
        "CompactRelPositionalEncoding",
        "SimpleDownsample",
    ]
    _assert_non_streaming_equivalence(model, converted)


def test_convert_non_streaming_onnx_when_jit_script_missing(monkeypatch, caplog):
    model = _DummyZipformerBlock().eval()
    if hasattr(torch.jit, "script"):
        monkeypatch.delattr(torch.jit, "script")
    monkeypatch.delattr(torch.jit, "_script", raising=False)
    monkeypatch.setitem(sys.modules, "torch.jit._script", None)

    with caplog.at_level(logging.WARNING):
        converted = convert_scaled_to_non_scaled(model, inplace=False, is_onnx=True)

    for attr in ("balancer", "dropout", "scale_grad", "whiten"):
        assert isinstance(getattr(converted, attr), nn.Identity)
    assert isinstance(converted.swoosh_l, SwooshLOnnx)
    assert isinstance(converted.swoosh_r, SwooshROnnx)
    assert isinstance(converted.conv, NonStreamingChunkCausalDepthwiseConv1d)
    assert isinstance(converted.pos, CompactRelPositionalEncoding)
    assert isinstance(converted.downsample, SimpleDownsample)
    assert any("torch.jit.script" in rec.message for rec in caplog.records)

    _assert_non_streaming_equivalence(model, converted)


def test_convert_non_streaming_onnx_when_jit_script_raises(monkeypatch, caplog):
    model = _DummyZipformerBlock().eval()

    def _broken_script(_module):
        raise RuntimeError("torch.jit.script is unavailable")

    monkeypatch.setattr(torch.jit, "script", _broken_script, raising=False)

    with caplog.at_level(logging.WARNING):
        converted = convert_scaled_to_non_scaled(model, inplace=False, is_onnx=True)

    assert isinstance(converted.swoosh_l, SwooshLOnnx)
    assert isinstance(converted.swoosh_r, SwooshROnnx)
    assert isinstance(converted.conv, NonStreamingChunkCausalDepthwiseConv1d)
    assert isinstance(converted.pos, CompactRelPositionalEncoding)
    assert isinstance(converted.downsample, SimpleDownsample)
    assert any("torch.jit.script" in rec.message for rec in caplog.records)

    _assert_non_streaming_equivalence(model, converted)


def test_convert_streaming_onnx_preserves_streaming_modules(monkeypatch):
    model = _DummyZipformerBlock().eval()

    def _forbidden_script(_module):
        raise AssertionError("streaming ONNX conversion must not call torch.jit.script")

    monkeypatch.setattr(torch.jit, "script", _forbidden_script, raising=False)

    converted = convert_scaled_to_non_scaled(
        model, inplace=False, is_onnx=True, is_streaming=True
    )

    for attr in ("balancer", "dropout", "scale_grad", "whiten"):
        assert isinstance(getattr(converted, attr), nn.Identity)
    assert isinstance(converted.swoosh_l, SwooshLOnnx)
    assert isinstance(converted.swoosh_r, SwooshROnnx)
    assert isinstance(converted.conv, ChunkCausalDepthwiseConv1d)
    assert isinstance(converted.pos, CompactRelPositionalEncoding)
    assert isinstance(converted.downsample, SimpleDownsample)

    torch.manual_seed(1)
    with torch.no_grad():
        x_chunk = torch.randn(2, 8, 6)
        cache = torch.randn(2, 8, model.conv.kernel_size // 2)
        out_conv, new_cache = converted.conv.streaming_forward(x_chunk, cache)
        out_ref, ref_cache = model.conv.streaming_forward(x_chunk, cache)
        torch.testing.assert_close(out_conv, out_ref)
        torch.testing.assert_close(new_cache, ref_cache)


def test_convert_non_onnx_preserves_activations_and_conv():
    model = _DummyZipformerBlock().eval()
    converted = convert_scaled_to_non_scaled(model, inplace=True, is_onnx=False)

    assert converted is model
    for attr in ("balancer", "dropout", "scale_grad", "whiten"):
        assert isinstance(getattr(converted, attr), nn.Identity)
    assert isinstance(converted.swoosh_l, SwooshL)
    assert isinstance(converted.swoosh_r, SwooshR)
    assert isinstance(converted.conv, ChunkCausalDepthwiseConv1d)
    assert isinstance(converted.pos, CompactRelPositionalEncoding)
    assert isinstance(converted.downsample, SimpleDownsample)


def test_convert_non_streaming_onnx_export_dynamic_shapes():
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    trace_fn = getattr(torch.jit, "trace", None)
    if trace_fn is None:
        try:
            from torch.jit._trace import trace as trace_fn
        except ImportError:
            pytest.skip("torch.jit.trace is unavailable")

    class _ExportableSubgraph(nn.Module):
        def __init__(self, block: _DummyZipformerBlock):
            super().__init__()
            self.block = block

        def forward(self, x: torch.Tensor):
            # x: (T, B, C)
            y = self.block.swoosh_l(x)
            y = self.block.swoosh_r(y)
            y = self.block.conv(y.permute(1, 2, 0)).permute(2, 0, 1)
            pos = self.block.pos(y)
            ds = self.block.downsample(y)
            return ds, pos

    ref = _ExportableSubgraph(_DummyZipformerBlock().eval()).eval()
    converted = convert_scaled_to_non_scaled(ref, inplace=False, is_onnx=True).eval()

    dummy = torch.randn(10, 2, 8)
    traced = trace_fn(converted, (dummy,))
    buf = io.BytesIO()
    torch.onnx.export(
        traced,
        (dummy,),
        buf,
        opset_version=14,
        input_names=["x"],
        output_names=["ds", "pos"],
        dynamic_axes={
            "x": {0: "T", 1: "B"},
            "ds": {0: "T_out", 1: "B"},
            "pos": {1: "P"},
        },
        **get_onnx_export_kwargs(),
    )

    session = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    for seq_len in (3, 10, 17):
        x = torch.randn(seq_len, 1, 8)
        with torch.no_grad():
            ds_ref, pos_ref = ref(x)
        ds_ort, pos_ort = session.run(None, {"x": x.numpy()})
        torch.testing.assert_close(
            torch.from_numpy(ds_ort), ds_ref, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            torch.from_numpy(pos_ort), pos_ref, atol=1e-4, rtol=1e-4
        )
