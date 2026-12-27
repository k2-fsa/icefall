#!/usr/bin/env python3
import sys
from unittest.mock import Mock

import jit_pretrained_streaming as streaming
import pytest
import torch
from kaldifeat import num_frames


@pytest.mark.parametrize(
    "chunk_size, samples, starts",
    [
        (64, 0, []),
        (64, 100 * 160, [0]),
        (64, 230 * 160, [0, 128]),
        (64, 256 * 160, [0, 128]),
        (16, 32 * 160 + 79, [0]),
        (16, 32 * 160 + 80, [0, 32]),
        (8, 32 * 160, [0, 16]),
    ],
)
def test_streaming_tail(monkeypatch, chunk_size, samples, starts):
    # Count frames with the recipe's own options. Use frame indices as features
    # so that we can check the stride and right context without a checkpoint.
    fbank = streaming.create_streaming_feature_extractor(16000)
    opts = fbank.opts.frame_opts
    seen = 0

    def accept_waveform(sampling_rate, waveform):
        nonlocal seen
        seen += waveform.numel()
        stream.num_frames_ready = num_frames(seen, opts, flush=False)

    def input_finished():
        stream.num_frames_ready = num_frames(seen, opts)

    stream = Mock(opts=fbank.opts, accept_waveform=accept_waveform)
    stream.input_finished = input_finished
    stream.get_frame = lambda i: torch.tensor([[i]])
    model = Mock()
    model.encoder.chunk_size = chunk_size
    model.encoder.pad_length = 13
    model.encoder.return_value = (torch.empty(1, 1, 1), None, None)
    model.decoder.context_size = 2

    monkeypatch.setattr(sys, "argv", ["test", "--nn-model-filename", "model", "file"])
    monkeypatch.setattr(streaming.torch.jit, "load", lambda _: model)
    monkeypatch.setattr(streaming.k2.SymbolTable, "from_file", lambda _: {})
    monkeypatch.setattr(
        streaming, "create_streaming_feature_extractor", lambda _: stream
    )
    monkeypatch.setattr(streaming, "greedy_search", lambda *a, **kw: ([], None))
    monkeypatch.setattr(
        streaming, "read_sound_files", lambda **kw: [torch.empty(samples)]
    )
    streaming.main()

    assert model.encoder.call_count == len(starts)
    width = chunk_size * 2 + model.encoder.pad_length
    for call, start in zip(model.encoder.call_args_list, starts):
        assert call.kwargs["features"].flatten().tolist() == list(
            range(start, start + width)
        )
        assert call.kwargs["feature_lengths"].tolist() == [width]
