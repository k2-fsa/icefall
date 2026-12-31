#!/usr/bin/env python3
# Copyright      2026  Xiaomi Corp.
#
# See ../../LICENSE for clarification regarding multiple authors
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

import argparse
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from icefall.checkpoint import average_checkpoints, save_checkpoint
from icefall.lm_wrapper import LmScorer
from icefall.rnn_lm.model import RnnLmModel
from icefall.transformer_lm.model import TransformerLM
from icefall.utils import AttributeDict

ICEFALL_DIR = Path(__file__).resolve().parent.parent


def _make_params(
    exp_dir: Path,
    lm_epoch: int,
    lm_avg: int,
    vocab_size: int = 16,
) -> AttributeDict:
    return AttributeDict(
        {
            "lm_exp_dir": str(exp_dir),
            "lm_epoch": lm_epoch,
            "lm_avg": lm_avg,
            "lm_vocab_size": vocab_size,
            "rnn_lm_embedding_dim": 8,
            "rnn_lm_hidden_dim": 8,
            "rnn_lm_num_layers": 1,
            "rnn_lm_tie_weights": True,
            "transformer_lm_exp_dir": str(exp_dir),
            "transformer_lm_dim_feedforward": 16,
            "transformer_lm_encoder_dim": 8,
            "transformer_lm_embedding_dim": 8,
            "transformer_lm_nhead": 2,
            "transformer_lm_num_layers": 1,
            "transformer_lm_tie_weights": True,
        }
    )


def _build_model(lm_type: str, params: AttributeDict) -> torch.nn.Module:
    if lm_type == "rnn":
        return RnnLmModel(
            vocab_size=params.lm_vocab_size,
            embedding_dim=params.rnn_lm_embedding_dim,
            hidden_dim=params.rnn_lm_hidden_dim,
            num_layers=params.rnn_lm_num_layers,
            tie_weights=params.rnn_lm_tie_weights,
        )
    if lm_type == "transformer":
        return TransformerLM(
            vocab_size=params.lm_vocab_size,
            d_model=params.transformer_lm_encoder_dim,
            embedding_dim=params.transformer_lm_embedding_dim,
            dim_feedforward=params.transformer_lm_dim_feedforward,
            nhead=params.transformer_lm_nhead,
            num_layers=params.transformer_lm_num_layers,
            tie_weights=params.transformer_lm_tie_weights,
            params=params,
        )
    raise ValueError(f"Unsupported lm_type: {lm_type}")


def _save_epoch_checkpoints(
    exp_dir: Path,
    lm_type: str,
    params: AttributeDict,
    epoch_values: dict,
) -> dict:
    saved = {}
    for epoch, value in epoch_values.items():
        model = _build_model(lm_type, params)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(value)
        save_checkpoint(exp_dir / f"epoch-{epoch}.pt", model)
        saved[epoch] = model.state_dict()
    return saved


@pytest.mark.parametrize("lm_type", ["rnn", "transformer"])
def test_lm_scorer_averages_available_epochs_when_epoch_lt_avg_minus_1(
    tmp_path: Path, lm_type: str
):
    params = _make_params(tmp_path, lm_epoch=2, lm_avg=5)
    _save_epoch_checkpoints(tmp_path, lm_type, params, {0: 1.0, 1: 2.0, 2: 6.0})

    with patch(
        "icefall.lm_wrapper.average_checkpoints", wraps=average_checkpoints
    ) as mock_avg:
        scorer = LmScorer(lm_type=lm_type, params=params, device=torch.device("cpu"))

    expected_files = [f"{tmp_path}/epoch-{i}.pt" for i in (0, 1, 2)]
    mock_avg.assert_called_once()
    assert mock_avg.call_args.args[0] == expected_files

    expected_mean = (1.0 + 2.0 + 6.0) / 3.0
    for p in scorer.lm.parameters():
        assert torch.allclose(p, torch.full_like(p, expected_mean))


@pytest.mark.parametrize("lm_type", ["rnn", "transformer"])
def test_lm_scorer_averages_window_when_epoch_ge_avg_minus_1(
    tmp_path: Path, lm_type: str
):
    params = _make_params(tmp_path, lm_epoch=5, lm_avg=3)
    _save_epoch_checkpoints(
        tmp_path, lm_type, params, {2: 100.0, 3: 1.0, 4: 2.0, 5: 3.0}
    )

    with patch(
        "icefall.lm_wrapper.average_checkpoints", wraps=average_checkpoints
    ) as mock_avg:
        scorer = LmScorer(lm_type=lm_type, params=params, device=torch.device("cpu"))

    expected_files = [f"{tmp_path}/epoch-{i}.pt" for i in (3, 4, 5)]
    mock_avg.assert_called_once()
    assert mock_avg.call_args.args[0] == expected_files

    expected_mean = (1.0 + 2.0 + 3.0) / 3.0
    for p in scorer.lm.parameters():
        assert torch.allclose(p, torch.full_like(p, expected_mean))


@pytest.mark.parametrize("lm_type", ["rnn", "transformer"])
def test_lm_scorer_averages_single_epoch_zero(tmp_path: Path, lm_type: str):
    params = _make_params(tmp_path, lm_epoch=0, lm_avg=3)
    _save_epoch_checkpoints(tmp_path, lm_type, params, {0: 4.0})

    with patch(
        "icefall.lm_wrapper.average_checkpoints", wraps=average_checkpoints
    ) as mock_avg:
        scorer = LmScorer(lm_type=lm_type, params=params, device=torch.device("cpu"))

    mock_avg.assert_called_once()
    assert mock_avg.call_args.args[0] == [f"{tmp_path}/epoch-0.pt"]
    for p in scorer.lm.parameters():
        assert torch.allclose(p, torch.full_like(p, 4.0))


@pytest.mark.parametrize("lm_type", ["rnn", "transformer"])
def test_lm_scorer_score_token(tmp_path: Path, lm_type: str):
    params = _make_params(tmp_path, lm_epoch=0, lm_avg=1, vocab_size=16)
    torch.manual_seed(0)
    model = _build_model(lm_type, params)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    save_checkpoint(tmp_path / "epoch-0.pt", model)

    scorer = LmScorer(lm_type=lm_type, params=params, device=torch.device("cpu"))
    scorer.eval()

    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    x_lens = torch.tensor([3, 3], dtype=torch.int64)

    with torch.no_grad():
        if lm_type == "rnn":
            step_lens = torch.ones(x.size(0), dtype=torch.int64)
            state = None
            for t in range(x.size(1)):
                score, state = scorer.score_token(x[:, t : t + 1], step_lens, state)
            emb = scorer.lm.input_embedding(x)
            rnn_out, expected_state = scorer.lm.rnn(emb)
            logits = scorer.lm.output_linear(rnn_out)
            first_score = logits[:, 0].log_softmax(-1)
            expected_score = logits[:, -1].log_softmax(-1)
            assert isinstance(state, tuple) and len(state) == 2
            assert not torch.allclose(score, first_score, atol=1e-5)
            assert torch.allclose(score, expected_score, atol=1e-5)
            assert torch.allclose(state[0], expected_state[0], atol=1e-5)
            assert torch.allclose(state[1], expected_state[1], atol=1e-5)
        else:
            score, state = scorer.score_token(x, x_lens)
            logits = scorer.lm.forward(x, x, x_lens, return_logits=True)
            first_score = logits[:, 0, :].log_softmax(-1)
            expected_score = logits[torch.arange(2), x_lens - 1, :].log_softmax(-1)
            assert state is None
            assert not torch.allclose(score, first_score, atol=1e-5)
            assert torch.allclose(score, expected_score, atol=1e-5)

    assert score.shape == (2, 16)
    assert torch.allclose(score.exp().sum(dim=-1), torch.ones(2), atol=1e-5)


def test_add_arguments_does_not_conflict_with_caller_lm_type():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lm-type",
        type=str,
        default="rnn",
        choices=["rnn", "transformer"],
    )
    LmScorer.add_arguments(parser)
    args = parser.parse_args(["--lm-type", "transformer"])
    assert args.lm_type == "transformer"


@pytest.mark.parametrize("lm_type", ["rnn", "transformer"])
def test_main_entrypoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    lm_type: str,
):
    vocab_size = 300
    params = _make_params(tmp_path, lm_epoch=1, lm_avg=3, vocab_size=vocab_size)
    _save_epoch_checkpoints(tmp_path, lm_type, params, {0: 0.1, 1: 0.3})

    lm_wrapper_path = ICEFALL_DIR / "icefall" / "lm_wrapper.py"
    argv = [
        str(lm_wrapper_path),
        "--lm-type",
        lm_type,
        "--lm-exp-dir",
        str(tmp_path),
        "--lm-epoch",
        "1",
        "--lm-avg",
        "3",
        "--lm-vocab-size",
        str(vocab_size),
        "--rnn-lm-embedding-dim",
        "8",
        "--rnn-lm-hidden-dim",
        "8",
        "--rnn-lm-num-layers",
        "1",
        "--transformer-lm-dim-feedforward",
        "16",
        "--transformer-lm-encoder-dim",
        "8",
        "--transformer-lm-embedding-dim",
        "8",
        "--transformer-lm-nhead",
        "2",
        "--transformer-lm-num-layers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    calls = []
    model_cls = RnnLmModel if lm_type == "rnn" else TransformerLM
    orig_score_token = model_cls.score_token

    def _recording_score_token(self, x, x_lens, state=None):
        score, next_state = orig_score_token(self, x, x_lens, state)
        calls.append((x.detach().clone(), x_lens.detach().clone(), state, next_state))
        return score, next_state

    monkeypatch.setattr(model_cls, "score_token", _recording_score_token)

    runpy.run_path(str(lm_wrapper_path), run_name="__main__")

    captured = capsys.readouterr()
    assert f"torch.Size([2, {vocab_size}])" in captured.out
    expected_tokens = torch.tensor(
        [[1, 4, 19, 256, 77], [1, 4, 19, 256, 77]], dtype=torch.int64
    )
    if lm_type == "rnn":
        assert len(calls) == 5
        prev_state = None
        for t, (step_x, step_lens, in_state, out_state) in enumerate(calls):
            assert torch.equal(step_x, expected_tokens[:, t : t + 1])
            assert torch.equal(step_lens, torch.tensor([1, 1], dtype=torch.int64))
            assert in_state is prev_state
            prev_state = out_state
    else:
        assert len(calls) == 1
        full_x, full_lens, in_state, out_state = calls[0]
        assert torch.equal(full_x, expected_tokens)
        assert torch.equal(full_lens, torch.tensor([5, 5], dtype=torch.int64))
        assert in_state is None
        assert out_state is None
