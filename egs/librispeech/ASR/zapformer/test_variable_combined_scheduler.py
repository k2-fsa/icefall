#!/usr/bin/env python3
#
# Usage:
#   cd egs/librispeech/ASR/zapformer
#   pytest -v test_variable_combined_scheduler.py

import pytest
import torch
from variable_combined_scheduler import LambdaLRScheduler

BATCHES_PER_EPOCH = 100


def _make_scheduler():
    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([param], lr=0.1)
    for group in optimizer.param_groups:
        group["base_physical_lr"] = 0.1
        group["base_logical_lr"] = 1.0e-03
        group["max_data_per_update"] = 1.0e09
    return LambdaLRScheduler(
        optimizer,
        logical_func=lambda progress: 1.0 - progress,
        physical_func=lambda progress: 1.0,
        batches_per_epoch=[BATCHES_PER_EPOCH] * 3,
    )


def _logical_lr(scheduler):
    return scheduler.optimizer.param_groups[0]["logical_lr"]


def _run(scheduler, epoch, num_batches, lrs):
    # Like train.py: set_epoch(), then enumerate(train_dl) counting from 0.
    scheduler.set_epoch(epoch)
    start = len([key for key in lrs if key[0] == epoch])
    for batch_idx in range(num_batches):
        scheduler.set_batch(batch_idx)
        lrs[(epoch, start + batch_idx)] = _logical_lr(scheduler)


def test_uninterrupted_progress():
    scheduler = _make_scheduler()
    lrs = {}
    for epoch in (1, 2, 3):
        _run(scheduler, epoch, BATCHES_PER_EPOCH, lrs)
    assert lrs[(2, 0)] == pytest.approx(1.0e-03 * (1 - 1 / 3), rel=1e-6)
    assert lrs[(3, 50)] == pytest.approx(1.0e-03 * (1 - 2.5 / 3), rel=0.02)


@pytest.mark.parametrize("stop_after", [1, 37, 50, 99])
def test_resume_in_the_middle_of_an_epoch(stop_after):
    reference = _make_scheduler()
    expected = {}
    for epoch in (1, 2, 3):
        _run(reference, epoch, BATCHES_PER_EPOCH, expected)

    # Train epoch 1 and the first `stop_after` batches of epoch 2, then save a
    # checkpoint (checkpoint-N.pt) ...
    scheduler = _make_scheduler()
    lrs = {}
    _run(scheduler, 1, BATCHES_PER_EPOCH, lrs)
    _run(scheduler, 2, stop_after, lrs)
    state = scheduler.state_dict()

    # ... and resume from it with --start-batch: train.py restarts at the saved
    # epoch, and the restored sampler yields the remaining batches of that epoch.
    resumed = _make_scheduler()
    resumed.load_state_dict(state)
    _run(resumed, 2, BATCHES_PER_EPOCH - stop_after, lrs)
    _run(resumed, 3, BATCHES_PER_EPOCH, lrs)

    assert resumed.adjust_factor == pytest.approx(reference.adjust_factor)
    for key, lr in expected.items():
        assert lrs[key] == pytest.approx(lr, rel=1e-6, abs=1e-12), key

    # A checkpoint saved in the resumed epoch can be resumed again.
    again = _make_scheduler()
    again.load_state_dict(resumed.state_dict())
    again.set_epoch(3)
    again.set_batch(0)
    assert again.batch == BATCHES_PER_EPOCH


def test_resume_from_end_of_epoch_checkpoint():
    reference = _make_scheduler()
    expected = {}
    for epoch in (1, 2):
        _run(reference, epoch, BATCHES_PER_EPOCH, expected)

    # epoch-1.pt, then --start-epoch 2
    scheduler = _make_scheduler()
    _run(scheduler, 1, BATCHES_PER_EPOCH, {})
    resumed = _make_scheduler()
    resumed.load_state_dict(scheduler.state_dict())
    lrs = {}
    _run(resumed, 2, BATCHES_PER_EPOCH, lrs)

    for key, lr in lrs.items():
        assert lr == pytest.approx(expected[key], rel=1e-6), key
