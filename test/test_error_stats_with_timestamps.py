import io

import pytest

from icefall.utils import write_error_stats_with_timestamps


def test_start_and_end_time():
    results = [
        (
            "utt1",
            ["HELLO", "WORLD"],
            ["HELLO", "WORLD"],
            [(0.0, 0.5), (0.5, 1.0)],
            [(0.1, 0.7), (0.8, 1.4)],
        )
    ]
    wer, mean_delay, var_delay = write_error_stats_with_timestamps(
        io.StringIO(), "test", results, with_end_time=True
    )
    assert wer == 0
    assert mean_delay == pytest.approx((0.2, 0.3))
    assert var_delay == pytest.approx((0.01, 0.01))


def test_start_and_end_time_without_correct_words():
    results = [("utt1", ["HELLO"], ["YELLOW"], [(0.0, 0.5)], [(0.1, 0.7)])]
    wer, mean_delay, var_delay = write_error_stats_with_timestamps(
        io.StringIO(), "test", results, with_end_time=True
    )
    assert wer == 100
    assert mean_delay == (float("inf"), float("inf"))
    assert var_delay == (float("inf"), float("inf"))


def test_start_time_only():
    results = [("utt1", ["HELLO", "WORLD"], ["HELLO", "WORLD"], [0.0, 0.5], [0.1, 0.8])]
    wer, mean_delay, var_delay = write_error_stats_with_timestamps(
        io.StringIO(), "test", results
    )
    assert wer == 0
    assert mean_delay == pytest.approx(0.2)
    assert var_delay == pytest.approx(0.01)
