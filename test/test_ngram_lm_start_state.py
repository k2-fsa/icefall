#!/usr/bin/env python3
import math

import pytest

kaldifst = pytest.importorskip("kaldifst")

from icefall.ngram_lm import NgramLm, NgramLmStateCost  # noqa: E402

# A unigram LM over the tokens 1, 2 and 3. It has a single state, so
# every arc leads back to state 0.
UNIGRAM_FST = """
0	0	1	1	1.61181
0	0	2	2	1.38155
0	0	3	3	2.7631
0	2.07233
"""


def test_arcs_to_state_zero_are_followed(tmp_path):
    filename = tmp_path / "1gram.fst.txt"
    filename.write_text(UNIGRAM_FST)
    lm = NgramLm(str(filename), backoff_id=4, is_binary=False)

    states, costs = lm.get_next_state_and_cost(state=0, label=1)
    assert states == [0]
    assert math.isclose(costs[0], 1.61181, rel_tol=1e-5)

    state_cost = NgramLmStateCost(lm).forward_one_step(1).forward_one_step(2)
    assert math.isclose(state_cost.lm_score, -(1.61181 + 1.38155), rel_tol=1e-5)


def test_binary_lm_starts_at_its_declared_state(tmp_path):
    # The same label has different costs at the start and after the first step.
    fst = kaldifst.compile(
        "1 0 1 1 0.25\n0 0 1 1 2.5\n0 0\n", keep_state_numbering=True
    )
    filename = str(tmp_path / "nonzero-start.fst")
    fst.write(filename)
    lm = NgramLm(filename, backoff_id=2, is_binary=True)

    initial = NgramLmStateCost(lm)
    assert initial.state_cost == {1: 0.0}
    first = initial.forward_one_step(1)
    assert first.state_cost == {0: 0.25}
    assert first.forward_one_step(1).lm_score == -2.75
