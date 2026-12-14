import pytest

from icefall.context_graph import ContextGraph


@pytest.mark.parametrize("query,expected", [("ab", 0), ("abx", 0), ("zabc", 10)])
def test_shared_prefix_scores_are_order_independent(query, expected):
    # The shared 'a' gets a bonus of 4, so 'abc' is worth 4 + 1 + 1.
    # An incomplete 'ab' must refund all 5 points on finalize or mismatch.
    contexts = [("abc", 1), ("ad", 4), ("zabc", 1)]
    for order in (contexts, contexts[::-1]):
        graph = ContextGraph(context_score=1)
        graph.build(
            token_ids=[list(map(ord, word)) for word, _ in order],
            scores=[score for _, score in order],
        )
        state = graph.root
        total = 0
        for token in query:
            score, state, _ = graph.forward_one_step(state, ord(token))
            total += score
        score, _ = graph.finalize(state)
        assert total + score == expected
