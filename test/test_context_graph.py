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


@pytest.mark.parametrize("strict_mode", [True, False])
def test_shared_prefix_with_zero_total_score(strict_mode):
    # The shared first token now scores 4, cancelling the two -2 tokens.
    graph = ContextGraph(context_score=1)
    graph.build(token_ids=[[1, 4, 7], [1, 5]], scores=[-2, 4])
    state = graph.root
    total = 0
    for token in [1, 4, 7]:
        score, state, match = graph.forward_one_step(state, token, strict_mode)
        total += score
    assert match is graph.root.next[1].next[4].next[7]
    assert state is (match if strict_mode else graph.root)
    assert total + graph.finalize(state)[0] == 0
