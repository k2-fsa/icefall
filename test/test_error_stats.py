from io import StringIO

from icefall.utils import write_error_stats


def get_details(sclite_mode):
    f = StringIO()
    results = [("utt", ["A", "B"], ["C", "D", "A"])]
    write_error_stats(f, "test", results, enable_log=False, sclite_mode=sclite_mode)
    lines = f.getvalue().splitlines()
    return lines[1], lines[lines.index("PER-UTT DETAILS: corr or (ref->hyp)  ") + 1]


def test_per_utt_details():
    errors, details = get_details(sclite_mode=False)
    assert errors.startswith("Errors: 1 insertions, 0 deletions, 2 substitutions")
    assert details == "utt:\t(A B->C D A)"


def test_per_utt_details_sclite_mode():
    # sclite aligns the two A's instead of substituting both reference words,
    # and the per-utterance details have to show that same alignment
    errors, details = get_details(sclite_mode=True)
    assert errors.startswith("Errors: 2 insertions, 1 deletions, 0 substitutions")
    assert details == "utt:\t(*->C D) A (B->*)"
