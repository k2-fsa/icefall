#!/usr/bin/env python3
# Copyright      2026  (authors: Chaitanya Deshpande)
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

"""
Check that the ARPA LM written by icefall/shared/make_kn_lm.py is a proper
probability distribution, i.e., sum_w P(w | h) == 1 for every history h.
"""

import subprocess
import sys
from pathlib import Path

MAKE_KN_LM = Path(__file__).resolve().parents[1] / "icefall/shared/make_kn_lm.py"


def load_arpa(filename):
    probs, bows = {}, {}
    order = None
    with open(filename, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("\\") and line.endswith("-grams:"):
                order = int(line[1 : line.index("-")])
                continue
            if order is None or not line.strip() or line.startswith("\\"):
                continue
            fields = line.split("\t")
            ngram = tuple(fields[1].split())
            probs[ngram] = float(fields[0])
            if len(fields) > 2:
                bows[ngram] = float(fields[2])
    return probs, bows


def log10_prob(probs, bows, hist, word):
    if hist + (word,) in probs:
        return probs[hist + (word,)]
    return bows.get(hist, 0.0) + log10_prob(probs, bows, hist[1:], word)


def check_normalized(tmp_path, corpus, order):
    text = tmp_path / "corpus.txt"
    text.write_text("\n".join(corpus) + "\n")
    arpa = tmp_path / f"lm{order}.arpa"
    subprocess.run(
        [
            sys.executable,
            str(MAKE_KN_LM),
            "-ngram-order",
            str(order),
            "-text",
            str(text),
            "-lm",
            str(arpa),
        ],
        check=True,
    )
    probs, bows = load_arpa(arpa)
    vocab = [ng[0] for ng in probs if len(ng) == 1 and ng[0] != "<s>"]
    hists = {ng[:-1] for ng in probs}
    for hist in hists:
        total = sum(10 ** log10_prob(probs, bows, hist, w) for w in vocab)
        assert abs(total - 1.0) < 1e-4, (order, hist, total)


def test_history_followed_by_every_word(tmp_path):
    # "a" is followed by every word of the vocabulary (a, b, c and </s>),
    # so nothing is left to back off to.  The discounted mass of "a"'s
    # bigrams must still be given back so that P(. | a) sums to 1.
    corpus = ["a a", "a b", "a c", "b c", "c b", "b a c", "c a b", "a a b c"]
    for order in (2, 3):
        check_normalized(tmp_path, corpus, order)


def test_random_corpus(tmp_path):
    import random

    rng = random.Random(1)
    words = [f"w{i}" for i in range(12)]
    corpus = [
        " ".join(rng.choices(words, weights=range(1, 13), k=rng.randint(1, 8)))
        for _ in range(300)
    ]
    for order in (2, 3, 4):
        check_normalized(tmp_path, corpus, order)
