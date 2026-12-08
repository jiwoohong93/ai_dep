"""Source-relative selection, with the archived arithmetic as the default."""
from __future__ import annotations

from fractions import Fraction
import string

PUNCTUATION = string.punctuation + "，。！？；：（）【】"


def normalize(text):
    return " ".join(str(text or "").lower().translate(str.maketrans("", "", PUNCTUATION)).split())


def edit_distance(reference, hypothesis):
    """Levenshtein distance for any two sequences; O(min(n,m)) memory."""
    if len(hypothesis) > len(reference):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def word_error(reference, hypothesis):
    a, b = normalize(reference).split(), normalize(hypothesis).split()
    # Preserve the recovered selector's empty-reference convention. Corpus
    # evaluation separately counts every inserted word, including empty refs.
    if not a:
        return 0.0 if not b else 1.0
    return edit_distance(a, b) / len(a)


def _fraction(value):
    # Recover simple configured fractions such as the JSON float for 1/6.
    return Fraction(str(value)).limit_denominator(1_000_000_000)


def selection(front_text, source_text, candidate_text=None, pre=1/6, post=0.125,
              arithmetic="legacy_float"):
    """Return (generate, accept, source disagreement, candidate disagreement).

    The front prediction is the WER reference; no ground-truth text is used.
    legacy_float reproduces the archived comparisons. exact_counts applies the
    same thresholds to rational edit counts, resolving floating-point ties.
    """
    front = normalize(front_text).split()
    if not front:
        return False, False, None, None
    source_errors = edit_distance(front, normalize(source_text).split())
    candidate_errors = None if candidate_text is None else edit_distance(front, normalize(candidate_text).split())
    dx = source_errors / len(front)
    dy = None if candidate_errors is None else candidate_errors / len(front)
    if arithmetic == "legacy_float":
        generate = dx >= pre
        accept = bool(generate and dy is not None and dx - dy > post)
    elif arithmetic == "exact_counts":
        generate = Fraction(source_errors, len(front)) >= _fraction(pre)
        accept = bool(generate and candidate_errors is not None and
                      Fraction(source_errors - candidate_errors, len(front)) > _fraction(post))
    else:
        raise ValueError(f"Unknown decision arithmetic: {arithmetic}")
    return generate, accept, dx, dy
