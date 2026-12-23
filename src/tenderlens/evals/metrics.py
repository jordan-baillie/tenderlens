"""Metrics over documents, each with a 95% confidence interval (04-eval-plan.md, "Metrics").

Every metric is a ratio: sum over documents of a numerator over sum of a denominator. The bootstrap
resamples whole documents, because a document's 22 fields rise and fall together.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from tenderlens.evals.score import LIST_FIELDS, SCALAR_FIELDS, TIERS, FieldScore
from tenderlens.golden.labels import FIELD_NAMES

DocScores = Mapping[str, FieldScore]  # field name -> score
Pair = tuple[float, float]  # one document's numerator and denominator
_Z95 = 1.959964


@dataclass(frozen=True)
class Estimate:
    value: float | None
    low: float | None
    high: float | None
    n: int  # things measured, e.g. fields
    documents: int  # documents they came from: this is the sample size behind the interval
    method: str  # bootstrap, wilson or none


def _wilson(p: float, n: int) -> tuple[float, float]:
    z2 = _Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # exact at the ends, where rounding would otherwise leave 0.9999...
    return (0.0 if p == 0 else max(0.0, centre - half), 1.0 if p == 1 else min(1.0, centre + half))


def estimate(pairs: Iterable[Pair], seed: int, resamples: int) -> Estimate:
    """Ratio of sums with a percentile bootstrap interval over documents.

    If every document scores the same (10 out of 10 right), resampling can't vary and the interval
    would have zero width, which overclaims. Those cases use a Wilson interval on the document count.
    """
    kept = [(a, b) for a, b in pairs if b > 0]
    if not kept:
        return Estimate(None, None, None, 0, 0, "none")
    k, n = len(kept), int(sum(b for _, b in kept))
    value = sum(a for a, _ in kept) / sum(b for _, b in kept)
    if len({a / b for a, b in kept}) == 1:
        low, high = _wilson(value, k)
        return Estimate(value, low, high, n, k, "wilson")
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(kept, k=k)
        draws.append(sum(a for a, _ in sample) / sum(b for _, b in sample))
    draws.sort()
    low = draws[int(0.025 * (resamples - 1))]
    high = draws[math.ceil(0.975 * (resamples - 1))]
    return Estimate(value, low, high, n, k, "bootstrap")


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, so p95 of a small set is a latency that really happened."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


@dataclass(frozen=True)
class Summary:
    overall: dict[str, Estimate]
    tiers: dict[str, dict[str, Estimate]]  # notice / sometimes / documents
    fields: dict[str, dict[str, Estimate]]
    requirement_kinds: dict[str, Estimate]  # mandatory_requirements, mean F1 per kind
    out_of_scope: dict[str, int]  # field -> documents where the answer was only on the notice
    ambiguous_labels: int
    errors: int  # fields where the model gave no usable answer


# metric -> what one field of one document adds: (numerator, denominator)
_Rule = Callable[[str, FieldScore], Pair]


def _share(of: Callable[[str, FieldScore], bool], hit: Callable[[FieldScore], bool]) -> _Rule:
    return lambda n, s: (float(hit(s)), 1.0) if of(n, s) else (0.0, 0.0)


_ACCURACY = _share(lambda n, s: n in SCALAR_FIELDS, lambda s: s.correct)
_PRESENT = _share(lambda n, s: n in SCALAR_FIELDS and not s.gold_absent, lambda s: s.correct)
_NOT_FOUND = _share(lambda n, s: s.gold_absent, lambda s: s.correct)
_VERIFIED = _share(lambda n, s: s.answered, lambda s: s.verified)
_UNVERIFIED_CORRECT = _share(lambda n, s: s.answered and s.correct, lambda s: not s.verified)
_CHECK = _share(lambda n, s: TIERS[n] == "notice" and s.check != "n/a", lambda s: s.check == "pass")


def _F1(n: str, s: FieldScore) -> Pair:
    return (0.0, 0.0) if s.f1 is None else (s.f1, 1.0)


_OVERALL: dict[str, _Rule] = {
    "field_accuracy": _ACCURACY,  # single-value fields, absent ones included
    "field_accuracy_when_present": _PRESENT,
    "list_f1": _F1,  # mean over the list fields the label has items for
    "not_found_accuracy": _NOT_FOUND,
    "quote_verification": _VERIFIED,
    "unverified_correct": _UNVERIFIED_CORRECT,
    "check_agreement": _CHECK,
}


def summarise(scores: Mapping[str, DocScores], seed: int, resamples: int) -> Summary:
    docs = [{n: s for n, s in d.items() if s.in_scope} for d in scores.values()]

    def over(rule: _Rule, names: Iterable[str]) -> Estimate:
        wanted = set(names)
        pairs = []
        for d in docs:
            got = [rule(n, s) for n, s in d.items() if n in wanted]
            pairs.append((sum(a for a, _ in got), sum(b for _, b in got)))
        return estimate(pairs, seed, resamples)

    fields: dict[str, dict[str, Estimate]] = {}
    for n in FIELD_NAMES:
        fields[n] = {"f1": over(_F1, [n])} if n in LIST_FIELDS else {"accuracy": over(_ACCURACY, [n])}
        if n in LIST_FIELDS:
            fields[n]["precision"] = over(lambda _, s: (s.precision, 1.0) if s.precision is not None else (0, 0), [n])
            fields[n]["recall"] = over(lambda _, s: (s.recall, 1.0) if s.recall is not None else (0, 0), [n])
        fields[n]["not_found_accuracy"] = over(_NOT_FOUND, [n])
        fields[n]["quote_verification"] = over(_VERIFIED, [n])

    kinds = sorted({k for d in docs for s in d.values() for k in s.by_kind})

    def of_kind(kind: str) -> _Rule:
        return lambda _, s: (s.by_kind[kind], 1.0) if kind in s.by_kind else (0.0, 0.0)

    every = [(n, s) for d in scores.values() for n, s in d.items()]
    return Summary(
        overall={m: over(rule, FIELD_NAMES) for m, rule in _OVERALL.items()},
        tiers={
            t: {
                m: over(_OVERALL[m], [n for n in FIELD_NAMES if TIERS[n] == t])
                for m in ("field_accuracy", "list_f1", "not_found_accuracy", "quote_verification")
            }
            for t in ("notice", "sometimes", "documents")
        },
        fields=fields,
        requirement_kinds={k: over(of_kind(k), ["mandatory_requirements"]) for k in kinds},
        out_of_scope={n: c for n in FIELD_NAMES if (c := sum(m == n and not s.in_scope for m, s in every))},
        ambiguous_labels=sum(s.gold_ambiguous for _, s in every),
        errors=sum(s.error for _, s in every),
    )
