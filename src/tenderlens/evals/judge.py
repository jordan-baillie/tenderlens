"""LLM judge: pairs up answers that say the same thing in different words, and how far to trust it.

The exact rules in `score.py` run first. Only their leftovers, in fields that hold wording, reach the
judge. It never sees which list is the label, and it can't change numbers, dates or amounts.

```
work labels (wording) --+
outputs ----------------+--> leftovers --> judge --> data/runs/{id}/judge.json --> score: "with the judge"
                                            |
                                            +--> judge-check: you decide ~100 blind --> kappa
```

The wording is private, so the judge runs where the work labels are. `judge.json` holds item positions only.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import Field

from tenderlens.evals.errors import EvalError
from tenderlens.evals.score import FieldScore, norm
from tenderlens.extract.client import Client, Request, cost_usd
from tenderlens.golden.labels import PublicLabel, WorkLabel, to_public
from tenderlens.schema.extraction import Extraction
from tenderlens.schema.tenders_au import Strict

PROMPT_VERSION = "judge-v1"
JUDGE_FILE = "judge.json"
CHECK_FILE = "judge-check.json"
EFFORT = "medium"
_CHARS_PER_TOKEN, _EXPECTED_OUTPUT_TOKENS = 3.0, 1_500  # for the estimate only

Item = tuple[int, str]  # position in its list, wording
Matches = dict[tuple[str, str], list[tuple[int, int]]]  # (tender, field) -> (label item, output item)


@dataclass(frozen=True)
class Case:
    """Leftovers of one field. `label` and `output` are the two lists the judge compares."""

    tender_id: str
    field: str
    label: tuple[Item, ...]
    output: tuple[Item, ...]


_TEXT_FIELDS = ("title", "agency")
_LISTS: dict[str, str | None] = {  # field -> attribute holding the wording; None if items are plain strings
    "conditions_for_participation": "text",
    "mandatory_requirements": "text",
    "evaluation_criteria": "criterion",
    "insurance_requirements": "type",
    "sme_or_indigenous_provisions": None,
    "standards_referenced": None,
    "licences_and_training": None,
}


def _plain(value: Any) -> Any:
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def _rows(field: str, value: Any) -> list[Any]:
    items = _plain(value)
    return list(items["items"] if field == "licences_and_training" else items)


def cases(
    tender_id: str, wording: Mapping[str, Any], output: Extraction, scores: Mapping[str, FieldScore]
) -> list[Case]:
    """What the judge should look at. `wording` is the work label's value for each field."""
    found: list[Case] = []
    for name in _TEXT_FIELDS:
        s, gold, answer = scores[name], wording.get(name), getattr(output.fields, name).value
        if s.in_scope and not s.correct and gold and answer:
            found.append(Case(tender_id, name, ((0, gold),), ((0, answer),)))
    for name, attr in _LISTS.items():
        s = scores[name]
        if not (s.in_scope and s.unmatched_gold and s.unmatched_pred):
            continue
        rows = (
            [_plain(r) for r in _rows(name, wording[name])],
            [_plain(r) for r in _rows(name, getattr(output.fields, name).value)],
        )
        # Insurance is only comparable at the same amount, so each amount is its own case.
        groups: dict[Any, tuple[list[Item], list[Item]]] = defaultdict(lambda: ([], []))
        for side, left in enumerate((s.unmatched_gold, s.unmatched_pred)):
            for i in left:
                row = rows[side][i]
                key = None
                if name == "insurance_requirements":
                    amount = row.get("amount")
                    key = (None if amount is None else float(amount), row.get("currency", "AUD"))
                groups[key][side].append((i, row[attr] if attr else row))
        found += [Case(tender_id, name, tuple(a), tuple(b)) for a, b in groups.values() if a and b]
    return found


# --- asking --------------------------------------------------------------------------------------

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}


def _system() -> str:
    return (resources.files("tenderlens.evals") / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")


def request_for(case: Case, model: str) -> Request:
    lists = {
        side: [{"number": k, "text": text} for k, (_, text) in enumerate(items, start=1)]
        for side, items in (("A", case.label), ("B", case.output))
    }
    user = f"Field: {case.field.replace('_', ' ')}\n\n{json.dumps(lists, ensure_ascii=False, indent=1)}"
    return Request(model, PROMPT_VERSION, _system(), user, _SCHEMA, EFFORT, max_tokens=16_000)


def estimate_usd(todo: Sequence[Case], model: str) -> float | None:
    total = 0.0
    for case in todo:
        r = request_for(case, model)
        usd = cost_usd(model, int((len(r.system) + len(r.user)) / _CHARS_PER_TOKEN), _EXPECTED_OUTPUT_TOKENS)
        if usd is None:
            return None
        total += usd
    return total


def _parse(case: Case, text: str) -> list[tuple[int, int]]:
    """Item positions. Raises ValueError on anything but numbers from the two lists; repeats are dropped."""
    pairs: list[tuple[int, int]] = []
    for m in json.loads(text)["matches"]:
        a, b = m["a"], m["b"]
        if not (1 <= a <= len(case.label) and 1 <= b <= len(case.output)):
            raise ValueError(f"match ({a}, {b}) isn't in the lists")
        g, p = case.label[a - 1][0], case.output[b - 1][0]
        if all(g != i and p != j for i, j in pairs):
            pairs.append((g, p))
    return pairs


def judge(client: Client, todo: Sequence[Case], model: str, workers: int = 4) -> Matches:
    """Every case judged, or an EvalError: a silent gap would count as "no match"."""

    def one(case: Case) -> list[tuple[int, int]] | str:
        where = f"{case.tender_id} {case.field}"
        try:
            reply = client.call(request_for(case, model), tender_id=case.tender_id, step=f"judge-{case.field}").reply
            if not reply.ok:
                return f"{where}: judge stopped with {reply.stop_reason!r}"
            return _parse(case, reply.text)
        except (ValueError, KeyError, TypeError) as e:
            return f"{where}: bad judge reply ({e})"
        except Exception as e:  # an API error: finish the others so they are cached
            return f"{where}: {type(e).__name__}: {e}"

    matches: Matches = defaultdict(list)
    problems = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case, result in zip(todo, pool.map(one, todo), strict=True):
            if isinstance(result, str):
                problems.append(result)
            else:
                matches[case.tender_id, case.field] += result
    if problems:
        raise EvalError(
            "\n".join([*problems, "Nothing saved. Good replies are cached, so a re-run only repeats these."])
        )
    return dict(matches)


class JudgeFile(Strict):
    model: str
    prompt_version: str
    stamps: dict[str, str] = Field(description="tender -> sha256 of the label and output that were judged")
    matches: dict[str, dict[str, list[tuple[int, int]]]] = Field(description="tender -> field -> item positions")


def judge_file(model: str, stamps: dict[str, str], matches: Matches) -> JudgeFile:
    nested: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for (tender_id, field), pairs in matches.items():
        nested.setdefault(tender_id, {})[field] = pairs
    return JudgeFile(model=model, prompt_version=PROMPT_VERSION, stamps=stamps, matches=nested)


def read_wording(path: Path, public: PublicLabel) -> dict[str, Any]:
    """The work label's values, after checking they are the ones behind the public label."""
    if not path.exists():
        raise EvalError(f"{public.tender_id}: no work label at {path}; the judge needs the private wording")
    label = WorkLabel.model_validate_json(path.read_bytes())
    try:
        same = to_public(label, public.prefill).fields == public.fields
    except ValueError:
        same = False
    if not same:
        raise EvalError(f"{path} doesn't match the exported label: export it again, or get the current work label")
    return {n: f["value"] for n, f in label.fields.model_dump(mode="json").items()}


# --- agreement with a person ---------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """One yes or no: does this output item say the same thing as this label item?"""

    tender_id: str
    field: str
    label: str
    output: str
    same: bool  # what the judge said

    @property
    def id(self) -> str:
        return hashlib.sha256(json.dumps([self.tender_id, self.field, self.label, self.output]).encode()).hexdigest()


def sample_decisions(todo: Sequence[Case], matches: Matches, n: int, seed: int) -> list[Decision]:
    """Up to n decisions: half that the judge matched, half its nearest misses, topped up from the other half.

    Unrelated items are an easy "no" and would inflate agreement, so each unmatched label item is
    paired with the most similar output item the judge also left unmatched.
    """
    same, different = [], []
    for c in todo:
        pairs = matches.get((c.tender_id, c.field), [])
        used_g, used_p = {g for g, _ in pairs}, {p for _, p in pairs}
        spare = [text for p, text in c.output if p not in used_p]
        output = dict(c.output)
        for g, text in c.label:
            if g in used_g:
                hit = next((p for i, p in pairs if i == g and p in output), None)
                if hit is not None:
                    same.append(Decision(c.tender_id, c.field, text, output[hit], True))
            elif spare:
                near = max(spare, key=lambda t: SequenceMatcher(None, norm(text), norm(t), autojunk=False).ratio())
                different.append(Decision(c.tender_id, c.field, text, near, False))
    rng = random.Random(seed)
    rng.shuffle(same)
    rng.shuffle(different)
    take = min(len(same), max(n // 2, n - len(different)))
    chosen = same[:take] + different[: n - take]
    rng.shuffle(chosen)
    return chosen


def cohens_kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """None when it isn't defined: no decisions, or both always gave the same single answer."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    a_yes, b_yes = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    return None if expected == 1 else (observed - expected) / (1 - expected)


class Answer(Strict):
    id: str
    tender_id: str
    judge: bool
    person: bool


class CheckFile(Strict):
    judge_sha256: str = Field(description="the judge.json these answers check")
    answers: list[Answer]


@dataclass(frozen=True)
class Agreement:
    decisions: int
    agreed: int
    kappa: float | None
    kappa_low: float | None  # 95% bootstrap over documents
    kappa_high: float | None
    said_same: dict[str, int]  # checked, agreed
    said_different: dict[str, int]


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def agreement_from(check: Path, judge_path: Path, seed: int, resamples: int) -> Agreement | None:
    """None if nobody has checked this judge.json yet."""
    if not check.exists():
        return None
    file = CheckFile.model_validate_json(check.read_bytes())
    if file.judge_sha256 != _file_sha(judge_path) or not file.answers:
        return None
    by_doc: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for a in file.answers:
        by_doc[a.tender_id].append((a.judge, a.person))
    docs, rng = list(by_doc.values()), random.Random(seed)
    draws = []
    if len(docs) > 1:
        for _ in range(resamples):
            k = cohens_kappa([p for d in rng.choices(docs, k=len(docs)) for p in d])
            if k is not None:
                draws.append(k)
    draws.sort()

    def side(verdict: bool) -> dict[str, int]:
        of = [a for a in file.answers if a.judge is verdict]
        return {"checked": len(of), "agreed": sum(a.person is verdict for a in of)}

    return Agreement(
        decisions=len(file.answers),
        agreed=sum(a.judge is a.person for a in file.answers),
        kappa=cohens_kappa([p for d in docs for p in d]),
        kappa_low=draws[int(0.025 * (len(draws) - 1))] if draws else None,
        kappa_high=draws[int(0.975 * (len(draws) - 1))] if draws else None,
        said_same=side(True),
        said_different=side(False),
    )


def check_by_hand(sample: Sequence[Decision], check: Path, judge_path: Path) -> int:
    """Ask about each decision without showing the judge's answer. Saves as it goes. Returns how many are left."""
    before = CheckFile.model_validate_json(check.read_bytes()).answers if check.exists() else []
    person = {a.id: a.person for a in before}
    sha = _file_sha(judge_path)

    def save() -> None:
        answers = [
            Answer(id=d.id, tender_id=d.tender_id, judge=d.same, person=person[d.id]) for d in sample if d.id in person
        ]
        check.write_text(
            CheckFile(judge_sha256=sha, answers=answers).model_dump_json(indent=1) + "\n", encoding="utf-8"
        )

    save()
    todo = [d for d in sample if d.id not in person]
    for k, d in enumerate(todo, start=1):
        print(
            f"\n{k} of {len(todo)}  {d.tender_id}, {d.field.replace('_', ' ')}\n\n  1. {d.label}\n\n  2. {d.output}\n"
        )
        while (typed := input("Do these say the same thing? [y/n, q to stop] ").strip().lower()) not in ("y", "n", "q"):
            print("Type y, n or q.")
        if typed == "q":
            return len(todo) - k + 1
        person[d.id] = typed == "y"
        save()
    return 0
