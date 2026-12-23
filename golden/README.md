# Golden set

30 AusTender tenders (20 dev, 10 test), labelled against schema `tenders-au` v0.3.0. Labels are
**model-assisted**: a model suggests every field with quotes, and a person accepts, fixes or rejects
each one (decision 2026-12-23). Every public label records which model helped and what the person did
with each field. Rules are in
the labelling guide (`03-labelling-guide.md` in the project knowledge). **Never tune prompts on test.**

## Two files per tender

AusTender ToU cl. 5.4 bans reproducing tender text, so the quotes you record never enter the repo.
Requirement, evaluation criteria and SME provision wording is near-verbatim tender text, so it stays
private too: the public label has a sha256 of each item's normalised text (whitespace collapsed,
case folded) in its place, plus kind, rank, weighting, page and document hash.

```mermaid
flowchart LR
  D[download manifest<br/>or a tender folder] -->|new| W[data/labels/ID.work.json<br/>PRIVATE, gitignored<br/>values + file + page + quote]
  W -->|you fill it in| W
  W -->|check| W
  W -->|export| P[golden/labels/ID.json<br/>PUBLIC, committed<br/>values + sha256 + page<br/>no quotes, wording hashed]
  W -->|export| M[golden/manifest.csv<br/>hashes, labeller, minutes]
```

| | Work label (private) | Public label |
|---|---|---|
| Where | `data/labels/{id}.work.json` | `golden/labels/{id}.json` |
| Git | ignored (`data/` and `*.work.json`) | committed |
| Evidence | `file`, `page`, `source_clause`, `quote` | `doc_sha256`, `doc_role`, `page`, `source_clause`, offsets |
| Requirement, criteria, SME wording | text | `text_sha256` / `criterion_sha256` / hash list |
| Made by | `new`, then you | `export` only |

The public model has no `quote` field and rejects unknown keys, and the tests validate every committed
label, so a quote in a public file fails CI. A work file inside `golden/` also fails.

## Label in your browser (easiest)

```bash
uv sync --extra prefill                          # once: installs the Anthropic SDK
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run tenderlens-label new CSIRORFT2026028      # once per tender
uv run tenderlens-label prefill CSIRORFT2026028  # AI suggests all 22 answers (shows the cost, asks first)
uv run tenderlens-label serve CSIRORFT2026028    # opens http://127.0.0.1:8765/
```

`prefill` sends the PDF and Word text to Claude Opus 5.6 (change with `--model`) and saves its answers
to `data/labels/{id}.suggestions.json` (private). Nothing goes into your label until you act on it.
Every quote the model gives is checked against the document text; an answer whose quotes aren't all
found can't be marked correct in one click.

```
+------------------------------------+------------------------------------------+
| [rft] Head Document.pdf  [role v]  | QUESTION 11 OF 22 · MANDATORY REQS       |
|                                    | What must every bid include or meet,     |
|   page 4                           | or it gets thrown out?                   |
|   ...must hold public liability... | AI'S ANSWER  1. [mandatory] Hold PL ...  |
|      ^ highlighted automatically   | "The supplier must hold ..." ✓ p.4       |
|                                    | [✓ Correct Y] [✎ Fix it F] [✗ Not there N]|
|                                    | Search: insurance (4)  must (31) ...     |
+------------------------------------+------------------------------------------+
```

- One question at a time, in plain English. Read the highlighted quote, then press **Correct** (Y),
  **Fix it** (F, opens the editor with the answer filled in) or **Not in the documents** (N). It moves
  to the next unanswered question. ← and → step through. The dots at the top are the 22 questions.
- When the AI found nothing, it says so and shows one-click searches with hit counts. Missed items are
  where the AI is most often wrong, so run them before you press **Agree, it's not there**.
- **Export** records, per field, whether you accepted, edited, rejected or added what the AI missed,
  and the model's name. That goes in the public label (`prefill`) and `golden/manifest.csv`
  (`prefill_model`), so acceptance rates can be reported and the model is kept out of the benchmark.
- Without `prefill`, the same screen works: every question says "No AI suggestion" and you fill it in.

Editing by hand (under **Edit the answer by hand**):

- Select text in a PDF and press **+ Add selection**: file, page and the exact quote are filled in.
  For requirement lists, **New item from selection** makes an item with the text and its evidence.
- **Search all files** (box top left, Enter) searches every page of every file, not just what's on
  screen, ignoring spaces and case. Click a hit to jump there; the match is highlighted.
- **The notice page:** some answers (category_code) are only on the AusTender notice. Cite it with
  "add by hand" and pick "AusTender notice page". Public labels show it as `doc_role: notice` with no
  hash; the notice URL is in `golden/manifest.csv`.
- Word files show as plain text with no pages: record the clause number. Spreadsheets aren't shown:
  open them yourself and use "add by hand".
- Every change saves to the same private work file within a second, and problems show live.
- The timer counts active minutes only (pauses when the tab is hidden or after 5 idle minutes) and
  fills in `minutes_taken`.
- **Export** does the same as `tenderlens-label export`. Then commit `golden/`.
- Local only: the server listens on 127.0.0.1 and serves only the files in the label, after checking
  each sha256. pdf.js is fetched once from the npm registry, checked against a pinned hash, and cached
  in `data/cache/`. Don't edit the work file in VS Code while the labeller is open: the page would
  overwrite your edits on its next save.

## Label one tender (by hand, in JSON)

```bash
# 1. Blank work label: identifiers and a hashed file list, no values (no model pre-fill).
#    Picks this tender's files from the downloader's data/raw/austender/manifest.csv and unzips any
#    zips (nested zips one level down) into data/labels/_extracted/<tender>/. Inner files are listed
#    as "<zip name>/<inner path>".
uv run tenderlens-label new CSIRORFT2026028
#    Or, for files you got another way: a folder holding only this tender's files, already unzipped
uv run tenderlens-label new CSIRORFT2026028 --docs ~/tenders/CSIRORFT2026028

# 2. Open data/labels/CSIRORFT2026028.work.json in VS Code (autocomplete and red squiggles come from
#    golden/schema/work-label.schema.json). Read the whole pack, then fill each of the 22 fields.

# 3. Check as often as you like: typos, missing fields, status rules, unknown files
uv run tenderlens-label check CSIRORFT2026028

# 4. Record minutes_taken, then export (refuses until all 22 fields have a status)
uv run tenderlens-label export CSIRORFT2026028
git add golden/ && git commit -m "label: CSIRORFT2026028"
```

Each field looks like this (synthetic example). Status `found` needs a value and at least one span; `not_found` needs
value null; `ambiguous` needs a note giving both values (and the governing value, if there is one).

```json
"closing_datetime": {
  "status": "found",
  "value": {"local": "2027-02-10T14:00:00", "tz_name": "Australia/Canberra", "tz_as_written": "ACT Local Time"},
  "evidence": [{"file": "Addendum 2.pdf", "page": 1, "source_clause": "2", "quote": "<exact words>"}],
  "note": null,
  "superseded": [{"value": {"local": "2027-02-03T14:00:00", "tz_name": "Australia/Canberra"},
                  "evidence": [{"file": "Head Document.pdf", "page": 4, "quote": "<exact words>"}]}]
}
```

- `utc` is worked out from `local` and `tz_name`; leave it out.
- Set a `role` (rft, contract, schedule, addendum, other) in `docs` for every file you cite.
- Notes are published: paraphrase, don't paste document text. `check` flags a quote or private
  wording of 30+ characters inside a note.
- `page` is the 1-based PDF page index, not the printed footer.
- To cite the notice page in JSON, use `"file": "notice"`.
- Plain-English help for each field, with examples: the field guide linked in the labeller's header.

## Schema upgrades

Labels record the schema version. A work label made under v0.2.2 won't load under v0.3.0; upgrade it with
`uv run tenderlens-label migrate <ID>`. It keeps the old file as `data/labels/<ID>.v0.2.2.bak.json`,
drops `post_award` requirements, turns `state` into `states`, and merges the two joint-bid flags
(conditional, with a note, if they differed).

## Not done yet

- `char_start` and `char_end` are null. They get filled once text extraction exists (Phase 2), by finding
  each private quote in the normalised document text. Until then nothing checks that a quote is really in
  the file.
- No retest support yet (the blind re-label of 10 tenders). Planned as a `--round 2` flag.
