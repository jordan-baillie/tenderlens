# Golden set

30 AusTender tenders (20 dev, 10 test), hand-labelled against schema `tenders-au` v0.2.2. Rules are in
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

## Label one tender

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

## Not done yet

- `char_start` and `char_end` are null. They get filled once text extraction exists (Phase 2), by finding
  each private quote in the normalised document text. Until then nothing checks that a quote is really in
  the file.
- No retest support yet (the blind re-label of 10 tenders). Planned as a `--round 2` flag.
