# TenderLens

Extracts key facts from Australian government tender documents, with a public benchmark and
evaluation harness. Work in progress.

## AusTender downloader

Downloads every file for a **shortlist** of AusTender approaches to market (ATMs), using your own
Registered User login. Runs on your machine, not in CI.

```mermaid
flowchart LR
  S[shortlist CSV] --> L[log in<br/>creds from env / keychain]
  L --> N[ATM notice page]
  N -->|no file links| D[documents page]
  N --> F[file links]
  D --> F
  F --> M{in manifest<br/>and hash matches?}
  M -->|yes| K[skip]
  M -->|no| G[download<br/>one at a time, >= 5 s apart]
  G --> W[data/raw/austender/file<br/>gitignored]
  G --> R[manifest.csv<br/>url, filename, sha256, size, time]
```

### Rules it enforces

- **Written approval first.** Live commands refuse to run without `--approval-ref` (or
  `AUSTENDER_APPROVAL_REF`) naming Finance's written approval for automated downloads.
- **Polite.** One request at a time, at least 5 s apart by default (floor 2 s). Backs off on
  429/503 and honours `Retry-After`. Shortlisted ATMs only; RSS `discover` only lists.
- **Private copies.** Files go to `data/` (gitignored). AusTender ToU cl. 5.4/5.5 still bar
  republishing and commercial use unless the approval says otherwise. Publish hashes, not files.
- **Idempotent.** A file already in the manifest whose local copy still matches its sha256 is not
  requested again. A missing or changed local copy is downloaded again and gets a new row.
- **No secrets in the repo.** Credentials come from the environment or the OS keychain.

### Setup

```bash
uv sync --extra keyring --extra browser
export AUSTENDER_USERNAME='you@example.com'
# either keychain (recommended)...
uv run python -c "import keyring, getpass; keyring.set_password('tenderlens-austender', '$AUSTENDER_USERNAME', getpass.getpass())"
# ...or export AUSTENDER_PASSWORD in your shell (not in a committed file)
export AUSTENDER_APPROVAL_REF='Finance email, YYYY-MM-DD'
```

### Use

```bash
# 1. First time: check the parser against the real site (saves sanitised pages to data/probe/)
uv run tenderlens-austender probe https://www.tenders.gov.au/Atm/Show/004cf386-aa9f-435e-9dd4-410b00439d19

# 2. See what would be downloaded
uv run tenderlens-austender download --shortlist path/to/shortlist.csv --only CSIRORFT2026028 --dry-run

# 3. Download
uv run tenderlens-austender download --shortlist path/to/shortlist.csv --only CSIRORFT2026028

# Discovery from the official RSS feed (no login, no downloads)
uv run tenderlens-austender discover
```

The shortlist CSV needs `portal`, `tender_id` and `url` columns. Only `AusTender` rows with an
`/Atm/Show/<guid>` URL are used. All files land in one folder, `data/raw/austender/`; the manifest
records which ATM each came from.

### Browser client (default)

AusTender's CloudFront firewall answers plain HTTP clients with 403, so `probe` and `download` drive
a real, visible Chromium through Playwright (system `chromium`/`google-chrome`, or set
`TENDERLENS_CHROMIUM`). It is an ordinary browser: no stealth plugins, no faked user agent. If
AusTender blocks it too, stop and ask Finance to allowlist us rather than working around it.
Files come down as normal browser downloads, since they redirect to S3. `--headless` hides the
window; `--client http` is the old httpx path. Each ATM goes straight to `/Atm/ViewDocuments/<guid>`.

### Known unknowns

The parser now works against the live site (checked 2026-12-17): the login form sits in a header
dropdown behind a `#` "Login" link, and being logged in shows as a form posting to
`/RegisteredUser/LogOff`. The test fixtures are still synthetic. If `probe` finds no document
links, or login fails, check the saved pages in `data/probe/`, then update the fixtures and parser.
Also unknown: whether download URLs are stable (idempotency keys on URL), and whether documents
stay downloadable after an ATM closes.

## Golden set labelling

`tenderlens-label` makes, checks and exports hand labels. Quotes stay in a private, gitignored work
file; only values, hashes and pages are committed. See [golden/README.md](golden/README.md).

## Development

```bash
uv sync --extra prefill --extra service
uv run pytest -q && uv run ruff check . && uv run mypy
```

## Extraction service

The same pipeline as a private Cloud Run service, with the documents in a private bucket and traces in
Cloud Trace. Setup commands and costs: [infra/README.md](infra/README.md). To run it locally on `data/`:

```bash
uv sync --extra service && uv run uvicorn --factory tenderlens.api:from_env --port 8080
```

## Extraction pipeline

Reads a tender's PDF, Word and Excel files, asks a model for the 22 schema fields with quotes, and checks
every quote against the document text.

```mermaid
flowchart LR
  D[PDF / Word / Excel files] --> T[text by page<br/>OCR for scanned pages]
  T --> C[split only if the pack<br/>is too long for one call]
  C --> M[model<br/>cached, cost logged]
  M --> Q{quote in the<br/>document?}
  Q --> V[types valid?<br/>one repair call if not]
  V --> N{agrees with<br/>the notice?}
  N --> O[pass / review / fail<br/>per field]
```

```bash
uv sync --extra prefill
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
# scanned pages also need Tesseract: brew install tesseract, or apt install tesseract-ocr

uv run tenderlens-extract --split dev --model claude-haiku-5-5 --dry-run   # files and cost, no model calls
uv run tenderlens-extract --split dev --model claude-haiku-5-5             # shows the cost, asks first
```

Each run writes `data/runs/{run_id}/` (private: it holds quotes): `config.json`, `documents.json`
(what was sent and what was skipped), `calls.jsonl` (tokens, cost and latency per call),
`problems.jsonl` (every quote not found, citation corrected or answer rejected) and
`outputs/{tender}.json` in the format of `tenderlens.schema.extraction`.

- Files come from the downloader's manifest, or from a folder with `--inventory`.
- Re-running is free for calls already cached. `--fresh` ignores the cache, for noise runs.
- It refuses the held-out test split without `--allow-test`, and refuses the model that pre-filled the labels.
- Model fallbacks are off, so a refusal counts as an error instead of another model's answer.
- A quote cited to the wrong page or file is moved to where it really is, and logged. A quote that is nowhere fails.
- For a spreadsheet, `page` is the sheet number. Hidden sheets are left out and listed in `documents.json`.
