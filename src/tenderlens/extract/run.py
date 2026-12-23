"""What the command line and the service share: cost estimates and the private run folder."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from tenderlens.extract.client import cost_usd
from tenderlens.extract.load import TEXT_VERSION, Pack
from tenderlens.extract.pipeline import Settings
from tenderlens.extract.prompt import CHARS_PER_TOKEN, PROMPT_VERSION, chunk_pack, load_prompt
from tenderlens.golden.labels import safe_id
from tenderlens.schema.extraction import Extraction
from tenderlens.schema.tenders_au import SCHEMA_VERSION

EXPECTED_OUTPUT_TOKENS = 15_000  # per call, thinking included; a guess until the first real run


def git_commit() -> str | None:
    """The code version. Images have no git, so the build passes it in as TENDERLENS_COMMIT."""
    if commit := os.environ.get("TENDERLENS_COMMIT"):
        return commit
    try:
        run = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return run.stdout.strip()


def estimate(pack: Pack, settings: Settings) -> tuple[int, float | None]:
    """Input tokens and US dollars if nothing is cached. The cost is None if the model has no price on file."""
    tokens, cost = 0, 0.0
    overhead = len(load_prompt(PROMPT_VERSION))
    for chunk in chunk_pack(pack, settings.max_input_tokens):
        n = int((sum(len(p.text) for part in chunk for p in part.pages) + overhead) / CHARS_PER_TOKEN)
        tokens += n
        usd = cost_usd(settings.model, n, EXPECTED_OUTPUT_TOKENS)
        if usd is None:
            return tokens, None
        cost += usd
    return tokens, cost


def new_run_id(model: str) -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{safe_id(model)}"


def start_run(
    data: Path, run_id: str, settings: Settings, packs: Sequence[Pack], *, fresh: bool = False, split: str | None = None
) -> Path:
    """Make data/runs/{run_id}/ and record the settings and the files that will be sent."""
    run_dir = data / "runs" / run_id
    (run_dir / "outputs").mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **asdict(settings),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "text_version": TEXT_VERSION,
        "code": git_commit(),
        "fresh": fresh,
        "split": split,
        "tenders": [p.tender_id for p in packs],
    }
    documents = {
        p.tender_id: {
            "sent": [{"file": d.file, "sha256": d.sha256, "warnings": d.warnings} for d in p.docs],
            "skipped": p.skipped,
        }
        for p in packs
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (run_dir / "documents.json").write_text(json.dumps(documents, indent=2) + "\n", encoding="utf-8")
    return run_dir


def write_output(run_dir: Path, result: Extraction) -> None:
    out = run_dir / "outputs" / f"{safe_id(result.tender_id)}.json"
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
