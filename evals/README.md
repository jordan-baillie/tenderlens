# Evals

```bash
cp evals/configs/example.toml evals/configs/my-run.toml   # set run_id, model, prompt_version, split
uv run tenderlens-eval score evals/configs/my-run.toml
```

```
data/runs/{run_id}/outputs/{id}.json  --+
(pipeline output, private: has quotes)  +--> score --> results/{run_id}/  config.json, scores.json, summary.md
golden/labels/{id}.json  ---------------+              (public: right or wrong per field, no document text)
```

The output format is `src/tenderlens/schema/extraction.py`. Per-field rules are in
`src/tenderlens/evals/score.py`.

## Reading the results

- **Field accuracy** covers the 14 single-value fields. The 8 list fields get precision, recall and F1.
- **Not-found accuracy** is how often the model says "not there" when the label does. An invented list
  counts here, not in F1.
- **Requirement, criteria and SME F1 is a floor.** Public labels hold a hash of the wording, so an item
  counts only if the wording is identical apart from spacing and case. The LLM judge will score the rest.
- **Work location** is scored on states. The region is free text, so its match is logged only.
- **Fields found only on the notice** (usually `category_code`) aren't scored unless `notice_given = true`.
- **Quote verification** uses the pipeline's own check of each quote against the document.
- **Intervals** are 95% bootstrap over documents. If every document scores the same, the bootstrap
  would give a zero-width interval, so a Wilson interval on the number of documents is used instead.

## What it refuses

- The test split, unless you pass `--release`. It runs once.
- A model that pre-filled the golden labels, unless `prefill_reference = true`, which flags the results.
- A labelled tender with no output, or an output made from other files or another prompt version.
- Replacing stored results, unless you pass `--overwrite`.
