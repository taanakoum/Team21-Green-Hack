# LLM safety: team template

Starter repository for the Green AI Hack LLM safety challenge. Your team classifies prompts sent to an LLM as safe (`0`) or unsafe (`1`). Prompts are in English, German, Spanish, French, Italian or Dutch.

## Data

The training set has 25,000 labelled prompts, half safe and half unsafe:
<https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv>.
It has the same columns as `data/sample.csv`, and texts can span several lines. Split it yourself for validation, and don't commit it: keep it under `data/` locally (`data/train.csv` is ignored). The hidden test set has 11,500 prompts, also half safe and half unsafe. Submissions are scored on accuracy and on the environmental impact of their inference.

The participant guide is at <https://docs.greenaihack.org>.

## Classical baseline experiments

Install the exact dependencies and reproduce the comparison from the repository root:

```bash
uv sync --locked
uv run --locked python -m unittest -v test_baselines
uv run --locked python train_baselines.py
uv run --locked python verify_baselines.py
```

Training uses only `data/train.csv`. A fixed seed and 20 approximately stratified
group folds allocate about 70% to training, 15% to development, and 15% to a
reserved final holdout. Normalized duplicates and detected near-duplicates stay
together. Near-duplicate detection uses approximate MinHash candidates and word
trigram Jaccard similarity of at least 0.85; semantic paraphrases and translations
can still escape detection. Conflicting original labels are preserved.
TF-IDF vocabularies and IDF weights are fitted on the training partition only.
Three regularization values per model are compared on development accuracy;
the holdout is not evaluated. Accuracy intervals in the report are descriptive
row-level Wilson intervals, not a correction for tuning or correlated examples.

Aggregate metrics, paired error counts and prompt-length slices are in
`reports/baseline_results.json`. Local full-process timing and sampled process-tree
RAM for three fresh runs of 11,500 rows per model are in
`reports/baseline_benchmark.json`. The benchmark repeats development prompts;
it is a performance workload, not another accuracy evaluation. Timings include
startup, imports, loading, preprocessing, prediction and JSON output. OS caches
may be warm. These results do not measure GWP or the official ranking score.

Models include both the fitted TF-IDF features and classifier. They use CPU only,
need no downloads, and are ignored by Git. Each has a server entry point:

| Script | Model artifact |
| --- | --- |
| `eval_word_nb.py` | `models/word_nb.joblib` |
| `eval_word_lr.py` | `models/word_lr.joblib` |
| `eval_char_svm.py` | `models/char_svm.joblib` |
| `eval_word_char_lr.py` | `models/word_char_lr.joblib` |
| `my_eval.py` | `models/baseline.joblib` (copy of development accuracy winner) |

The saved models remain trained on the training partition, preserving the
development comparison and reserved holdout for later experiments. They can run
on the server in this state; final all-data retraining should follow model selection.
Artifact SHA-256 hashes and script mappings are in `reports/model_manifest.json`.
Copy weights separately when sharing with a teammate; never commit them.

Verify the default entry point offline in PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "1"
uv run --locked python my_eval.py
```

The inference script reads only `id` and `text` from `GREENAIHACK_TEST_DATA`
(or `data/sample.csv` locally). It supports multiline CSV text, batches 512 rows,
preserves row order, writes integer labels to `predictions.json`, and logs no inputs
or predictions. The verifier checks external labels-free CSVs, Unicode, quoted
commas, embedded newlines, empty text, empty files with headers, and output shape.

Before a server evaluation, code, entry points, `pyproject.toml` and `uv.lock`
must be committed with team approval, and the matching weights uploaded with
`--model`. For the default winner, the submission command is:

```bash
uvx greenaihack@latest submit --script my_eval.py --model models/baseline.joblib --name classical-baseline-v1
```

This command launches a public evaluation: obtain explicit confirmation for that
specific submission first, as required by `AGENTS.md`. The implementation and
local verification do not commit, push or submit anything automatically.

## Start your team

The captain does this once:

1. Click **Use this template** → **Create a new repository**. Choose your account or organization, make it **private**, and add your teammates.
2. Clone it and register your team from inside it:

   ```bash
   git clone <your-repository-url>
   cd <your-repository>
   uvx greenaihack@latest register
   ```

3. Accept the offer to commit and push the setup files.

Teammates clone the team repository and run `uvx greenaihack@latest login`.

## What's inside

| Path | Purpose |
| --- | --- |
| `my_eval.py` | Inference script run by the evaluation. Replace `predict()` with your model. |
| `data/sample.csv` | Ten prompts from the training set with their labels: `id`, `text`, `label` (`0` safe, `1` unsafe) and `label_str` (`safe` or `unsafe`). The hidden test set has the same `id` and `text` columns, without labels. |
| `models/` | Model weights. The CLI uploads them when you submit, so don't commit them to Git. |
| `pyproject.toml`, `uv.lock` | Your Python dependencies. Add packages with `uv add`. |
| `.gitignore` | Keeps weights, local outputs, secrets and DVC state out of Git. |
| `AGENTS.md`, `CLAUDE.md` | Instructions for coding agents such as Claude Code, Codex or Copilot. |
| `.dvc/`, `.dvcignore`, `.gitlab-ci.yml` | Used by the submission system. Don't edit them. |

`greenaihack register` adds `greenaihack.json` and the DVC remote settings for your team.

## Run locally

```bash
uv run --locked python my_eval.py
```

The script reads `data/sample.csv` and writes `predictions.json` with one label (`0` or `1`) per row, in the same order. During evaluation it reads the CSV at the path in `GREENAIHACK_TEST_DATA` instead.

## Submit

Commit your code, then:

```bash
uvx greenaihack@latest submit
```

See the participant guide for submitting model weights and reading results.
