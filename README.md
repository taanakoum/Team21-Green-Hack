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

## Escalation experiments and evaluation

The next experiment round preserves the baseline artifacts and original split.
It resumes completed stages from aggregate reports. Reproduce it in this order:

```bash
uv sync --locked
uv run --locked python train_escalation.py --stage classical
uv run --locked python train_escalation.py --stage mlp
uv run --locked python train_escalation.py --stage ratio
uv run --locked python train_escalation.py --stage subword
uv run --locked python train_cnn.py
uv run --locked python prepare_escalation.py
uv run --locked python analyze_escalation.py
uv run --locked python verify_escalation.py
uv run --locked python verify_escalation.py --finish-checks
uv run --locked python summarize_escalation.py
uv run --locked python -m unittest -v test_baselines test_escalation test_sequence_models
```

`train_baselines.py` must have run first to create the fixed split manifest and
baseline artifacts. The escalation loader verifies the training CSV's SHA-256
before reusing row indices. No stage trains on or scores the final holdout.
All data comes from the supplied training CSV; no pretrained model or external
training corpus is used in this round. CPU-only PyTorch is installed as a dev
dependency for CNN training and export tests, through an explicit CPU package
index. Every deployment model uses CPU inference without importing PyTorch.

The controlled experiments are:

1. **Regularization and vocabulary.** Retest the original combined features at
   `C=16,32` against `C=8`. Larger C means weaker regularization. Reduce vocabulary
   caps to 50,000 word/75,000 character features and 25,000/50,000; then compare
   character 3-4 grams against 3-5 grams. Feature fitting always uses training rows.
2. **Enriched features, tested separately.** Add word trigrams; add ordered
   skip-bigrams separated by one or two tokens; or add 18 structural statistics.
   Statistics include log lengths/counts and casing, digit, whitespace, diversity
   and Unicode ratios. A training-fitted scaler and a 0.15 feature-block weight
   keep their magnitudes controlled. Logarithms and ratios provide nonlinear
   transformations of raw counts. These features describe form, not semantic intent.
3. **Supervised NB reweighting.** Compute smoothed feature frequencies separately
   for safe and unsafe training examples, then take their log ratio. Multiply each
   TF-IDF coordinate by its learned ratio before logistic regression. This is a
   linear classifier with supervised feature scaling, not a neural network or
   a semantic safety rule. Test `C=0.25,1,4,8,16,32`.
4. **Small neural networks.** Use 25,000 word/25,000 character features and one
   ReLU hidden layer with 32 units, then 64 if the 32-unit result is within 0.5
   percentage points of its matched linear control. Test weight decay
   `alpha=0.01,0.1`. The linear control uses exactly the same input features.
5. **Learned subword averaging.** Build a training-only vocabulary of 12,000
   character 3-5 grams. Normalize raw occurrence counts to sum to one. The first
   matrix multiplication is therefore exactly the mean of learned 32-dimensional
   subword embeddings. Apply tanh and a sigmoid classifier. No word order is
   retained. Compare against a linear classifier on the same averaged counts.
6. **Bounded CNN hypothesis test.** Compose each word from up to 16 known
   character subwords, average their learned 32-dimensional embeddings, and learn
   convolution filters over 2, 3 and 5 consecutive words (24 channels each).
   Max pooling and a mean-embedding branch feed a classifier with 0.3 dropout.
   This introduces local word order. It has 391,921 parameters and uses no
   pretrained weights. Long inputs retain the first 63 and last 64 tokens with
   a masked gap, preventing artificial phrases across the cut. In this split,
   334 development prompts exceed the 128-position limit.

Neural models use a second grouped split **inside the original training set**:
15,751 inner-fit rows and 1,750 early-stopping rows. Even vocabulary fitting
excludes early-stopping rows during parameter search. MLP training checks log
loss after each epoch, up to 30 epochs with patience 4. CNN training uses at most
16 epochs with patience 3. After choosing settings and epoch count internally,
features and weights are fitted again on all 17,501 outer training rows for the
chosen number of epochs. The development set is used to compare completed
models, not to stop epochs. Promising MLP configurations are repeated at three
seeds; deployment keeps the original fixed seed rather than the best repetition.

The CNN forward pass is exported to a standalone NumPy implementation.
PyTorch and NumPy probabilities are compared on all 3,750 development rows;
predicted labels must match exactly. Padding, short texts, Unicode and truncation
also have export tests. MLP artifacts remove unused optimizer and early-stopping
weight copies while preserving probabilities. Saved deployment artifacts are not
training checkpoints; reproduce training with the scripts.

Scores are in `reports/escalation_results.json`. The best development accuracy
in this round is **83.23%**, from NB-reweighted logistic regression at `C=16`,
versus **83.09%** originally. That is only five net correct rows: 161 corrections
and 156 regressions. It reduces false positives from 310 to 280 but increases
missed unsafe prompts from 324 to 349, so its higher accuracy does not imply
better unsafe recall. Treat this as a candidate, not an established generalization
gain. The 32-unit MLP averages **82.44%** across three seeds (sample standard
deviation **0.50 percentage points**); the 64-unit MLP scores **82.61%**, learned
subword averaging **76.56%**, and the bounded CNN **79.12%**.

`reports/escalation_error_analysis.json` records errors, confidence, log loss,
Brier score and overlapping prompt slices. Negation/quotation markers are
heuristics, not semantic annotations or proven error causes. For example, the
original model scores 71.94% on 335 prompts with more than 20% unseen word tokens,
and 80.60% on the heuristic negation slice. These motivate investigating coverage
and context; they do not prove that a larger model will help. There are no reliable
language annotations, so this round does not claim per-language accuracy.

`reports/escalation_benchmark.json` reruns controls and finalists on **11,500
distinct**, class-balanced prompts sampled from training rows. Only `id,text`
are written to the benchmark CSV; it is a performance workload, not an accuracy
evaluation. Three fresh-process runs are interleaved in a seeded randomized order.
One numerical thread is used. Full process-tree RAM and total wall time include
startup, imports, loading, text processing, prediction and JSON output. Earlier
baseline timings used repeated development prompts and are not directly comparable.
No local timing is substituted for official usage/embodied GWP or ranking score.
The matched linear control was added with three fresh runs immediately after the
interleaved experiment; that ordering difference and timing variation are recorded.
`--finish-checks` verifies changed aliases, supplies any missing matched-control
timings without rerunning existing benchmarks, and confirms CNN inference does
not import PyTorch. `reports/escalation_summary.json` combines the conclusions,
seed robustness and descriptive local accuracy/time frontier. Its exploratory
paired comparison is not corrected for development selection or correlated rows.

`prepare_escalation.py` creates named server bundles and a SHA-256 manifest at
`reports/escalation_manifest.json`:

| Script | Artifact | Purpose |
| --- | --- | --- |
| `eval_escalated.py` | `models/escalated.joblib` | Highest development accuracy |
| `eval_refined.py` | `models/refined.joblib` | Compact classical candidate |
| `eval_compact_char34.py` | `models/compact_char34.joblib` | Faster character 3-4 gram variant |
| `eval_enriched.py` | `models/enriched.joblib` | Best enriched/reweighted candidate |
| `eval_neural.py` | `models/neural.joblib` | Small TF-IDF MLP |
| `eval_subword.py` | `models/subword.joblib` | Learned subword averaging |
| `eval_cnn.py` | `models/cnn.joblib` | Compact CNN, NumPy inference |

Ship `my_eval.py`, each selected entry point, `safety_features.py` and
`sequence_models.py` as code, with `pyproject.toml` and `uv.lock`. Upload the
matching model artifact separately. The verifier checks every saved candidate
and each server entry point offline. For example, the accuracy candidate runs as
`uv run --locked python eval_escalated.py`; a future explicitly approved submission
would use `--script eval_escalated.py --model models/escalated.joblib`.

The next conditional experiment is general multilingual encoder fine-tuning,
after reviewing actual development mistakes for semantic intent, negation,
quotation and coverage issues. Inspect checkpoint provenance and all six language
coverage; exclude off-the-shelf safety/moderation/toxicity checkpoints. Fine-tune
only on the supplied data and compare full inference impact. The current neural
learning curves and scores do not justify promoting a larger model automatically.
Keep the final holdout reserved until configuration selection, then evaluate once
and retrain the chosen final configuration on all supplied data before final release.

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
