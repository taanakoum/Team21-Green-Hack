# LLM safety: team template

Starter repository for the Green AI Hack LLM safety challenge. Your team classifies prompts sent to an LLM as safe (`0`) or unsafe (`1`). Prompts are in English, German, Spanish, French, Italian or Dutch.

## Data

The training set has 25,000 labelled prompts, half safe and half unsafe:
<https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv>.
It has the same columns as `data/sample.csv`, and texts can span several lines. Split it yourself for validation, and don't commit it: keep it under `data/` locally (`data/train.csv` is ignored). The hidden test set has 11,500 prompts, also half safe and half unsafe. Submissions are scored on accuracy and on the environmental impact of their inference.

The participant guide is at <https://docs.greenaihack.org>.

## Best submission: MiniLM -> multilingual-e5-large cascade

| | |
| --- | --- |
| Script | `eval_final.py` (GPU if available, otherwise CPU) |
| Model | `models/final/` (about 830 MB, fp16, never committed) |
| Base weights | `paraphrase-multilingual-MiniLM-L12-v2` and `intfloat/multilingual-e5-large`: general-purpose encoders, not safety classifiers |
| Design | MiniLM scores every prompt; e5-large (256 tokens) re-scores the 20% of prompts nearest the MiniLM threshold and replaces their score |
| Training | `data/train.csv` only, refitted on all 25,000 rows after selection on a validation fold |
| Hidden-test result | **86.83%** accuracy, 0.0240 g CO2e, 0.255 Wh, score **0.8475** (submission `b8d35c3c`, dataset `llm-safety/v1`) |

Pipeline (`colab_optimize.ipynb`, run on a Colab T4):

- `optimize.py prepare` builds the validation fold. Prompts that are near-duplicates, paraphrases or translations of each other (pretrained MiniLM cosine similarity of at least 0.85, plus surface duplicates) always share a side, because about a quarter of the prompts have such a neighbour. The vocabulary is pruned to the pieces seen in training plus frequent ones.
- `optimize.py train --run <name>` fine-tunes `minilm`, `e5base`, `e5base_adv` (FGM adversarial steps) and `e5large` with layer-wise learning-rate decay and a moving average of the weights.
- `optimize.py select` ranks single models, averages and cascades by estimated score (accuracy times impact), calibrated on the earlier MiniLM submission. The estimate for the chosen option was 0.858 against 0.8475 measured.
- `optimize.py final` refits the choice on all rows and writes `models/final`; `reports/optimize_selection.json` keeps the comparison.
- `eval_final.py` reads and tokenises the CSV while the weights load, and exits without tearing down CUDA to keep the measured time short.

The Colab bundle contains `optimize.py`, `encoder.py`, `text_utils.py`, `eval_final.py`, `data_protocol.py`, `train_baselines.py` and `data/sample.csv`.

```bash
uv run --locked python eval_final.py
# Only with the team's confirmation for this specific submission:
uvx greenaihack@latest submit --script eval_final.py --model models/final --name cascade-minilm-e5large-v1
```

## Earlier candidate: fine-tuned multilingual MiniLM

Submitted as `0616617e`: 84.03% accuracy, score 0.8295.

| | |
| --- | --- |
| Script | `eval_minilm.py` (GPU if available, otherwise CPU) |
| Model | `models/minilm/` (about 78 MB, fp16, never committed) |
| Base weights | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`: general paraphrase pretraining, not a safety classifier |
| Training | `data/train.csv` only; vocabulary pruned to 46,903 pieces; 128 tokens (head and tail); 3 epochs |
| Validation accuracy | **89.96%** on 2,490 duplicate-grouped rows (`reports/minilm_results.json`) |

The epoch was chosen on that same validation split, so the figure is slightly
optimistic and is not a hidden-test result. For scale, NB-reweighted TF-IDF
logistic regression scored 83.2% on a similar (not identical) split made locally.
The final model was then refitted on all 25,000 rows, so it has no held-out score
of its own. On a Colab T4, `uv run --locked` processed 11,500 training prompts in
24.9 s (before bytecode precompilation was enabled); the evaluator's L4 may differ.
`encoder.py` implements the forward pass, so inference needs only
`torch`, `tokenizers` and `safetensors`.

To retrain, open `colab_minilm.ipynb` in Google Colab with a T4 GPU and upload a
zip of `encoder.py`, `train_minilm.py`, `data_protocol.py` and
`train_baselines.py` named `colab_bundle.zip`. Extract the downloaded
`minilm_result.zip` at the repository root.

```bash
uv run --locked python eval_minilm.py
# Only with the team's confirmation for this specific submission:
uvx greenaihack@latest submit --script eval_minilm.py --model models/minilm --name minilm-v1
```

The sections below describe the earlier CPU-only experiments.

## Validation protocol 2.1: use this for model selection

**The earlier development scores are exploratory, not unbiased test estimates.**
Repeated development-set tuning can select noise. A stronger duplicate audit also
found surface-similar prompts crossing the old partitions. Historical reports and
artifacts are retained for reproducibility; they are not retroactively certified
by the new protocol. The new primary internal evaluation is nested grouped CV.

Reproduce the audit and validation:

```bash
uv sync --locked
uv run --locked python audit_data.py
uv run --locked python train_nested_cv.py
uv run --locked python verify_cv_model.py
uv run --locked python -m unittest -v test_data_protocol
```

The audit estimates languages with Lingua, restricted to the six challenge
languages. Low-confidence and very short inputs remain `uncertain`; substantial
sentence/line chunks with conflicting confident language estimates are marked
`mixed`. These are **estimated metadata, not human language annotations**. The
detector can still misidentify mixed or unsupported languages. It is not a safety
classifier, supplies no safety labels/features, and is never imported at inference.

Estimated full-data counts are English 18,260; Spanish 1,013; French 984;
German 983; Dutch 974; Italian 964; uncertain 1,762; mixed 60. English dominates
the overall metric. CV therefore stratifies by **language estimate x safety
label**, keeping duplicate groups intact. Performance is reported overall,
per estimated language with support, and as an equal-weight average of the six
language accuracies. The macro average is a diagnostic, not the challenge score.
Rare language/label cells with fewer than three groups use the largest same-label
stratum for fold balancing only; their real tags and rows remain in evaluation.

Duplicate grouping combines the earlier word-trigram MinHash/Jaccard check with
character 5-gram similarity, punctuation/format-normalized matches and numerical
templates. Aggressive normalization is used **only for grouping**, never as an
automatic alteration of model inputs. The audit finds 24,760 groups, including
270 character-near-duplicate pairs. There are no conflicting labels for exactly
identical raw text; six broader similarity groups contain both labels, which can
reflect meaningful edits. Their labels are preserved and their members stay together.
Approximate surface matching does not certify absence of semantic paraphrases or
translations. Numerical templates can conservatively group distinct intents.

The stronger audit finds 17 groups crossing old train/development and 30 crossing
old train/holdout. The new eligible training pool excludes 71 overlapping training
rows, leaving **17,430 rows**. No rows are moved into evaluation. Of the original
3,749 held-out rows, **36 were historically overlapping** and are not pristine
evaluation evidence under this audit. The remaining **3,713-row surface-disjoint
strict subset remains unscored**. All original rows remain in the raw dataset and
original manifest; excluded evaluation rows are never silently replaced or pooled
into training. See `reports/data_audit.json` for counts and distributions.

Cleaning is deliberately conservative: canonical Unicode NFC and line endings
only, with raw-vs-clean ablations when text changes. Exactly one input changes
under that policy. Nine inputs have Unicode format characters and three have
other control characters; they are flagged, not automatically stripped. There
are no empty prompts, replacement characters, NULs, duplicate IDs or inconsistent
`label_str` values. Accents, negation, punctuation, casing, code/indentation and
labels are retained. No translation, stemming, stop-word removal, synthetic
examples or minority-language deletion is performed. The source CSV is unchanged.

`reports/validation_protocol.json` freezes the candidate grid, seeds, fold counts
and selection rule before outer evaluation. Protocol 2.1 corrected a rare-stratum
preflight warning; superseded preflight files are marked aborted and are not part
of the reported evaluation. The evaluation is:

1. Split the eligible pool into **three outer folds** by estimated language/label,
   with all members of each duplicate group in one fold.
2. In each outer training pool, run **three inner folds** over a small, fixed grid
   of word-only, compact combined, full combined and NB-reweighted logistic models.
   TF-IDF vocabulary/IDF and supervised NB ratios are fitted anew on each inner-fit
   subset. No global fitted vectorizer or legacy artifact is reused.
3. Apply a predeclared one-standard-error simplicity heuristic: among candidates
   close to the highest inner mean accuracy, prefer fewer features, no NB scaling,
   then stronger regularization. This heuristic does not provide an exact standard
   error or a confidence guarantee because CV folds are correlated.
4. Refit the selected configuration on the outer training pool and evaluate its
   outer validation fold once. Aggregate these out-of-fold predictions to estimate
   the **selection procedure**. Separately report fixed classical controls, refitted
   on the same outer training pools. The maximum tuning score is not a test score.
5. After outer evaluation, run inner CV on all eligible training rows to choose a
   deployment configuration, then fit `models/cv_selected.joblib`. Its tuning score
   is labelled separately; it is not substituted for the outer estimate.

Out-of-fold results and language slices are in `reports/nested_cv_results.json`.
Group bootstrap intervals reflect clustered out-of-fold sample variability, not
all uncertainty from training, split choice or prior research. Earlier exploration
informed the candidate grid, so this remains retrospective internal validation.
Do not repeatedly invent new candidates from outer-fold results and call their
maximum unbiased. Final independent evaluation remains necessary, with the
semantic-duplicate limitation explicitly retained.

The new server entry point is `eval_cv_selected.py`, with
`models/cv_selected.joblib`. Include `data_protocol.py`, `safety_features.py`,
`my_eval.py`, the entry point, `pyproject.toml` and `uv.lock` with the code. Language
detection is audit-only. All fitted transforms are bundled for offline inference.

Completed protocol 2.1 results: the nested selection procedure reaches **82.32%
out-of-fold accuracy** (outer-fold sample SD 0.75 percentage points; descriptive
group-bootstrap interval 81.75-82.87%). Fixed word LR, original combined LR and
NB-at-C16 controls score 80.82%, 82.35% and 82.59%, respectively. These controls
are comparisons, not permission to choose the largest outer score as an unbiased
winner. Final training-only CV selects **medium combined LR at C=2**, with 50,000
word and 75,000 character-feature caps and NFC/line-ending canonicalization.
It is refitted on all 17,430 eligible rows. Its independent final accuracy is
not measured yet; outer scores describe the selection procedure.

The nested procedure's estimated-language accuracies are English 85.31%,
German 68.20%, Spanish 70.34%, French 71.20%, Italian 70.15% and Dutch 67.26%.
The equal-weight six-language average is **72.08%**, exposing a weakness hidden
by the English-heavy overall metric. Uncertain/mixed rows remain included in
overall accuracy and are reported separately. New CV results are not a controlled
estimate of how much the old score was inflated: training-set size, grouping and
selection protocol also differ. Avoid claiming such a causal difference.

`reports/cv_model_verification.json` confirms group separation, one OOF prediction
per eligible row, reproduced scores, source/model hashes and offline CSV/JSON
contracts. Three fresh-process CPU runs on 11,500 distinct prompts have median
runtime **8.27 seconds** and peak process-tree RAM about **180 MiB**. These are
local resource measurements, not official GWP. All 17 tests pass, including
validation-vocabulary/label isolation and rare-stratum behavior.

This protocol follows the model-selection-bias concerns in
[Cawley and Talbot (2010)](https://jmlr.org/papers/v11/cawley10a.html), the separate
inner/outer evaluation structure illustrated in
[scikit-learn's nested-CV example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html),
and the contamination motivation of
[Lee et al. (2022)](https://aclanthology.org/2022.acl-long.577/).
These papers motivate safeguards; they do not prove this dataset is contamination-free.

The LSTM experiment described in
`reports/recurrent_escalation_option.json` is now complete: one compact bidirectional encoder,
padding-masked pooling and a binary classification head, evaluated with the same
inner/outer separation. Classification research such as
[Zhou et al. (2016)](https://aclanthology.org/C16-1329/) motivates this baseline.
An autoregressive decoder is not required for one output bit; the translation
results of [Sutskever et al. (2014)](https://arxiv.org/abs/1409.3215) do not establish
superiority here. The tested 32-unit encoder scores **79.47%**, below the fixed
NB C16 control's **82.59%**; a 64-unit variant was not trained. LSTMs are not labelled
current state of the art. Any future recurrent/pretrained model must demonstrate an
accuracy/impact benefit rather than merely greater complexity.

## Audited LSTM comparison and local energy estimates

Run the recurrent experiment and comparison after protocol 2.1:

```bash
uv run --locked python -m unittest -v test_lstm test_impact
uv run --locked python train_lstm_cv.py
uv run --locked python compare_lstm.py
uv run --locked python measure_impact.py
```

The LSTM protocol is frozen in `reports/lstm_protocol.json`: learned 32-dimensional
character-subword embeddings, one bidirectional LSTM layer with 32 hidden units
per direction, masked mean/max pooling and a binary classification head. Input
dropout is 0.2, output dropout 0.3, AdamW learning rate 0.003, weight decay 0.01,
and gradient clipping 1. No pretrained task model or external training data is used.
Only epoch count is selected by three inner folds, using mean validation log loss
across commonly evaluated epochs (maximum 12; patience 3 per fold). Architecture
and learning rate do not change from outer-fold results.

It uses the exact same 17,430 eligible rows, duplicate groups, language/label
stratification and three outer folds as the classical comparison. Each inner
vocabulary is fitted only on its inner-fit text. Long inputs retain separate head
and tail segments within 192 positions; recurrent state resets at the omitted
region. Variable-length packing and masked pooling prevent padding from changing
predictions. A fixed seed is used rather than selecting the best random seed.

The trained forward pass is exported to NumPy, including PyTorch's input/forget/
candidate/output gates in both directions. Export probabilities are checked on
every outer validation row, and predicted labels must agree exactly. Tests also
cover Unicode, empty inputs, batch-padding invariance and head/tail state resets.
Server inference does not import PyTorch or CodeCarbon and never uses the GPU.
The entry point is `eval_lstm.py`, artifact `models/lstm.joblib`; include
`lstm_models.py`, `sequence_models.py` and `my_eval.py` with it.

`reports/lstm_cv_results.json` records training curves, epoch selection, OOF scores,
language slices and export checks. `reports/lstm_comparison.json` compares its
paired OOF predictions against the fixed NB C=16 control and nested classical
selection procedure, with group-bootstrap difference intervals. These remain
internal comparisons after prior research, not new independent test results.
The strict holdout remains unscored. The final NB control is refitted on exactly
the same eligible rows as the LSTM as `models/nb16_audited.joblib`, served through
`eval_nb16_audited.py`; older exploratory weights are not silently reused.

CodeCarbon is a development dependency, following the participant guide. Energy
comparison runs **after training**, with three fresh processes per model in seeded
randomized order, using the same **3,750 label-free old-development texts**, unseen
by the current fitted models after duplicate-group quarantine. Their labels are
not used for accuracy or decision tuning. Separate throughput diagnostics on
11,500 familiar training prompts can be optimistic for a confidence cascade;
they are not the primary energy comparison. Neither workload uses the strict
holdout. A separate offline tracker
starts before launching each inference interpreter and stops after it exits. It
includes startup, imports, loading, text processing and JSON output. CodeCarbon
process mode includes the instrumentation process and descendants, so monitoring
overhead is included. CPU load/TDP and process RAM are estimates; RAM and CPU
power are not manually assigned. The configured GPU list is empty because all
compared inference models are CPU-only; recorded GPU energy must be zero.

The tracker uses the **French electricity mix** for standardized comparison. This
is not a claim about actual local electricity. Sampling is 0.5 seconds; short-run
noise, OS caches and hardware-model assumptions limit precision. The local GPU
does not expose power counters, but its power is excluded from these CPU-only
comparisons; setup warnings are retained in the raw logs. Tracker output is CSV
only, with no API uploads. `reports/local_impact_comparison.json` records usage
estimates and ranges. Raw per-run CSV/logs live under ignored `artifacts/impact/`.
No local measurement is called evaluator total GWP: embodied impact, server
hardware and actual hidden-test accuracy are unavailable locally.

The user-supplied leaderboard snapshot is in `reports/leaderboard_context.json`.
Its rounded impact/GWP columns imply a reference footprint near 1 gram. As an
illustration only, 82% actual hidden-test accuracy would require total server GWP
below approximately 0.0306g to beat score 0.7949. CV accuracy is not hidden-test
accuracy, and local usage estimates cannot be substituted into that ranking.
The snapshot is not represented as a live verified leaderboard fetch.

## Thresholds, calibration, shared experts and confidence routing

Reproduce the additional experiments after the classical and LSTM runs:

```bash
uv run --locked python -m unittest -v test_decisions
uv run --locked python train_decisions_cv.py
uv run --locked python verify_decisions.py
uv run --locked python measure_impact.py
```

`reports/decision_protocol.json` fixes the grid before this round's outer
evaluation. Every threshold, blend weight and routing margin is chosen from
three inner out-of-fold predictions inside the corresponding outer training
pool. Vocabularies, IDF and NB ratios are refitted inside each fold. Sigmoid and
isotonic calibrators learn from outer-training OOF probabilities and are assessed
on outer validation, never on their fitting scores. The fixed logistic stacking
head likewise learns only from training OOF expert outputs. These are additional
internal research comparisons after earlier results informed the candidate set;
the best of many outer scores is not an independent performance estimate.

Threshold tuning changes the cutoff between safe and unsafe. Probability
calibration instead learns a mapping from a model's scores to estimated
probabilities; better log loss or Brier score need not improve classification
accuracy. Their default threshold remains 0.5. The soft vote averages ordinary
and NB-reweighted word/character logistic probabilities, while the stack uses
three expert log odds plus their disagreement as nonlinear decision features.

The cascade first runs inexpensive word-only LR. For uncertain cases only,
it computes character features and consults the combined experts. Training-inner
CV selects the least-routing option within 0.25 percentage points of its best
soft-vote accuracy. Feature extraction is shared: the smaller word vocabulary is
projected from the large word representation and renormalized, and the character
matrix is computed once per routed subset. NB ratios are fused into the linear
coefficients. Probability parity against the original separately fitted pipelines
is checked on every outer fold. This saves preprocessing without changing the
represented expert decisions.

| Procedure | Grouped outer OOF accuracy |
| --- | ---: |
| Fixed NB C16, cutoff 0.5 | **82.59%** |
| Nested decision selection / soft vote | 82.57% |
| Fixed logistic stack | 82.54% |
| NB with isotonic calibration | 82.56% |
| NB with inner-tuned cutoff | 82.50% |
| NB with sigmoid calibration | 82.45% |
| Confidence cascade | 82.28% |
| Small bidirectional LSTM | 79.47% |

There is **no demonstrated accuracy improvement** over the fixed NB control.
The soft vote has three fewer correct OOF predictions; its final fitted blend
uses equal ordinary/NB weights and cutoff 0.49. The cascade uses fast cutoff
0.52, margin 0.15 and slow cutoff 0.49. These final settings come from eligible
training-only CV, not the held-out development or strict holdout labels.
`reports/decision_verification.json` contains paired error counts and conditional
group-bootstrap intervals, offline contracts, hashes and routing fractions on
both familiar and unseen workloads. `reports/local_impact_comparison.json`
reports the separate repeated local resource measurements.

There are secondary benefits worth distinguishing from accuracy: the soft vote
improves OOF log loss from 0.3854 to 0.3802 and six-language macro accuracy from
72.12% to 72.70%. The stack's log loss is 0.3788. NB threshold tuning increases
unsafe recall from 80.99% to 82.49%, while slightly lowering overall accuracy.
Those may matter for a different safety operating objective; this challenge
ranks accuracy times impact. The cascade routes 19.52% of unseen development
prompts versus only 4.41% of familiar training prompts, confirming why its
training-text timing alone would overstate the benefit on new text.

Completed local comparison (medians of three fresh processes on the same
3,750 unseen texts, with CodeCarbon instrumentation):

| Model | Wall time (s) | Estimated usage energy (Wh) | Peak process-tree RAM (MiB) |
| --- | ---: | ---: | ---: |
| NB C16 | 4.91 | 0.01183 | 210 |
| Soft vote | 5.30 | 0.01299 | 248 |
| Stack | 5.20 | 0.01270 | 265 |
| Cascade | 4.23 | 0.01029 | 248 |
| LSTM | 2.62 | 0.00600 | 80 |

The cascade reduces median wall time about 14% and estimated usage energy about
13% locally, at a 0.30-point OOF accuracy cost. It uses more peak RAM than the NB
control. The LSTM saves more resources but loses 3.12 accuracy points. These
short local runs do not establish an official impact or ranking improvement.
`reports/current_comparison.json` combines scores, resource measurements,
limitations and the next-step recommendation. The final nested decision selector
and soft vote produce identical artifacts; their separate timing series are not
independent replications of different models. All 22 locked unit tests pass,
and the artifact verifier checks all seven decision entry points offline.

The next escalation should address the six-language coverage gap, not increase
recurrent depth automatically. Review training-inner OOF errors for vocabulary
coverage and semantic intent, then freeze a small experiment comparing a
language-balanced training loss or a compact general multilingual pretrained
encoder fine-tuned only on the supplied data. General pretraining provenance
must be checked, and no checkpoint already trained for safety/moderation should
be used. A larger model should advance only after both grouped validation and
full-process resource measurements justify it. Keep the 3,713-row strict subset
for one frozen final decision; continued reuse of outer CV remains adaptive
research. These future experiments are not implemented or scored in this round.

Server-ready entry points and weights are `eval_nb16_audited.py` with
`models/nb16_audited.joblib`, `eval_decision_ensemble.py` with
`models/decision_ensemble.joblib`, and `eval_decision_cascade.py` with
`models/decision_cascade.joblib`. Include `decision_models.py`, `data_protocol.py`,
`safety_features.py`, `my_eval.py` and the selected entry point as code, together
with `pyproject.toml` and `uv.lock`; upload the matching ignored weights separately.
All execute offline on CPU; PyTorch and CodeCarbon are training/measurement
dependencies and are not imported during their inference. Code is not committed
or submitted automatically. `AGENTS.md` requires confirmation for each action.

## Classical baseline experiments (historical exploratory workflow)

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
