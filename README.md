# LLM safety: EcoWarriors

Green AI Hack entry: classify prompts sent to an LLM as safe (`0`) or unsafe (`1`). Prompts are in English, German, Spanish, French, Italian or Dutch. Participant guide: <https://docs.greenaihack.org>.

## Strategy

Ranking score = accuracy × (1 − GWP / GWP_ref), and GWP_ref is 1 g CO2-eq. Even a 15 s GPU run emits only about 0.03 g, so impact scores are all between 0.96 and 0.999 and **accuracy decides the ranking**. On the leaderboard, one accuracy point is worth about 6 s of GPU run time.

So we fine-tune a pretrained multilingual encoder, which reaches about 90% on our grouped validation split against about 83% for TF-IDF models. We then make its inference as cheap as possible:

| Optimisation | Where |
|---|---|
| Pure-torch encoder (no `transformers` import at run time) | `encoder.py` |
| Torch import, CUDA initialisation and weight loading in a background thread while the CSV is read and tokenized | `my_eval.py` |
| Vocabulary pruned to the tokens used in training (embeddings are most of the weights) and stored in fp16 | `train.py`, `encoder.py` |
| Weights loaded straight to the GPU, with no random initialisation | `encoder.load_model` |
| Length-sorted, token-budget batches (almost no padding), fp16 on the L4 GPU | `my_eval.py` |
| Bytecode precompiled during the (unmeasured) install | `pyproject.toml` |
| Optional TF-IDF blend, kept only if it adds at least 0.5 points on validation | `train.py` |

## Files

| File | Purpose |
|---|---|
| `my_eval.py` | Submission script (GPU fp16, CPU fallback, fully offline) |
| `encoder.py` | BERT/XLM-R classifier shared by training and inference |
| `train.py` | Fine-tuning: grouped 90/10 validation, epoch choice, 100% refit |
| `train_colab.ipynb` | Runs `train.py` on a free Colab T4 GPU |
| `measure.py` | Local CodeCarbon measurement of a full `my_eval.py` run |
| `test_pipeline.py` | Tests, including exact agreement with Hugging Face on BERT and XLM-R |

## 1. Set up

```bash
uv sync --locked
curl -fsSL -o data/train.csv https://greenaihack-datasets.s3.fr-par.scw.cloud/llm-safety/v1/train.csv
uv run --locked python -m unittest -v test_pipeline
```

`uv.lock` pins `torch 2.14.1`: the CUDA 12.6 build on Linux x86_64 (the L4 evaluation machine), PyPI builds elsewhere. Don't commit `data/train.csv`.

## 2. Train (not scored, so use a GPU)

Open `train_colab.ipynb` in Google Colab with a T4 GPU and upload `encoder.py` and `train.py`. Unzip the downloaded `safety_model.zip` at the repository root. It contains `models/safety_model/` and `reports/training_report.json`.

On a machine with a GPU you can run it directly:

```bash
uv run python train.py                                            # MiniLM-L12 (default)
uv run python train.py --base FacebookAI/xlm-roberta-base --lr 3e-5 --epochs 3
uv run python train.py --validate-only                            # skip the 100% refit
```

Only general pretrained encoders are allowed as bases, never safety, moderation or toxicity classifiers. Fine-tuning uses only `data/train.csv`. Keep a larger model only if its validation accuracy is at least about 1 point higher.

## 3. Check locally

```bash
HF_HUB_OFFLINE=1 uv run --locked python my_eval.py           # data/sample.csv -> predictions.json
uv run python measure.py --data artifacts/val.csv            # time, energy, accuracy if labelled
```

`artifacts/val.csv` measures true accuracy only for a `--validate-only` model. After the refit, the model has seen those rows in training.

## 4. Submit

Commit the code, `pyproject.toml` and `uv.lock`. Weights stay out of Git: `.gitignore` covers `models/**`.

```bash
uvx greenaihack@latest submit --script my_eval.py --model models/safety_model --name <experiment-name>
uvx greenaihack@latest status <id> --wait
uvx greenaihack@latest results <id> --json > reports/server_<experiment-name>.json
```

Results are kept for 7 days, so save them with `--json`.

## Options in `models/safety_model/config.json`

- `threshold`: decision threshold on the logit (default `0.0`).
- `blend`: `{"weight": w, "file": "blend.joblib"}` or `null`. Set by `train.py`.
- `decision: "balanced"` labels the top 50% most-unsafe rows as unsafe, using the stated 50/50 test balance. It is off by default. **Ask the organizers on Slack before enabling it.**

Previous experiments (linear models, CNN, LSTM, cascades, frozen MiniLM) remain in Git history up to commit `34b87da`.
