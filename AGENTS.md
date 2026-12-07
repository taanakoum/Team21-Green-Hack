# Instructions for coding agents

This repository is a team's entry to the Green AI Hack LLM safety challenge: classify prompts as safe (`0`) or unsafe (`1`) as accurately as possible, with the lowest possible environmental impact at inference time.

## Read the participant guide

Read <https://docs.greenaihack.org/llms.txt> before you change how the project is built, run or submitted. It indexes a Markdown copy of every page, and <https://docs.greenaihack.org/llms-full.txt> has all of them in one file. Trust the guide over your own memory: the CLI, rules and scoring are specific to this event. `README.md` describes the dataset and this repository.

## Use the `greenaihack` CLI

Every command and option is listed in the CLI cheat sheet: <https://docs.greenaihack.org/cli/index.md>. Run the CLI as `uvx greenaihack@latest <command>` from the repository root, so it is always up to date, and add `--help` after any command for its options. To parse the output, add `--json` to `status` or `results`.

## Always ask before submitting

- Never run `greenaihack submit`, including `submit --resume`, without the user's explicit confirmation for that submission. Before asking, show the commit, script, models and experiment name you would submit. A confirmation covers one submission, not later ones.
- Evaluations run on a few shared GPU machines for all teams, and every successful submission appears on the public leaderboard.
- `status`, `logs` and `results` only read existing submissions: run them freely.
- Let the user run `greenaihack register` and `greenaihack login`. They ask for team passwords and event secrets, which you must never handle, store or print.
- Ask before you commit, push, or rewrite Git history: teammates share this repository.

## Respect the challenge rules

- Train or fine-tune only on the provided training set. Pretrained models are allowed unless they were already trained for this task, for example off-the-shelf safety, guard, moderation or toxicity classifiers. Public data is fine for general pretraining only.
- Never try to read or infer the hidden test labels, tamper with energy measurements, or access other teams' resources. Cheating disqualifies the team.
- When a rule is unclear, stop and suggest that the user asks the organizers on Slack before submitting.

## Meet the evaluation contract

The evaluation checks out the committed code, restores the model weights, installs dependencies with `uv sync --locked`, and runs the script from the repository root (`my_eval.py` unless the user chooses another one).

- Read the test inputs only from the CSV at the path in `GREENAIHACK_TEST_DATA`, which has `id` and `text` columns and no labels. Texts can span several lines.
- Write `predictions.json` at the repository root as `{"predictions": [...]}`: exactly one `0` or `1` per row, in CSV order, at most 5 MB.
- The evaluation machine has one NVIDIA L4 GPU (24 GB) and **no internet access**. Load every model from `models/`, never from the Hugging Face Hub or another download. Run locally with `HF_HUB_OFFLINE=1` to catch hidden downloads.
- To use the GPU, `uv.lock` must contain a CUDA-enabled build (for example of PyTorch, see <https://docs.astral.sh/uv/guides/integration/pytorch/>). Dependencies cannot be installed at run time. Keep CPU fallbacks working locally, since teammates may not have a GPU.
- Never print predictions or test rows: script output appears in the logs.
- Check that `uv run --locked python my_eval.py` works before suggesting a submission.

## Keep the repository clean

- Manage dependencies with `uv add` and `uv remove`, and commit both `pyproject.toml` and `uv.lock`.
- Keep model weights in `models/` and out of Git; the CLI uploads them at submission time. Don't commit `data/train.csv` or other downloaded data.
- Don't edit `.dvc/`, `.dvcignore`, `.gitlab-ci.yml` or the DVC remote settings: the submission system uses them. Change `greenaihack.json` only when the user asks, for example to set default script or models.
- Don't add `.gitignore` rules for folders under `models/` (such as `/models/*/`): DVC then can't find the submitted models and the evaluation runs without them.
- Never commit secrets, tokens or `.env` files.
- Teammates may use macOS, Linux or Windows: keep paths and commands portable.
