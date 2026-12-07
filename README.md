# credit-card-fraud-detection

Kaggle [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): predict which card transactions are fraudulent. **Final rank: 21 of 3,768 teams** (top 0.6%), private leaderboard ROC-AUC 0.94966.

The data is synthetic: 699,960 labelled training rows and 299,984 test rows, 24 features (amount, merchant category, card age, device, VPN use and so on), 1.7% fraud. Submissions were scored by ROC-AUC.

## Approach

| Step | Best CV AUC | Idea |
|---|---|---|
| Baselines | 0.9469 | LightGBM, XGBoost and CatBoost on the raw columns |
| Understand the signal | 0.9477 | Depth-2 trees beat deep ones: the signal is additive plus a few pairs |
| Exploit the generator | 0.9495 | Leak-free target encoding of exact values, EBMs, stacking |
| Digit-level encoding | 0.9509 | Target-encode digit prefixes, GLM boost, restack |

**How the data was generated.** The rows are synthesized from a 20,000-row [original dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026), and 85 to 100% of the values in each column are copied from the original's value pool. Exact values repeat a lot (43k distinct account balances for 700k rows), so target encoding them adds signal, provided it is computed in nested folds so no row sees its own label.

**Digit prefixes.** The generator writes each row as text, digit by digit, and the label leaves traces in those digits. A value such as `42.86` gives the keys `4`, `42`, `42.`, `42.8` and `42.86`, plus suffix keys (cents, last digit), each target-encoded in-fold. This was the largest single gain: XGBoost went from 0.94887 to 0.95019.

**GLM boost.** A logistic regression on these encodings, then a 4-leaf LightGBM that starts from its logit and learns corrections. At 0.95052 it was the best single model.

**Stacking.** A logistic regression on the logits of the out-of-fold predictions. The final stacks also take out-of-fold predictions that other competitors published (credited in the scripts under `member-pool/`) and GPT-2 models trained on the rows written as text. Fully converging the stacker mattered: scikit-learn's default tolerance stopped it far from the optimum.

### Best single models (5-fold out-of-fold AUC)

| Model | AUC |
|---|---|
| GLM boost, target and digit encodings | 0.95052 |
| XGBoost depth 2, target and digit encodings | 0.95019 |
| Logistic regression, target and digit encodings | 0.94984 |
| EBM, target and digit encodings | 0.94983 |
| LightGBM depth 2, raw columns | 0.94767 |
| Spline logistic regression | 0.94482 |
| MLP with embeddings | 0.94234 |

### Final submissions

| Submission | Public | Private |
|---|---|---|
| Own stack averaged with two public stacks (davutkursun, dhananjayk2609), selected | 0.95311 | 0.94966 |
| Own stack v13, selected | 0.95327 | 0.94963 |
| A public notebook's blend (areebbb), not selected | 0.95799 | 0.94608 |

Cross-validation ranked the stack versions v8, v12 and v13 in the same order as the private leaderboard. Public scores did not. The public blend in the last row would have ranked about 1,786th on the private board.

The full experiment log, including what did not work and the leak checks, is in [docs/experiment-log.md](docs/experiment-log.md).

## Layout

```
notebooks/        first baselines (random forest, gradient boosting, XGBoost)
lib/              shared code: data loading, fixed folds, leak-free target encoding, stacker lab, mixed model
features/         cached encodings per fold (target, digit prefixes, joint keys, counts)
models/           level-1 models (GBDTs, GLM boost, EBM, spline LR, MLPs, mixed model)
language-model/   GPT-2 members: local training, fine-tuning experiments, the Kaggle TPU notebooks
member-pool/      builds the pool of out-of-fold and test predictions the stack is trained on
stacking/         stackers, final builds and the submission writer; lab/ holds stacker experiments
tenfold/          10-fold variant of the pipeline (other seed), for decorrelated members
analysis/         leak hunt, zero-fraud zones, drift and residual scans, leaderboard simulation
scripts/          batch runs
docs/             experiment log, early results table
```

Data, caches, predictions and logs go to `work/` and are not in the repo.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and a CUDA GPU for the larger models.

```sh
uv sync
mkdir -p data work/submissions
uv run kaggle competitions download -c playground-series-s6e11 && unzip playground-series-s6e11.zip -d data
export PYTHONPATH=$PWD/lib
```

The digit-key features also use the original dataset: put `credit_card_fraud_2026.csv` in `work/original/`. Then:

```sh
.venv/bin/python features/cache_te.py
.venv/bin/python features/cache_digit.py
.venv/bin/python features/cache_digit2.py
.venv/bin/python models/train_glmboost.py glmboost2_C0.003 0.003 cache_te,cache_digit,cache_digit2
.venv/bin/python models/train_xgb_te.py xgb_te_digit12 1 1 digit digit2
.venv/bin/python models/train_ebm.py ebm_digit2 '{"outer_bags":4,"max_bins":512,"learning_rate":0.03,"interactions":20,"te":"digit2"}'
.venv/bin/python stacking/stack.py
.venv/bin/python stacking/make_submission.py stack    # writes work/submission.csv
```

These are the main members of the 0.9509 stack; `docs/results.tsv` lists the other runs and their scores. The final stacks also need the public prediction banks, which the `member-pool/` scripts expect under `work/external/`.

## Credits

`language-model/lm_member.py` is adapted from megayak's target-first GPT-2 member, and the Kaggle TPU notebooks are forks of mojjeed's GPT-2 storyteller notebook. The public out-of-fold banks in the pool come from other competitors, named in the `member-pool/` scripts.
