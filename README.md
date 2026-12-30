<div align="center">

# DPER

**Decision-Preserving Evidence Refinement**  
*Budgeted kernel inference for bankruptcy and financial distress screening*

[Quick start](#quick-start) · [Data](#data) · [Method](#method) · [Experiments](#experiments) · [Validation](#validation) · [Outputs](#outputs)

`Python 3.12`  ·  `PyTorch 2.7.1`  ·  `CPU tested`  ·  `15 numerical and integration tests`

</div>

---

DPER ranks firms under a limit on the number of historical nodes a query may visit. A shared encoder maps financial ratios and their missingness indicators into a common space. Two class-specific ball trees bound the score obtained by evaluating every historical record. The model spends additional computation on intervals that cross the screening threshold or remain too wide.

**Interpretation.** The interval measures approximation error relative to the fitted model. It does not quantify uncertainty about whether a firm will fail. An unresolved interval calls for further review even when its midpoint falls below the threshold.

## Quick start

Run commands from the directory containing `run.py`. The following environment matches the CPU experiments. Use a fresh virtual environment and an unused output path for each run.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 pyarrow==25.0.1 numba==0.63.1 llvmlite==0.46.0 threadpoolctl==3.6.0
python -m unittest -v test_dper
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The tests run offline without the research datasets. Numba compiles the traversal on its first call. For GPU training, install the corresponding CUDA build of PyTorch and pass `--device cuda`. The tree and the traversal run on the CPU.

**First experiment.** This short run reads the UCI archive directly, fits each development fold and exports a calibrated checkpoint for each fold. The fixed test set stays reserved.

```bash
mkdir data
curl -fL "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip" -o data/uci.zip
python run.py fit --task pl --data data/uci.zip --folds 5 --teacher-epochs 3 --epochs 2 --save-model --out runs/pl-short
```

The first fold writes its row-level output to `runs/pl-short/fold-1/seed-11/predictions.csv`. Use `python run.py fit --help` to inspect the training and inference controls.

## Data

| Task | Source and required input | Outcome | Records | Positive |
|:---|:---|:---|---:|---:|
| PL | [UCI Polish companies bankruptcy data](https://doi.org/10.24432/C5F600) · `5year.arff` or its UCI ZIP | One-year bankruptcy, `class` | 5,910 | 410 |
| V4 | [V4FinBench on Kaggle](https://www.kaggle.com/datasets/sebastiantomczak10/v4-group-corporate-bankruptcy/data) · `company_years_h2.parquet`, version 6 | One-year composite financial distress, `main_label` | 996,500 | 3,054 |

Place the V4 file at `data/company_years_h2.parquet`. The benchmark's one-year task uses the `h2` filename. The two outcomes have different definitions. Fit a separate model for each source. The archive contains source code and documentation only.

<details>
<summary><strong>Input columns and file integrity</strong></summary>

The manuscript specifies seven ratios without listing their field names. The defaults below pair comparable quantities across the two sources. Pass exactly seven field names to `--columns` to use another documented selection. The order of the fields determines the order of encoder inputs.

| Financial quantity | PL | V4 |
|:---|:---|:---|
| Net profit / total assets | `Attr1` | `Net_profit/total_assets` |
| Total liabilities / total assets | `Attr2` | `Total_liabilities/total_assets` |
| Working capital / total assets | `Attr3` | `Working_capital/total_assets` |
| Current ratio | `Attr4` | `Current_assets/short_term_liabilities` |
| Retained earnings / total assets | `Attr6` | `Retained_profit/total_assets` |
| EBIT / total assets | `Attr7` | `EBIT/total_assets` |
| Quick ratio | `Attr46` | `Current_assets-inventories/short_term_liabilities` |

Each run records the input SHA-256 digest in `config.json`. The files used in the experiments had these digests.

```text
17377929aa0b204bbf957e56462cf827c19fe4e2ce89f27dfbc77f9ea2bb16c9  uci.zip
cb3f6f250ac46bd8d18e9a222f489fe8ee3e396fcec18959f5a0ef8e8169b2fc  5year.arff
e9fa1b9cb51ea03f3f2582d08674d7b5039e32fb049363f8f2aa12e4dfc76eeb  company_years_h2.parquet
```

</details>

### Partition protocol

Split seed 42 assigns five outer folds. PL stratifies records by outcome. V4 stratifies firms by country and keeps every year of a given `emis_id` together. Fold 0 stays outside all development runs. For fixed evaluation, folds 2–4 train the encoder and populate the index. Fold 1 supplies two disjoint sets for model selection and calibration. Fold 0 supplies the final assessment.

| Input | Fit | Selection | Calibration | Test | Test positives |
|:---|---:|---:|---:|---:|---:|
| PL | 3,546 | 591 | 591 | 1,182 | 82 |
| V4, all 187,805 firms | 595,940 | 99,941 | 100,069 | 200,550 | 611 |
| V4, 5,000 firms | 15,718 | 2,693 | 2,863 | 5,211 | 14 |

The V4 split assigns entire firms. Their histories differ in length, so the full test set has 1,250 more rows than the 199,300 reported in Table 1. The positive count agrees. Original firm assignments were unavailable. The split evaluates transfer to unseen firms, without a chronological holdout.

For five-fold development evaluation, each fold assesses one fifth of the remaining pool. Within the other four fifths, 75% of the units fit the model, 12.5% select the epoch and 12.5% calibrate the score. The V4 subset option draws firms without replacement within each outer fold before resampling. Of the 5,000 selected firms, 4,000 enter development and 1,000 remain reserved.

## Method

### 1 · Learn a shared representation

Under the default robust policy, training-fold medians impute missing entries. Each ratio is centered at its median, scaled by its interquartile range divided by 1.3489795 and clipped to $[-5,5]$. A zero interquartile range falls back to the standard deviation, then to one. The alternative standard policy uses the training mean and standard deviation. Seven mask bits identify missing entries. The encoder uses two GELU hidden layers and an $L_2$-normalized output of dimension 32.

$$
14 \longrightarrow 128 \longrightarrow 128 \longrightarrow 32
$$

A frozen teacher supplies a label and a margin on each current mini-bank. The student starts from the teacher weights. The sampler excludes all firms in the query batch, draws records by class without replacement and samples a budget uniformly from the training grid. Queries follow empirical prevalence, so their importance weights equal one.

$$
\mathcal L = \mathcal L_{\rm BCE} + \lambda \mathcal L_{\rm keep} + \beta \mathcal L_{\rm score}.
$$

Only correct teacher decisions contribute to the hinge loss. The Bernoulli KL term compares the midpoint with the student's detached exhaustive probability. Discrete tree partitions and traversal choices stay fixed during differentiation. Gradients reach the encoder through centroids, active radii and interval intersections. The next update builds a fresh tree.

### 2 · Bound the exhaustive score

For class $c$, let $S_c$ denote mean Gaussian similarity and $\pi$ the positive fraction in the fitting set. A node contributes in proportion to its share of the class. The triangle inequality bounds each kernel term using the node center and maximum radius. Intersecting successive sums gives nested bounds $L_c \le S_c \le U_c$.

$$
p_{\rm full} = \frac{\pi S_1}{\pi S_1 + (1-\pi)S_0},
\qquad
p^- = \frac{\pi L_1}{\pi L_1+(1-\pi)U_0},
\qquad
p^+ = \frac{\pi U_1}{\pi U_1+(1-\pi)L_0}.
$$

Each traversal counts both roots and two children per split. A pair of class-specific priority queues selects the eligible node maximizing $U_{1-c}(u_g-l_g)/2$. The deep path keeps the original query embedding and the current frontier. Exhaustive scoring runs separately in bounded memory blocks during evaluation.

### 3 · Calibrate and decide

The independent calibration set fits a positive-slope logistic transformation $G$ to the exhaustive scores. The same map transforms both endpoints. With $[a,b]=[G(p^-),G(p^+)]$ and $s=(a+b)/2$, the score satisfies

$$
|s-G(p_{\rm full})| \le (b-a)/2.
$$

| Output | Condition | Meaning |
|:---:|:---|:---|
| `1` | $a \ge \tau$ | The exhaustive score reaches the threshold. |
| `0` | $b < \tau$ | The exhaustive score lies below the threshold. |
| `-1` | $a < \tau \le b$ | The interval leaves the decision unresolved. |

The threshold is the lowest representable cutoff that limits the calibration false-positive rate to 1%, including score ties. The cutoff comes from the terminal-budget midpoints. Nested intervals ensure that any earlier resolved decision stays on the same side at the terminal budget. The implementation checks the routed calibration FPR separately. The test FPR can differ from the calibration FPR.


## Experiments

### Training configuration

| Parameter | PL | V4 |
|:---|---:|---:|
| Initial / maximum node visits | 32 / 512 | 32 / 1,024 |
| Kernel bandwidth $h$ | 0.35 | 0.25 |
| Width limit $\epsilon$ | 0.08 | 0.06 |
| Preservation coefficient $\lambda$ | 0.30 | 0.60 |
| Consistency coefficient $\beta$ | 0.10 | 0.10 |
| Maximum margin $\delta_0$ | 0.02 | 0.02 |
| Query batch / mini-bank cap | 256 / 2,048 | 256 / 2,048 |
| Teacher epochs / student maximum / patience | 30 / 100 / 15 | 30 / 100 / 15 |

AdamW uses a learning rate of 0.001 and weight decay of 0.0001. Gradient norms are clipped at 5. The teacher's raw threshold is fixed on the selection split before student training. The student checkpoint maximizes selection AP under the node cap. Calibration follows checkpoint selection. The software defaults to a single training seed, 11.

**Development runs.** These commands reproduce the final five-fold checks with a short schedule. Use the options in the validation table to compare stopping policies. Specify a different output directory for every configuration.

```bash
python run.py fit --task pl --data data/uci.zip --folds 5 --seeds 11 --teacher-epochs 3 --epochs 2 --out runs/pl-cv
python run.py fit --task v4 --data data/company_years_h2.parquet --firms 5000 --folds 5 --seeds 11 --teacher-epochs 3 --epochs 2 --out runs/v4-cv
```

**Fixed holdout.** Omitting `--folds` evaluates a single reserved test partition. The five training seeds share this partition. The second command reproduces the V4 subset check. The third inspects the full V4 assignment without training.

```bash
python run.py fit --task pl --data data/uci.zip --seeds 11 23 37 53 71 --save-model --out runs/pl-fixed
python run.py fit --task v4 --data data/company_years_h2.parquet --firms 5000 --teacher-epochs 3 --epochs 2 --save-model --out runs/v4-subset
python run.py fit --task v4 --data data/company_years_h2.parquet --splits-only --out runs/v4-partitions
```

**Full V4 training.** The following command uses every eligible training firm. The exhaustive audit compares 200,550 test queries with 595,940 bank rows, approximately 119.5 billion pairs per seed. Blocking limits peak memory while retaining the full computational cost. The validation results below use the smaller V4 panel.

```bash
python run.py fit --task v4 --data data/company_years_h2.parquet --seeds 11 23 37 53 71 --save-model --out runs/v4-fixed
```

### Stopping policies

The initial trigger is identical across policies. A query continues when $a < \tau \le b$ or $b-a>\epsilon$. The policy determines when that condition is checked again.

| `--stopping` | Checks after the light path |
|:---|:---|
| `cap` | Continue every triggered query to the access cap or full expansion. |
| `split` | Check after each two-child expansion. |
| **`budget`** | Check at the next training budget, doubling visits up to the cap. This is the default. |

The manuscript describes both a fixed deep path and termination once the conditions hold. The `budget` policy is an implementation choice that aligns inference checks with the training grid. All three policies share the same priority rule and maximum access budget.

## Validation

### Five-fold development results

Each comparison used the same development folds and seed 11, with three teacher epochs and two student epochs. PL contributed 4,728 out-of-fold rows with 328 positives. The V4 subset contributed 21,274 out-of-fold rows with 68 positives. Values are unweighted fold means. AP includes the sample standard deviation across folds. MAE measures the absolute difference between the interval midpoint and the exhaustive calibrated probability.

| Task | `--scaling` | `--stopping` | AP (%) ↑ | Visits ↓ | MAE ↓ | Flip (%) ↓ |
|:---|:---|:---|---:|---:|---:|---:|
| PL | standard | cap | 28.272 ± 4.704 | 289.45 | 0.005349 | 0.0000 |
| PL | robust | cap | 33.365 ± 6.806 | 512.00 | 0.002955 | 0.1480 |
| PL | robust | split | 33.404 ± 6.821 | 215.97 | 0.019536 | 0.1269 |
| **PL** | **robust** | **budget** | **33.180 ± 6.797** | **251.95** | **0.012053** | **0.1480** |
| V4 subset | standard | cap | 3.451 ± 0.534 | 84.95 | 0.000708 | 0.0048 |
| V4 subset | robust | cap | 5.202 ± 3.040 | 143.14 | 0.002333 | 0.1585 |
| V4 subset | robust | split | 5.472 ± 2.966 | 61.67 | 0.003409 | 0.1538 |
| **V4 subset** | **robust** | **budget** | **5.481 ± 2.962** | **66.61** | **0.003082** | **0.1538** |

Three observations motivated the changes.

1. Extreme ratios compressed the central half of several standardized fields. Median and interquartile scaling increased mean AP on both tasks. PL then reached the full node cap on every query.
2. Checking the stopping criteria after each split reduced mean visits on both tasks. The midpoint error increased as the intervals widened.
3. Checking at budget boundaries reduced midpoint error relative to per-split checks, with additional visits. PL AP decreased by 0.224 percentage points and V4 AP increased by 0.009 points. Bold rows indicate the selected policy.

**Interval audit.** Each of the 26,002 final out-of-fold intervals contained the corresponding exhaustive score within numerical tolerance. Of 104 unresolved PL rows, 7 midpoint flags disagreed with the exhaustive decision. Of 438 unresolved V4 rows, 33 disagreed. There were no disagreements among resolved decisions. Repeated development comparisons inform policy choice, so the reserved holdout is reported separately.


### Reserved holdout results

| Task | Training | AP (%) | AUROC (%) | Calibration FPR (%) | Test FPR (%) | Flip (%) |
|:---|:---|---:|---:|---:|---:|---:|
| PL | 30 teacher epochs, up to 100 student epochs, 5 seeds | 35.800 ± 2.396 | 81.638 ± 1.190 | 0.909 | 1.982 ± 0.573 | 0.169 ± 0.261 |
| V4 subset | 3 teacher epochs, 2 student epochs, seed 11 | 9.170 | 80.291 | 0.981 | 0.924 | 0.595 |

PL statistics summarize five runs on the same 1,182 records. Their dispersion reflects training randomness. The V4 subset has only 14 positive test cases in 5,211 rows. Its single-run AP is sensitive to the ranks of individual cases. The PL calibration constraint held for each seed, while the observed mean test FPR was 1.982%.

These measurements characterize this implementation. The manuscript reports AP of 68.35% on PL and 28.72% on full V4. The present runs do not establish those values. Feature identities, original row assignments and the training environment affect comparability. The V4 runs also differ in scale and training duration.

## Outputs

Each experiment preserves its input digest, configuration, seeds, package versions and row assignments. Input row numbers start at zero.

| Location relative to `--out` | Contents |
|:---|:---|
| `config.json` | Input identity, fields, parameters and runtime |
| `runs.csv` and `summary.json` | Run-level metrics, within-seed fold dispersion, across-seed dispersion and audit counts |
| `holdout/` or `fold-k/` | `rows.npz` and `sizes.json` for fitting, selection, calibration and assessment |
| `seed-s/training.csv` under each partition | Three loss terms, selection AP and average visits by epoch |
| `seed-s/metrics.json` | Selected epoch, operating point, ranking, agreement, cost and optional timing |
| `seed-s/predictions.csv` | Per-row outcomes, scores, interval endpoints, flags, triggers, node counts and exhaustive scores |
| `seed-s/model.pt` | Optional encoder, preprocessing state, calibration, bank embeddings, labels and keys |

**Metric definitions.** AP and AUROC use continuous scores. Recall@Top5% uses the highest-scoring $\lceil0.05n\rceil$ records with stable input order for ties. Precision-dependent metrics use the binary midpoint flag `score >= threshold`. The separate `decision` column retains the unresolved state. Flip compares the midpoint flag with the exhaustive flag at the same cutoff. The Brier column scales mean squared probability error by 100. JSON values for AP, recall, FPR, Flip and unresolved rate are fractions.

**Computation.** GMAC counts encoder matrix products plus one embedding-length dot product per visited node, in billions. It excludes heap maintenance, scalar functions and data movement. The optional `--timing` flag measures single-query wall time with 100 warm-up calls and 1,000 measured calls, including encoding, host transfer, traversal and output. CUDA measurements synchronize the device and record peak allocated GPU memory. Latency depends on hardware and thread settings.

### Score previously unseen firms

```bash
python run.py score --checkpoint runs/pl-short/fold-1/seed-11/model.pt --data data/new_cases.csv --out runs/new_scores.csv
```

A CSV must include the seven named training fields. Empty values and `?` mark missing entries. V4 also requires `emis_id` and rejects firms already present in the bank. PL lacks stable firm identifiers, so callers must supply disjoint cases. Outputs preserve the CSV row order. The scoring path only evaluates visited nodes. Keep checkpoints with the study data because they include training embeddings, labels and identifiers.

## Implementation map

| File | Responsibility |
|:---|:---|
| [`data.py`](data.py) | Source schemas, firm grouping, folds and leakage checks |
| [`tree.py`](tree.py) | Class-conditional ball trees and differentiable geometry |
| [`routing.py`](routing.py) | Evidence bounds, priority queues, stopping policies and decisions |
| [`model.py`](model.py) | Encoder, kernel scoring, teacher, student and objective |
| [`evaluation.py`](evaluation.py) | Monotone calibration, threshold selection, paired audit and timing |
| [`run.py`](run.py) | Experiment orchestration, exports, checkpoint loading and CSV scoring |
| [`test_dper.py`](test_dper.py) | Numerical, gradient, partition and integration tests |

### Verification

The test suite compares heap selection with a direct frontier search, checks every even budget on a small tree and tests exact recovery at full expansion. It also checks finite-difference gradients, tied thresholds, exclusion of same-firm records, fold isolation and checkpoint round trips. Each research run checks containment with absolute tolerance $2\times10^{-9}$ and records any resolved disagreements.

### Data and benchmark citations

- M. Zięba. [Polish companies bankruptcy data](https://doi.org/10.24432/C5F600). UCI Machine Learning Repository.
- M. Zięba, S. K. Tomczak and J. M. Tomczak. [Expert Systems with Applications, 58, 93–101](https://doi.org/10.1016/j.eswa.2016.04.001), 2016.
- M. Kostrzewa et al. [V4FinBench](https://arxiv.org/abs/2605.10896v2), 2026. [Benchmark code](https://github.com/genwro-ai/V4FinBench) · [Data distribution](https://www.kaggle.com/datasets/sebastiantomczak10/v4-group-corporate-bankruptcy).
