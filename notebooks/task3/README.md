# Task 3 - Monthly Spending Prediction: reconstructing missing inputs

## 23 November 2026 update — validated quantile blend

Optuna selected a **75% weighted LightGBM quantile mixture / 25% existing
`reconstruct_triangle`** blend after 14 trials. Both use the same row-level
monetary reconstruction. The LightGBM model uses pinball loss for lower
quantiles and L1 for the median, in THB-equivalent terms through
`sample_weight=scale`. Both restore the original currency scale once.

| Procedure | MAE on reserved Train (THB) | NMAE score |
| --- | ---: | ---: |
| Existing `reconstruct_triangle` | 2,840.00 | 0.787495 |
| Selected 75/25 blend | **2,824.44** | **0.788413** |

The 20,800 scoring rows were reserved during the search. The NMAE gain was
**0.000918**, with a fixed-prediction paired interval **0.000347–0.001461**.
The result compares against the repository's reconstruction baseline. Its
split differs from the earlier CatBoost-blend CV and overlaps historical
development data. The [validation record](optuna_validation_20261123.json)
contains the Train hash, settings and earlier reference iteration budgets.

After installing [Task 3 requirements](requirements.txt), refit with:

```powershell
.\.venv\Scripts\python.exe notebooks/task3/task3_optuna.py --publish
```

The script checks Train against the validation record, refits before opening
Test, checks the template IDs and writes the Task 3 CSV. A run also stores the
previous CSV, model and trace in a timestamped ignored directory. Omit
`--publish` to generate a local candidate only. The notebook below still
reproduces the prior reconstruction baseline. Its export is saved separately
from the team CSV. The exported blend changed 13,011 of 25,889 values.
The refitted histogram component reproduced the previous CSV to the export
precision, and reloaded models reproduced the new blend. Kaggle performance
for the new blend is unmeasured.

**ภาษาไทย:** รุ่นผสมลด MAE บนชุดกันไว้ 15.56 บาท และเพิ่ม NMAE 0.000918
จึงนำมา refit บน Train ทั้งหมด ใช้สคริปต์ข้างบนเพื่อสร้างไฟล์ทีม รุ่นก่อน
และ validation ของรุ่นก่อนยังเก็บไว้ครับ

## Historical reconstruction baseline

## English

Predict next-30-day spending (`spending_30d`) in THB. Use one
[notebook](task3.ipynb) with separate English/Thai explanations and code cells.
Selected model: **`reconstruct_triangle`**, OOF MAE **2,768.80 THB**, NMAE score **0.791283**.
Compared with the previous 67-feature model on identical folds, MAE falls
**0.920%** (from 2,794.51 THB). These are local CV results, not Kaggle scores.

### Setup and input data

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt
```

Open the notebook using the repository's `.venv` kernel and run every cell in order.
Inputs: `data/task3/data/raw/train.csv`, `test.csv`, `datacard.txt`, and the versioned
`submissions/sample_submission.csv`. Obtain raw data from the course Kaggle competition.
No additional dataset or production dependency is needed for this round.
Raw data, diagnostics and trained models are ignored by Git.

- Train: 104,000 labeled rows; Test: 25,889 rows; 32 original numeric predictors.
- Zero spenders: **48.12%**. Target median 79.44 THB, mean 10,497.04 THB,
  observed maximum 300,000 THB. Average original-feature missing share: 5.82%.
- Histogram boosting handles remaining NaN natively. Undefined ratios remain NaN.
  Player ID, target and CV strata never enter the feature matrix.

### What changed: recover inputs from a verified relationship

The prior model uses 67 features: 32 supplied predictors, 12 earlier transformations
(missing count, playtime, ratios, differences and input logs), and 23 monetary
reference/interaction features. It remains the unchanged reference candidate.

On **86,961 complete Train rows**, the following relationship holds with
maximum absolute numeric residual **1.46e-11 THB**:

```text
H = historical_spending
A = avg_transaction_value
T = total_transactions
H = A * max(T, 1)
```

This is an empirical relationship in the supplied dataset, not a claim about
general real-world transactions. The notebook asserts it on complete Train rows
before enabling reconstruction.

Recover only missing predictor values from other observed values in the same row:

| Missing input | Rule | Train values recovered |
| --- | --- | ---: |
| History H | A * max(T, 1), if A and T are observed | 5,354 |
| Average value A | H / max(T, 1), if H and T are observed | 5,291 |
| Transaction count T | round(H/A), if A>0 and ratio is numerically integral and >1 | 5,268 |

If H/A=1, the original count could be either 0 or 1: leave it missing. Nonintegral,
undefined or unsupported cases also stay missing. Never overwrite an observed value.
Use original inputs for each rule, preserve the original missing-feature count,
and add three binary recovery flags. Recompute monetary reference and interactions
after recovery. The new candidate has **70 features**; baseline still has 67.
No target, fitted population statistic or Test statistic is used in reconstruction.

The reference is the mean of available previous-month spending and history/3;
it still uses fixed scale fallback 1,000 if both are unavailable and floor 1.
Division by 3 remains an engineering heuristic; the datacard does not establish
that history covers exactly three months. Both original money sources are retained.

### Metric and median objective

```text
S3 = 1 / (1 + sum(abs(y_true - y_pred)) / sum(y_true))
```

Higher score is better; on fixed evaluation rows, the ranking equals minimizing
MAE. The optimal conditional point prediction for absolute error is a median.

Keep the zero-mixture construction from the previous model. A histogram-boosting
classifier estimates p=P(Y>0|X). Predict zero if p<=0.5; otherwise interpolate the
positive-spender quantile at alpha=1-0.5/p. Quantile levels are 0.05/0.15/0.30/0.50,
with a zero lower-bound anchor and sorted quantile predictions to avoid crossings.
Classifier loss is log loss; the 0.50 model uses absolute_error and lower quantiles
use pinball loss. This estimates an overall conditional median approximately.

For positive amounts, divide y by the feature-only scale s and fit with sample_weight=s;
multiply predicted quantiles back by s exactly once, before aggregation and scoring:

```text
s * abs(y/s - r) = abs(y - s*r), for s > 0
s * pinball_q(y/s - r) = pinball_q(y - s*r)
```

Thus the weighted normalized objective corresponds to loss in THB, up to a common
weighted-average normalizing constant. Dropping weights changes the objective.
The production target is not log transformed. Input/graph logs do not require an
inverse transform; the historical diagnostic's inverse-log-once contract stays tested.

### Validation design and current results

- Five shared StratifiedKFold folds, shuffle=True, seed 42; 83,200 fit / 20,800
  validation rows per fold. Each of 104,000 rows gets exactly one OOF prediction.
- Strata are zero spenders plus four positive-target quantile bins, used only to
  balance folds. All comparisons use identical outer partitions.
- Keep model family, quantile grid and hyperparameters unchanged: learning rate .05,
  at most 600 rounds, 63 leaves, minimum leaf size 30, L2=1, patience 30, internal
  early-stopping validation fraction .10. Early stopping excludes outer validation.
- Compare separate feature views: scale_weighted (unchanged 67-feature reference)
  and reconstruct_triangle (70 features). Select minimum pooled OOF MAE; reference
  remains eligible. No changes are chosen from Kaggle leaderboard feedback.

| Candidate | OOF MAE (THB) | Pooled NMAE score | Fold MAE std (THB) | Fold score mean +/- std |
| --- | ---: | ---: | ---: | ---: |
| `reconstruct_triangle` **selected** | 2,768.80 | 0.791283 | 140.13 | 0.791336 +/- 0.008782 |
| `scale_weighted` | 2,794.51 | 0.789753 | 141.24 | 0.789808 +/- 0.008754 |

| Fold | Previous MAE | Reconstructed MAE | Selected vs previous MAE reduction |
| --- | ---: | ---: | ---: |
| 1 | 3,015.54 | 2,978.92 | 1.21% |
| 2 | 2,836.29 | 2,827.06 | 0.33% |
| 3 | 2,662.00 | 2,629.27 | 1.23% |
| 4 | 2,689.68 | 2,664.18 | 0.95% |
| 5 | 2,769.04 | 2,744.58 | 0.88% |

Selected model improves MAE in **5/5** paired folds. Baseline OOF predictions
reproduce the previous run's saved predictions within numeric tolerance.
Pooled score uses all OOF absolute errors and total actual spending; it differs
from mean fold score. Fold spread is not a confidence interval on improvement.

Refit only the selected components on all labeled Train (positive rows for amount
models), with each component's round count fixed to its median CV iteration count
and early stopping disabled. Save ordinary scikit-learn models to
`data/task3/models/task3_reconstruction_cv.joblib` and predict Test in original order.

### Other bounded experiments this round

Screened only on folds 1/2, using the same 67-feature baseline and original-THB MAE:

| Two-fold screen | MAE (THB) | MAE reduction vs same-fold reference |
| --- | ---: | ---: |
| `current` | 2,925.92 | 0.000% |
| `payer_weighted63` | 2,926.57 | -0.022% |
| `payer_weighted31` | 2,926.24 | -0.011% |
| `payer_regularized15` | 2,923.81 | 0.072% |
| `calibrated_sigmoid` | 2,925.37 | 0.019% |
| `calibrated_money_sigmoid` | 2,924.92 | 0.034% |
| `direct_scaled_l1` | 2,955.78 | -1.021% |
| `lightgbm31` | 2,924.23 | 0.058% |
| `lightgbm31_blend50` | 2,920.31 | 0.192% |
| `lightgbm15` | 2,915.80 | 0.346% |
| `lightgbm15_blend50` | 2,914.34 | 0.396% |

The table shows pooled MAE over these two equal-size validation folds. Payer weighting,
stronger classifier regularization, sigmoid calibration on an inner held-out subset,
and direct scaled L1 regression did not yield a compelling gain in this screen.
LightGBM L1/quantile with a fixed 50/50 blend gave a smaller improvement. Those methods
were not promoted; they have not been compared on all five folds this round.
LightGBM 4.7.0 was installed locally for screening only, and is not required by the
production notebook. Preliminary arithmetic reconstruction screening was followed by
an identity audit that corrected the count-zero rule and excluded the ambiguous
count inverse before the full CV reported above.

### Insights and limitations for the report

1. **Missing values can hide redundant information.** The dataset's monetary identity
   lets us recover some inputs exactly, rather than infer them from unrelated players.
   Preserve provenance flags and validate boundary cases before applying a formula.
2. **Data quality helped more than the screened model swap.** The final comparison
   changes only input reconstruction/flags while retaining the prior method and folds;
   it does not establish individual feature importance or a causal mechanism.
3. **Currency error remains concentrated.** Zero spenders contribute **32.10%**
   of selected-model OOF absolute error. Players above 10,000 THB are **13.53%**
   of rows and contribute **61.32%** of absolute error. These are residual
   errors, not a measurement of an irreducible error floor.
4. **This is non-nested model-selection CV.** Screening, prior experiments and final
   selection reuse validation data. Post-selection optimism remains; results do not
   guarantee hidden-Test improvement. Random player folds do not test temporal shift.
   The quantile grid and estimated probabilities also approximate the ideal median.
5. **A small team-score gain can be consistent with Task 3 progress.** The local guide
   describes a weighted combination of all five task scores; exact weights are not
   confirmed. The prior Task 3 CV gain (~0.00465) would change an equal-weight team
   score by ~0.00093 if it transferred exactly to hidden Test and other tasks stayed
   fixed. That is an illustrative calculation, not verification of Kaggle weights.

### Team export and checks

Export only `submissions/predictions/task3.csv`, exactly `id,task3`: 25,889 template
IDs with finite nonnegative THB predictions. Original Test row i maps to template
row i by the team's existing convention; the evaluator mapping has not been
independently verified. Keep original player IDs/source rows in a local trace.

The notebook defaults to `BUILD_TRIAL_SUBMISSION=False`. Push Task 3 notebook,
README, tests and CSV on task-task3; open a PR into develop. **The user merges**;
the teammate combines and submits. Other tasks' predictions are unchanged.
No Test fitting/pseudo-labeling, external dataset, pretrained model or AutoML is used.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task3_metric_contracts.py -v
```

**17 dataset-free tests** cover metric/median contracts, raw THB, inverse log and
scale exactly once, weighted L1/pinball equivalence, feature schemas and target/ID
exclusion, missing-source behavior, observed-value preservation, original missing
counts and recovery flags, count zero and the ambiguous/nonintegral count inverse.
Full-run checks independently recompute all 10 candidate/fold results and pooled
metrics, confirm OOF coverage and unchanged baseline, verify hashes/ID order, and
reload the saved model to reproduce exported predictions.

Local diagnostics under `data/task3/outputs/`: `cv_summary.csv`, `cv_fold_metrics.csv`,
`cv_iterations.csv`, `oof_predictions.csv`, `oof_error_groups.csv`, `cv_results.png`,
`test_prediction_trace.csv`, `run_summary.json` and screening in `probability_round/`.
Summary includes parameters, objectives, scale/recovery rules, versions and input hashes.

References: supplied datacard/course instructions;
[Task 1 report example](../task1/README.md), [Task 2 report example](../task2/README.md),
[team export contract](../../submissions/README.md), [project guide](../../doc/PROJECT_GUIDE_TH.md),
[scikit-learn quantile/median regression](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html),
[HGB loss/sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html),
[calibration](https://scikit-learn.org/stable/modules/calibration.html),
[LightGBM objectives](https://lightgbm.readthedocs.io/en/stable/Parameters.html).

## ภาษาไทย

### วิธีทำและผล CV

ทำนายยอดใช้จ่าย 30 วันเป็นบาท ใช้ Train 104,000 แถวและ Test 25,889 แถว
ยังใช้ Notebook เดียว คงโมเดล median เดิมและ 5 folds เดียวกันทั้งหมด
รอบนี้ปรับการเติมข้อมูลที่หาย โดยพบความสัมพันธ์ใน Train ที่ข้อมูลครบ 86,961 แถว:

```text
historical_spending = avg_transaction_value × max(total_transactions, 1)
```

ใช้สูตรเติมเฉพาะค่าที่หายจากอีกสองค่าที่สังเกตได้ ไม่แก้ค่าที่มีอยู่และไม่ใช้ target
กู้ยอดย้อนหลังได้ 5,354 ค่า กู้ค่าเฉลี่ยธุรกรรมได้ 5,291 ค่า
และกู้จำนวนธุรกรรมได้ 5,268 ค่า กรณีย้อนสูตรจำนวนธุรกรรมได้อัตราส่วน 1 ยังเว้นไว้
เพราะอาจหมายถึงจำนวน 0 หรือ 1 ส่วนค่าที่ไม่เป็นจำนวนเต็มหรือหารไม่ได้ก็ยังปล่อย missing
เก็บจำนวน missing ก่อนเติมและเพิ่ม flag 3 ตัว จึงเป็น 70 features เทียบรุ่นเดิม 67 ตัว

ยังใช้ L1 ที่ median และ pinball loss ที่ quantile ย่อย การหาร target ด้วยสเกล s
ต้องมีน้ำหนัก s และคูณกลับครั้งเดียว เพื่อให้ loss สอดคล้องกับ MAE หน่วยบาท
ไม่มีการแปลง target เป็น log ในรุ่นใช้งาน และไม่นำ Test มาฝึก

รุ่นที่เลือกคือ **`reconstruct_triangle`** ได้ OOF MAE **2,768.80 บาท** / NMAE score **0.791283**
เทียบรุ่นก่อน **2,794.51 บาท / 0.789753** ลด MAE **0.920%**
และดีขึ้น 5 จาก 5 folds ดูผลราย fold และความผันผวนในตารางด้านบน
จากนั้นฝึกรุ่นที่เลือกใหม่ด้วย Train ทั้งหมด โดยใช้จำนวนรอบมัธยฐานจาก CV

### Insight และข้อจำกัด

- ข้อมูลที่ดูเหมือนหายอาจคำนวณกลับจากคอลัมน์อื่นได้ แต่ต้องตรวจสูตรและกรณีขอบ เช่น count=0
  และเก็บ flag เพื่อแสดงว่าค่านั้นผ่านการเติม ไม่ใช้สูตรที่เดาความหมายช่วงเวลาเองเป็นข้อเท็จจริง
- ได้ลองปรับน้ำหนัก/ความเรียบของ payer classifier, sigmoid calibration, direct L1 และ LightGBM
  บน 2 folds แล้ว ผลยังเล็กกว่าวิธีเติมข้อมูล จึงไม่เพิ่มความซับซ้อนเหล่านั้นในรุ่นใช้งาน
- คนจ่ายศูนย์สร้าง 32.10% ของ error และคนจ่ายเกิน 10,000 บาทมี 13.53% ของแถว
  แต่สร้าง 61.32% ของ error ยังสรุปไม่ได้ว่า error ที่เหลือเป็นสิ่งที่แก้ไม่ได้
- เป็น CV ที่ใช้เลือกโมเดลและทดลองซ้ำบนข้อมูลเดียวกัน จึงอาจมองโลกดีเกินจริง ไม่ใช่คะแนน Kaggle
  และไม่รับประกัน hidden Test การเพิ่มคะแนนรวมเพียง 0.001 อาจเกิดจากการเฉลี่ยหลาย Task
  แต่ยังไม่ทราบน้ำหนักจริง จึงไม่ควรยืนยันว่าแต่ละ Task มีน้ำหนักเท่ากัน
- การจับคู่ Test กับ ANS ID ยังคงใช้ลำดับแถวตามทีม ยังไม่ได้ยืนยันกับ evaluator โดยตรง

### การตรวจและส่งต่อ

ผ่าน tests 17 ข้อ ครอบคลุม metric, median, loss หน่วยบาท, การแปลงกลับ, การเติมข้อมูล
กรณีศูนย์และกรณีอัตราส่วนกำกวม รวมถึงตรวจครบ 5 folds และโหลดโมเดลกลับมาตรวจ CSV
ส่งเฉพาะ `submissions/predictions/task3.csv` พร้อม Notebook, README และ tests เข้า PR ไป develop
ผู้ใช้กด merge เอง เพื่อนจะรวม Task อื่นและส่ง Kaggle ไม่ต้องโหลดข้อมูลเพิ่มสำหรับรอบนี้
