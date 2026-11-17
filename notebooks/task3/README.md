# Task 3 - Monthly Spending Prediction: feature engineering and MAE

## English

Predict `spending_30d`, the next 30 days of in-game spending in THB.
Use one [notebook](task3.ipynb), with separate English/Thai explanations and Python cells.
The selected model is **`scale_weighted`**: pooled 5-fold OOF MAE **2,794.51 THB**,
NMAE score **0.789753**, versus the previous model's **2,873.17 / 0.785107**
on identical folds. MAE decreases **2.738%**. These are local CV results, not Kaggle scores.

### Setup and data

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt
```

Open the notebook with the repository's `.venv` kernel and run all cells in order.
Required inputs are `data/task3/data/raw/train.csv`, `test.csv`, `datacard.txt`
and the versioned `submissions/sample_submission.csv`. Obtain raw data from the
course's Kaggle competition. No additional datasets or libraries are needed for
this feature round. Raw data, trained models and diagnostic outputs are ignored by Git.

- Train: 104,000 labeled rows; Test: 25,889 rows; 32 numeric predictors.
- Zero spending: **48.12%**; target median **79.44 THB**,
  mean **10,497.04 THB**, observed maximum 300,000 THB.
- Average missing share across original predictors: **5.82%**.
  Histogram boosting handles NaN; undefined ratios remain NaN.
- Exclude `player_id`, target and validation strata from every model's inputs.

### Feature groups and controlled comparison

The prior zero-mixture median model already used 44 features: 32 supplied columns
and 12 row-wise transformations (missing count, playtime, spending/activity ratios,
differences and input logs). This round preserves those exact features.

| Group | Features | New information exposed to the model |
| --- | ---: | --- |
| `baseline_median` | 44 | Previous model and feature set, rerun unchanged |
| `money_pool` | 56 | Combined money reference, source availability, disagreement, transaction proxies and spending per play hour |
| `money_interactions` | 67 | Money reference crossed with premium/VIP/segment, events, purchase frequency, session behavior and recency; purchase/login and account-age ratios |
| `category_interactions` | 72 | Five category-pair codes added to the 67 features |
| `scale_weighted` | 67 | Same features and classifier as `money_interactions`; feature-dependent amount scale with compensating sample weights |

`historical_spending` and `prev_month_spending` have Train correlation **0.995375**.
Define the reference as the mean of available `prev_month_spending` and
`historical_spending / 3`. Division by 3 is a **fixed engineering heuristic** guided
by the roughly three-to-one source ratio. The datacard does not establish that
history covers exactly three months; `money_hist_monthly` is only a feature name.
Keep both original columns. If one source is missing, use the other for the reference;
if both are missing, leave the reference NaN and record a zero source count.

Every feature is deterministic and calculated within one row. No target, fitted
population statistic or Test statistic is used. The full feature matrix contains
72 columns for convenient comparisons, but production explicitly selects **67**
columns; the five experimental category-pair columns are excluded from the selected model.

Exploratory screening used only folds 1 and 2 of the same partition:

| Screened group | Fold 1 MAE | Fold 2 MAE |
| --- | ---: | ---: |
| `money_pool` | 3,040.50 | 2,886.06 |
| `money_interactions` | 3,045.40 | 2,859.02 |
| `category_interactions` | 3,054.85 | 2,863.28 |
| `scale_weighted` | 3,015.54 | 2,836.29 |

Numbers are MAE in THB. Pooled money and category pairs were not promoted to the
full comparison; their two-fold results do not establish their five-fold ranking.
Screening also reuses validation rows, so the final CV is not independent of selection.

### Objective and scale: preserve money-unit MAE

```text
S3 = 1 / (1 + sum(abs(y_true - y_pred)) / sum(y_true))
```

Higher score is better. For fixed evaluation rows this has exactly the same ranking
as MAE. Absolute error is minimized by a conditional median, rather than a mean.

The amount models use `absolute_error` at quantile 0.50 and pinball loss at
0.05/0.15/0.30. The spender classifier uses `log_loss` to estimate a probability.
For `scale_weighted`, let `s` be the money reference with fixed fallback 1,000
when unavailable and a minimum of 1. Train positive-spender amounts on `y/s`
with `sample_weight=s`, then multiply every predicted quantile by `s` exactly once:

```text
s * abs(y/s - r) = abs(y - s*r), for s > 0
s * pinball_q(y/s - r) = pinball_q(y - s*r)
```

Thus weighted normalized loss corresponds to original-THB loss (up to a common
normalizing constant for a weighted average). It changes the model's parameterization
and fitting behavior, while retaining the money-unit objective. The 1,000 fallback
is a scale, not a constant spending prediction or a learned imputation statistic.
Skipping the sample weights would change the intended objective.

Production does **not** log-transform the target. `log1p` input features and graph
axes do not require output exponentiation. A historical log-target diagnostic is
not part of this round's candidates; its inverse-log-once contract remains tested.

### Model and validation

- Five shared `StratifiedKFold` folds, shuffle=True, seed 42. Each fold fits 83,200
  rows and validates 20,800; each training row has one OOF prediction.
- Strata are zero spenders plus four positive-spending quantile bins. The bins
  only balance folds and never enter the feature matrix.
- Preserve the previous model family, positive quantile grid and hyperparameters:
  histogram gradient boosting, learning rate 0.05, at most 600 rounds, 63 leaves,
  minimum leaf size 30, L2=1, patience 30 and internal validation fraction 0.10.
  Early stopping only uses rows from the current fitting fold.
- Classifier estimates `p=P(Y>0|X)`. Return zero if `p<=0.5`; otherwise interpolate
  positive-spender quantiles at `alpha=1-0.5/p` to approximate the overall median.
  Use a zero lower-bound anchor and sort the quantile estimates to avoid crossings.
- Compare baseline, 67-feature unscaled amounts and 67-feature weighted scaled
  amounts on all five folds. The last two share the same fitted classifier per fold.
  Select the lowest pooled OOF MAE, retaining baseline as an eligible fallback.

| Candidate | Pooled OOF MAE (THB) | Pooled NMAE score | Fold MAE std (THB) | Fold score mean +/- std |
| --- | ---: | ---: | ---: | ---: |
| `scale_weighted` **selected** | 2,794.51 | 0.789753 | 141.24 | 0.789808 +/- 0.008754 |
| `money_interactions` | 2,825.34 | 0.787925 | 136.32 | 0.787977 +/- 0.008331 |
| `baseline_median` | 2,873.17 | 0.785107 | 138.43 | 0.785161 +/- 0.008354 |

Pooled score is computed from all OOF errors and total actual spending; it is
different from the mean of fold scores. Fold MAE standard deviations describe
fold spread, not a confidence interval for a model improvement.

| Fold | Baseline MAE | Features only MAE | Features + weighted scale MAE | Selected vs baseline MAE reduction |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,089.96 | 3,045.40 | 3,015.54 | 2.41% |
| 2 | 2,917.61 | 2,859.02 | 2,836.29 | 2.79% |
| 3 | 2,768.05 | 2,717.63 | 2,662.00 | 3.83% |
| 4 | 2,747.98 | 2,716.87 | 2,689.68 | 2.12% |
| 5 | 2,842.25 | 2,787.79 | 2,769.04 | 2.58% |

The selected model improves MAE in **5/5** paired folds. Baseline OOF predictions
reproduce the previous model's saved OOF predictions within numerical tolerance,
so the reference comparison uses the same rows and predictions.

Refit only the selected components on all labeled Train; amount models still use
positive-spending rows only. Set component boosting rounds to the median across
its five CV fits, disable early stopping, predict Test and save ordinary scikit-learn
models in `data/task3/models/task3_feature_cv.joblib`.

### Insights and limits for the report

1. Monetary scale and activity jointly help: feature interactions alone reduce
   OOF MAE from 2,873.17 to **2,825.34 THB**. The weighted scale
   variant reaches **2,794.51 THB** on the same folds. This isolates the
   additional scale change at the group level; it is not per-feature importance.
2. Combining two strongly related monetary inputs exposes source availability
   and disagreement directly. This may help trees with noisy or missing values;
   the CV improvement does not prove a causal explanation.
3. More columns are not automatically better. Category-pair features were less
   promising in the limited screen and were omitted from the final candidates.
4. Keep MAE and original currency central. Weighted normalization preserves L1
   and pinball objectives; an unweighted ratio target or log target changes them.
5. Players above 10,000 THB are **13.53%** of rows and account for
   **61.68%** of selected-model OOF absolute error. Large-spender errors
   still matter despite the large zero-spending group.
6. This is **non-nested model-selection CV**, including two-fold screening and
   prior experimentation on the same data. Post-selection optimism remains.
   Random player folds are not a temporal deployment study. Hidden Kaggle scores
   may differ, and the earlier single-holdout score is not directly comparable.
7. The sparse positive quantile grid and probability estimates approximate the
   conditional median. Their quality and calibration remain potential limitations.

### Export, reproducibility and team handoff

`submissions/predictions/task3.csv` contains exactly `id,task3`: 25,889 template IDs
in template order and finite nonnegative predictions in THB. Map original Test
row i to shared template row i using the team's existing convention; the evaluator
mapping has not been independently verified. Keep original player IDs and source
rows in the local `test_prediction_trace.csv`.

The notebook defaults to Task 3 only (`BUILD_TRIAL_SUBMISSION=False`). Commit the
notebook, this README, Task 3 metric tests and Task 3 prediction. Push `task-task3`
and create a PR into `develop`; **the user merges**. The teammate combines tasks
and submits; the shared Actions workflow creates the submission artifact after merge.
No other task's predictions are rewritten. No Test training, pseudo-labeling,
external data, pretrained models or AutoML are used.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task3_metric_contracts.py -v
```

**12 dataset-free tests** cover median/MAE, metric validity, raw THB, exactly-once
inverse log, median aggregation, an analytic zero-mixture median, feature schema
and target exclusion, missing-source behavior, weighted L1/pinball equivalence,
and exactly-once inverse scale. Full-run checks additionally recompute all CV
metrics, OOF coverage and prior baseline predictions, verify IDs/input hashes,
and reload the saved model to reproduce exported predictions.

Local diagnostics: `data/task3/outputs/cv_summary.csv`, `cv_fold_metrics.csv`,
`cv_iterations.csv`, `oof_predictions.csv`, `oof_error_groups.csv`, `cv_results.png`,
`test_prediction_trace.csv`, `feature_round/screening.json` and `run_summary.json`.
The summary records parameters, objectives, transforms, versions and input hashes.

References: supplied Task 3 datacard/course instructions;
[Task 1 report structure](../task1/README.md), [Task 2 report structure](../task2/README.md),
[team export contract](../../submissions/README.md),
[quantile and median regression](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html),
[HGB loss and sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

## ภาษาไทย

### วิธีทำและผลที่ใช้รวมรายงาน

งานนี้ทำนายยอดใช้จ่าย 30 วันเป็นบาท ใช้ Train 104,000 แถวและ Test 25,889 แถว
ผู้เล่น 48.12% ไม่จ่ายเงิน โมเดลจึงแยกประมาณโอกาสจ่ายกับ quantile ของคนที่จ่าย
แล้วประกอบเป็นค่าประมาณ median ของยอดรวม เกณฑ์ NMAE ของงานให้คะแนนสูงเมื่อ MAE ต่ำ
จึงใช้ L1/absolute error และ pinball loss ตามหน้าที่ของแต่ละโมเดล

รอบนี้เพิ่ม feature จาก 44 เป็น 67 ตัว โดยคงของเดิมทั้งหมด:

- รวมข้อมูลยอดเงินสองแหล่งเป็น reference พร้อมจำนวนแหล่งข้อมูลที่มีและความต่างระหว่างยอด
- เพิ่มยอดเงินคูณพฤติกรรม เช่น VIP, premium, segment, event, ความถี่ซื้อ การเล่น และความใหม่ของการซื้อ
- เพิ่มสัดส่วนและช่องว่างระหว่างการซื้อ การเข้าเกม อายุบัญชี และจำนวน session
- ทุกตัวคำนวณจากข้อมูลในแถวเดียว ไม่ใช้ target หรือสถิติจาก Test

การหาร historical spending ด้วย 3 เป็นสมมติฐานเชิง feature engineering เพื่อจัดขนาดยอด
ไม่ได้ยืนยันว่าคอลัมน์นั้นครอบคลุมสามเดือนตามนิยามจริง และยังเก็บคอลัมน์ต้นฉบับไว้
ถ้ามียอดเพียงแหล่งเดียวจะใช้แหล่งนั้น ถ้าไม่มีทั้งคู่ reference เป็น NaN

สำหรับแบบจัดสเกล ใช้ reference เป็น `s` กำหนดค่าเริ่มต้น 1,000 เมื่อไม่มีข้อมูล และต่ำสุด 1
ฝึกยอดของคนจ่ายด้วย `y/s` พร้อมน้ำหนัก `s` แล้วคูณผลกลับด้วย `s` เพียงครั้งเดียว
เพราะ `s*abs(y/s-r) = abs(y-s*r)` จึงยังสอดคล้องกับ MAE หน่วยบาท
pinball loss มีสมบัติเดียวกัน ห้ามตัดน้ำหนักออกถ้าต้องการรักษา objective นี้
รุ่นใช้งานไม่แปลง target เป็น log และไม่ต้อง `expm1` คำตอบ

ทดลองคัดกรองกลุ่ม feature บน 2 folds ก่อน จากนั้นเปรียบเทียบ 3 แบบครบ 5 folds เดียวกัน:
รุ่นเดิม, เพิ่ม feature อย่างเดียว และเพิ่ม feature พร้อมจัดสเกล ใช้ seed 42
แต่ละแถวได้คำทำนายจากโมเดลที่ไม่ได้ฝึกด้วยแถวนั้นหนึ่งครั้ง และ early stopping อยู่ภายในชุดฝึก
ผลทุกกลุ่มและราย fold อยู่ในตารางด้านบน

รุ่นที่เลือกคือ **`scale_weighted`** ได้ OOF MAE **2,794.51 บาท** และ NMAE score **0.789753**
เทียบรุ่นเดิม MAE **2,873.17 บาท** / score **0.785107**
ลด MAE **2.738%** และดีขึ้น 5 จาก 5 folds
จากนั้นฝึกรุ่นที่เลือกใหม่ด้วย Train ทั้งหมด โดยใช้จำนวนรอบมัธยฐานจาก CV
ไม่มีการนำ Test มาฝึก

### Insight และข้อจำกัด

- Feature อย่างเดียวลด MAE เหลือ 2,825.34 บาท ส่วนแบบจัดสเกลได้ 2,794.51 บาท
  การแยกกลุ่มทดลองช่วยให้เห็นผลของสองการเปลี่ยนแปลง แต่ไม่ได้บอก importance ของแต่ละ feature
- ข้อมูลเงินเดิมสองคอลัมน์สัมพันธ์กันสูง การเปิดเผยความต่างและแหล่งที่ขาดหายอาจช่วยโมเดล
  แต่เป็นคำอธิบายเชิงสมมติฐาน ไม่ใช่ข้อพิสูจน์เชิงเหตุและผล
- เพิ่มคอลัมน์ไม่ได้ดีเสมอไป: กลุ่มจับคู่ category ยังไม่น่าสนใจพอในรอบคัดกรอง
  จึงไม่ใช้ในรุ่นส่ง และยังสรุปผลครบ 5 folds ของกลุ่มนี้ไม่ได้
- คนจ่ายเกิน 10,000 บาทมี 13.53% ของแถว แต่สร้าง 61.68% ของ absolute error
  จึงยังมีพื้นที่ปรับปรุงการทำนายยอดสูง
- ผลเป็น CV ที่ใช้เลือกโมเดลและมีการทดลองซ้ำบนข้อมูลเดียวกัน จึงอาจมองโลกดีเกินจริง
  ไม่ใช่คะแนน Kaggle และไม่รับประกันว่าจะเพิ่มคะแนน hidden Test
- การจับคู่ Test กับ ANS ID ใช้ลำดับแถวตามข้อตกลงเดิมของทีม ยังไม่ได้ยืนยันกับ evaluator โดยตรง

### ไฟล์และการส่งต่อ

ยังใช้ Notebook เดียวและแยกคำอธิบายไทย/อังกฤษจากโค้ด ไม่ต้องดาวน์โหลดข้อมูลเพิ่ม
ส่ง `submissions/predictions/task3.csv` ที่มีเฉพาะ `id,task3` พร้อม Notebook, README และ tests
เปิด PR เข้า `develop` ให้ผู้ใช้กด merge เอง เพื่อนเป็นคนรวม Task อื่นและส่ง Kaggle
การทดสอบ 12 ข้อครอบคลุมสูตร metric, median, feature ที่ไม่มี target ปน, ข้อมูลขาดหาย
น้ำหนัก loss และการแปลงหน่วยกลับ พร้อมตรวจไฟล์คำตอบและโหลดโมเดลกลับมาตรวจซ้ำ
