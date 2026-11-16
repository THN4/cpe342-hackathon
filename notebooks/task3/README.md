# Task 3 - Monthly Spending Prediction: MAE audit and 5-fold CV

## English

Regression of `spending_30d`, the next 30 days of in-game spending in THB.
Metric: the project's NMAE **score**, where higher is better.
One notebook: [task3.ipynb](task3.ipynb), with separate English/Thai explanations and code cells.

### Setup and supplied data

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt
```

Run from inside the repository with its `.venv` kernel. Inputs:
`data/task3/data/raw/train.csv`, `test.csv`, `datacard.txt`, and
`submissions/sample_submission.csv`. Download data from the course's Kaggle
competition; raw data, model files and diagnostics are not committed.

### Data findings

- 104,000 labeled training rows; 25,889 Test rows; 32 original predictors.
- Zero spending: **48.12%**. Target median: **79.44 THB**;
  mean: **10,497.04 THB**; maximum observed: 300,000 THB.
- Average missing share over original predictors: **5.82%**.
  Histogram boosting handles NaN natively; undefined engineered ratios remain NaN.
- Historical and previous-month spending have strong training-set association with
  the target. This is descriptive evidence, not causal importance or an independent test result.
- Preserve player_id for traceability and exclude it, the target and CV strata from model features.

### Metric, L1 and log-transform audit

```text
S3 = 1 / (1 + sum(abs(y_true - y_pred)) / sum(y_true))
```

On the same evaluation rows, maximizing S3 is equivalent to minimizing MAE.
The population minimizer of conditional absolute error is a **conditional median**,
not a conditional mean. Direct production regressors and the positive-spender
median use `loss="absolute_error"` in original THB. The spender classifier uses
log loss because it estimates a probability, not a spending amount.

For the zero-mixture candidate, lower positive-spender quantiles use pinball loss
to reconstruct an overall median; these are intentional component objectives.
An arithmetic blend of median estimates is not guaranteed to equal a distribution's
median. Both the previous mean blend and a median ensemble are therefore measured
against the same OOF targets instead of assuming either must win.

The current raw-target models do not need an inverse log transform. A separate
`log_target_l1` experiment fits `log1p(y)` and calls `expm1` **exactly once before
scoring, aggregation or export**. It is diagnostic only: L1 in log units is not the
same empirical objective as L1 in THB. Logs used as input features or graph scales
do not transform the target.

### Method and leakage controls

- Five shared `StratifiedKFold` folds, shuffle=True, seed 42. Each fold fits 83,200
  rows and validates 20,800 rows. Every row receives exactly one OOF prediction.
- Strata: zero spenders plus four target-quantile bins among positive spenders.
  The bins balance folds and are never used as predictors.
- All candidates share exactly the same folds. Early stopping uses an internal
  subset of the current fitting fold; outer validation rows are excluded from fitting.
- Add 12 deterministic row-wise features: missing-count, playtime, ratios,
  spending differences and logs. No fitted preprocessing statistics or target
  values enter these features. The same function is used on Test.
- Explicit fixed candidates: original/tuned/engineered L1 regressors, a median
  constant, fixed-gate spender model, previous mean blend, median ensemble,
  inverse-log diagnostic and a zero-mixture median model. No AutoML.
- Select the production-eligible candidate by **pooled OOF MAE in THB**.

### Local CV results (OOF, not Kaggle scores)

| Model | OOF MAE (THB) | Pooled NMAE score | Fold score mean +/- std |
| --- | ---: | ---: | ---: |
| **Zero-mixture median from positive quantiles (selected)** | 2,873.17 | 0.785107 | 0.785161 +/- 0.008354 |
| Previous fixed 50/50 arithmetic blend | 2,883.92 | 0.784476 | 0.784531 +/- 0.008407 |
| Fixed-gate positive-spender median | 2,891.40 | 0.784038 | 0.784093 +/- 0.008444 |
| Median of three component predictions | 2,927.13 | 0.781951 | 0.782003 +/- 0.008198 |
| Log-target L1 (diagnostic only) | 2,946.80 | 0.780807 | 0.780865 +/- 0.008486 |
| Engineered-feature L1 regressor | 2,953.90 | 0.780394 | 0.780446 +/- 0.008000 |
| Tuned raw-feature L1 regressor | 2,955.84 | 0.780282 | 0.780329 +/- 0.007816 |
| Original raw-feature L1 baseline | 3,001.59 | 0.777638 | 0.777686 +/- 0.008022 |
| Training-fold median constant | 10,495.48 | 0.500037 | 0.500037 +/- 0.000001 |

Selected model: **`zero_mixture_median`**. It improves the previous blend's pooled OOF
MAE by **0.373%** on these same folds.
Pooled NMAE is calculated from all OOF errors and total actual spending; it is
not the unweighted mean of fold scores. The table also shows fold score mean/std.

| Fold | Previous blend MAE | Selected MAE | Selected score |
| --- | ---: | ---: | ---: |
| 1 | 3,098.89 | 3,089.96 | 0.772501 |
| 2 | 2,928.28 | 2,917.61 | 0.781562 |
| 3 | 2,770.52 | 2,768.05 | 0.793505 |
| 4 | 2,756.43 | 2,747.98 | 0.790693 |
| 5 | 2,865.46 | 2,842.25 | 0.787545 |

This is **non-nested model-selection CV**, and settings also reflect earlier
experimentation on this dataset. Post-selection optimism remains. Fold spread
and a small model difference should not be interpreted as guaranteed improvement
on hidden Test. The earlier 0.785811 result was a single holdout score and is not
directly comparable to the pooled CV numbers above.

### Final method

The final model estimates the overall conditional median of a zero-inflated distribution. A classifier estimates p=P(Y>0|X). Return zero when p<=0.5; otherwise interpolate the positive-spender quantile at alpha=1-0.5/p. Quantile predictions are sorted to prevent crossings. The positive quantile grid is 0.05/0.15/0.30/0.50 with zero as a lower-bound anchor. This is an approximation, not an exact recovered distribution.

Refit only required components on all labeled Train (positive-spender amount
models use positive rows only). Fix each component's boosting rounds to the
median number used across its five CV fits, and disable internal early stopping.
Then predict Test. No Test training, pseudo-labeling, pretrained models or
test-label feedback is used. Save a dictionary of ordinary scikit-learn models
to `data/task3/models/task3_mae_cv.joblib`.

### Insights and limitations for the report

1. **Zero inflation and a heavy tail coexist.** The median and mean spending differ
   sharply, making squared-error/mean-oriented reasoning unsuitable as the default
   objective for this MAE-based task.
2. **The old gate is only an approximation.** Returning a positive-spender median
   whenever p>0.5 does not generally equal the overall conditional median. The
   mixture candidate explicitly adjusts the required positive quantile with p.
   Its accuracy still depends on probability calibration and estimated quantiles;
   the sparse grid and zero lower-bound anchor introduce approximation error.
3. **Median aggregation is not automatically better.** The median ensemble has
   OOF MAE 2,927.13 versus 2,883.92 for the previous
   arithmetic blend. These are finite fitted models, so use held-out errors.
4. **Log handling is correct but changes optimization.** The inverse-log diagnostic
   has OOF MAE 2,946.80 in THB. A good log-space fit alone does not
   establish a good spending forecast in the metric's original units.
5. **Large spenders dominate money error.** Players above 10,000 THB represent
   13.53% of rows but contribute 62.85% of selected-model
   OOF absolute error. Inspect both zero-spender false positives and large-spender
   underestimates before deciding what to improve next.
6. This is random player-level CV, not a time-based deployment study. The Test-to-ANS
   mapping follows the team's existing row-order convention and has not been
   independently verified against the Kaggle evaluator. Model comparisons also
   vary some hyperparameters, so they are not pure isolated feature ablations.

### Team export and workflow

`submissions/predictions/task3.csv` contains exactly `id,task3` for all 25,889
template IDs, in template order, with finite nonnegative amounts in THB.
Original Test player_id and source row are retained in a local trace.
The notebook defaults to Task 3 only (`BUILD_TRIAL_SUBMISSION=False`); the teammate
combines tasks and submits. Optional local trial generation uses the unchanged
shared builder. Other tasks' prediction files are not rewritten.

Work on `task-task3`, commit this notebook/README, metric-contract tests and the
Task 3 prediction, push, and open a PR into `develop`. **The user merges the PR.**
The shared Actions workflow then creates the downloadable team submission artifact.

### Reproducibility and checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task3_metric_contracts.py -v
```

Seven dataset-free tests cover the median-vs-mean MAE contract, original-THB score,
exactly-once inverse log, raw-THB preservation, median aggregation, an analytic
zero-mixture median example, and rejection of undefined/nonfinite score inputs.
The full notebook additionally checks OOF coverage, schemas, IDs and prediction values.

Local outputs under `data/task3/outputs/`:
`cv_summary.csv`, `cv_fold_metrics.csv`, `cv_iterations.csv`, `oof_predictions.csv`,
`oof_error_groups.csv`, `test_prediction_trace.csv`, `cv_results.png`, and
`run_summary.json` (versions, parameters, losses and input hashes).

References: [scikit-learn quantile/median example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html),
[HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html),
the supplied Task 3 datacard and course instruction pages 13, 18-19, 24-26.

## ภาษาไทย

### วิธีทำและผล CV

- ทำนาย `spending_30d` หน่วยบาท ใช้ Train 104,000 แถว และ Test 25,889 แถว
  ผู้เล่นไม่จ่ายเงิน 48.12% จึงต้องพิจารณาศูนย์และยอดเงินสูงพร้อมกัน
- ตรวจแล้วโมเดล regression ตรงใช้ `absolute_error` หรือ L1 ในหน่วยบาท
  classifier ใช้ log loss เพื่อประมาณโอกาสจ่าย ส่วน quantile ย่อยใช้ pinball loss
  เพื่อประกอบการหา median ของยอดรวม
- ใช้ 5-fold CV แบบ OOF จริง seed 42 ทุกแถวได้คำทำนายจาก fold ที่ไม่ได้ใช้แถวนั้นฝึก
  ใช้ folds เดียวกันทุกโมเดล และทำ early stopping ภายในชุดฝึกของแต่ละ fold เท่านั้น
- โมเดลที่เลือกคือ **`zero_mixture_median`** ได้ OOF MAE **2,873.17 บาท**
  และ NMAE score **0.785107** เทียบ mean blend เดิมบน folds เดียวกัน
  ที่ MAE 2,883.92 บาท หรือเปลี่ยนแปลงดีขึ้น 0.373%
- ค่าเหล่านี้เป็นผล CV ที่ใช้เลือกโมเดล ไม่ใช่คะแนน Kaggle หรือผลทดสอบอิสระ
  และเทียบตรงกับคะแนน single holdout รุ่นก่อน 0.785811 ไม่ได้

### Insight สำหรับรวมรายงาน

- MAE ต้องการ conditional median ไม่ใช่ conditional mean แต่การใช้ median รวมคำตอบ
  จากโมเดลที่ประมาณมาไม่ได้รับประกันว่าจะชนะการเฉลี่ย จึงต้องวัดด้วย OOF MAE จริง
- วิธี zero-mixture ให้ตอบศูนย์ถ้าโอกาสจ่ายไม่เกินครึ่ง หากเกิน ใช้ quantile ของคนจ่าย
  ที่ระดับ `1-0.5/p` เพื่อประมาณ median ของการแจกแจงรวม แทนการใช้ median คนจ่ายตรง ๆ
- การทดลอง target แบบ log แปลงกลับด้วย `expm1` เพียงครั้งเดียวก่อนวัดผลเป็นบาท
  ผ่านการทดสอบ แต่ loss ใน log ไม่ใช่ loss ในบาท จึงเก็บเป็นการทดลองตรวจสอบ
- กลุ่มยอดเงินจริงเกิน 10,000 บาทมี 13.53% ของข้อมูล
  แต่คิดเป็น 62.85% ของ absolute error ทั้งหมดของโมเดลที่เลือก
- แยกความต่างของโมเดลออกจากความผันผวนระหว่าง folds และรายงานข้อจำกัดของ CV
  ที่ใช้เลือกโมเดลด้วย ไม่สรุปว่าเพิ่มคะแนน hidden Test ได้แน่นอน

### ส่งต่อทีม

ใช้ Notebook เดียว คำอธิบายอังกฤษ/ไทยแยกจากโค้ด ส่งเฉพาะ
`submissions/predictions/task3.csv` พร้อม Notebook, README และ tests
เปิด PR เข้า `develop` ให้ผู้ใช้กด merge เอง เพื่อนรวมกับ Task อื่นและส่ง Kaggle ต่อ
ไม่ใช้ Test ฝึก ไม่ใช้ pretrained หรือ AutoML และไม่แก้ prediction ของ Task อื่น
