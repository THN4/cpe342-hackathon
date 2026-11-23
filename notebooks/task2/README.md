# Task 2 — Player Segment Classification

## 23 November 2026 update — Optuna

Using the supplied Train snapshot, we tuned the LightGBM member of the
0.7 LightGBM / 0.3 CatBoost blend in 16 trials. Axis features and category
levels were fitted inside the fitting partition. The baseline uses inner
early stopping and the candidate uses the searched fixed tree count. Both
use the same CatBoost predictions within each split.

On the 20,800 rows reserved from the search, Macro F1 moved from
**0.757204 to 0.757623**. The fixed-prediction paired interval for the gain
was **−0.001433 to +0.002167**. The change may be due to validation sampling,
so the existing Task 2 CSV is retained. The [run record](optuna_validation_20261123.json)
contains the Train hash, split sizes and chosen settings. Reproduction uses
`notebooks/ALL/optuna_tabular.py task2 --trials 16 --data-dir "<Task 2 folder>"`
on the combined branch.

**ภาษาไทย:** ทดลองปรับ LightGBM 16 ชุด ผล Macro F1 บนชุดกันไว้เพิ่มเพียง
0.000419 และช่วงความไม่แน่นอนคร่อมศูนย์ จึงเก็บ CSV เดิมไว้

## English

Multi-class classification of `segment` (0=Casual, 1=Grinder, 2=Social, 3=Whale). Metric: **F1 (Macro)**, as stated on the Kaggle competition page; all CV and model selection use macro F1.

### Files

| File | Purpose |
| --- | --- |
| [task2.ipynb](task2.ipynb) | EDA notes, 5-fold CV, blend, refit, export `submissions/predictions/task2.csv` |
| [task2_pipeline.py](task2_pipeline.py) | Feature engineering and model definitions used by the notebook |

### Setup and data

```bash
python -m venv .venv
.venv/bin/pip install -r notebooks/task2/requirements.txt
```

Inputs: `data/task2/data/raw/train.csv`, `test.csv`, `datacard.txt` (Kaggle *player-intelligence-system-cpe-342-ml*, folder `02_multiclass_classification`). They are local files and are not in Git. Run the notebook from the repository root.

### Data findings

- 104,000 train rows, all labeled; 25,889 test rows. Class shares: 39 / 25 / 20 / 15 %.
- About 8 % missing in each numeric column. `region` is 26 % missing and `payment_method` 31 % missing.
- `random_metric_1/2/3` are documented noise and are dropped.
- Of the 10 categorical columns, only `loyalty_tier` and `engagement_level` carry signal. The other 8 have the same class mix in every category.
- The four segments behave like a **2×2 grid**:
  - *engagement axis*: Grinder and Whale are high on playtime, friends, session length, logins and tournaments, and low on days since last login.
  - *spending axis*: Social and Whale are high on spending, VIP tier and rare items.

### Method

- **Axis features** (`AxisFeatures`): each numeric column is rank-gaussianised against the training fold. These columns are combined into `eng_score` and `spd_score` using weights equal to the mean difference between the two sides of each axis. Missing values are skipped and the score is rescaled by the weights that are present. All fitting happens inside each CV fold.
- Categorical levels are taken from the training frame only (`align_categories`); unseen levels in validation/test become missing. No test data shapes preprocessing.
- Extra features: `n_missing`, and ordinal encodings of `loyalty_tier` and `engagement_level`.
- Models: LightGBM, XGBoost, CatBoost (native categoricals and NaN), and Logistic Regression on gaussianised features plus one-hot encoding.
- Validation: Stratified 5-fold with seed 42 and out-of-fold predictions. The blend weights were chosen by grid search on OOF macro F1.
- **Final model:** 0.7 × LightGBM + 0.3 × CatBoost probabilities, refit on all rows using 1.1 × the mean best iteration from CV. The class is the argmax.
- No pretrained model, no AutoML, and no test rows are used for fitting.

### Local results (OOF, not Kaggle scores)

| Model | Macro F1 | Weighted F1 | Accuracy | Log loss |
| --- | --- | --- | --- | --- |
| LightGBM, raw features (first baseline) | 0.750 | 0.764 | 0.765 | – |
| LightGBM + axis features | 0.7567 | 0.7693 | 0.7707 | 0.605 |
| XGBoost | 0.7563 | 0.7690 | 0.7704 | 0.607 |
| CatBoost | 0.7557 | 0.7686 | 0.7701 | 0.605 |
| Logistic Regression | 0.7514 | 0.7641 | 0.7658 | 0.628 |
| **Blend 0.7 LGB + 0.3 Cat (final)** | **0.7573** | **0.7698** | **0.7712** | 0.604 |

The fold-to-fold spread is about ±0.003, so the four tree models are effectively tied. The axis features add about +0.007 macro F1 over the first baseline. Per-class probability re-weighting for macro F1 was tried and **did not help** when it was validated on held-out data. The hardest class is Social (recall 0.69), which is mostly confused with Casual.

### Why the score plateaus near 0.76

- No row-level identities to recover missing values (e.g. `total_spending_thb` vs `avg_monthly_spending × account_age` has corr 0.07; `loyalty_tier` is not a spending cut-off).
- **Within each class the numeric features are almost independent** (max |within-class correlation| 0.02–0.04). The data looks like each feature is drawn per class with noise, so per-feature class-conditional distributions hold nearly all the signal.
- Consistent with that, a histogram **Naive Bayes** reaches OOF macro F1 **0.751**, only 0.006 below the GBDT blend, and all four model families land at 0.751–0.757. The remaining errors are mostly irreducible noise (Casual↔Social overlap), so more model complexity is unlikely to add much.

### Team export

`submissions/predictions/task2.csv` has columns `id,task2` (integer 0–3) for all 25,889 IDs. Test row *i* is paired with sample_submission row *i*, the same convention as Tasks 1 and 3. The predicted class mix (43 / 25 / 18 / 14 %) matches the train mix.

Local diagnostics (not in Git): `data/task2/outputs/` contains `cv_summary.json`, `oof_models.npy` and `test_prediction_trace.csv`.

## ภาษาไทย

- จำแนกผู้เล่นเป็น 4 กลุ่ม metric คือ F1 (Macro) ตามหน้า Kaggle
- รายการ category สร้างจาก train เท่านั้น ค่าที่ไม่เคยเห็นใน validation/test จะถือเป็น missing
- ตัด `random_metric_*` ทิ้ง เพราะ datacard บอกว่าเป็น noise ใน categorical มีแค่ `loyalty_tier` กับ `engagement_level` ที่มีผล
- กลุ่มผู้เล่นแบ่งตาม 2 แกน คือ แกนความขยันเล่น (Grinder/Whale สูง) กับแกนการใช้เงิน (Social/Whale สูง) จึงสร้าง feature `eng_score` และ `spd_score` จากค่าเฉลี่ยถ่วงน้ำหนักของ feature ตัวเลข ช่วยเพิ่ม macro F1 ได้ประมาณ 0.007
- โมเดลสุดท้ายคือ 0.7 × LightGBM + 0.3 × CatBoost ได้ OOF macro F1 = **0.757** (ยังไม่ใช่คะแนน Kaggle)
- feature ภายในคลาสแทบเป็นอิสระต่อกัน (corr ≤ 0.04) Naive Bayes ได้ 0.751 ใกล้ GBDT (0.757) แปลว่าใกล้เพดานของข้อมูลแล้ว ความผิดพลาดที่เหลือส่วนใหญ่เป็น noise
- Stratified 5-fold (seed 42) และ fit feature ใน fold เท่านั้น ไม่ใช้ test ในการฝึกโมเดล
- ทำงานใน branch `task-task2` แล้วเปิด PR เข้า `develop`
