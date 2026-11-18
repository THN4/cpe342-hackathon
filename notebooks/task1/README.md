# Task 1 — Anti-Cheat Pre-Filter

## English

Binary classification of `is_cheater`; metric **F2** (recall-weighted).

### Notebooks

| Notebook | Purpose |
| --- | --- |
| [task1_eda.ipynb](task1_eda.ipynb) | Data exploration: target, missing values, ranges, per-feature AUC, train/test shift |
| [task1_experiments.ipynb](task1_experiments.ipynb) | Feature engineering, model-based imputation, feature subsets, hyperparameters, with every fitted step inside the fold (record of what did **not** help) |
| [task1_nested_cv.ipynb](task1_nested_cv.ipynb) | Nested CV: unbiased F2 of the whole selection procedure (single LightGBM vs equal vs weighted blend, weights and threshold chosen on inner folds only) |
| [task1.ipynb](task1.ipynb) | Final pipeline: CV, models, ensemble, threshold, export `submissions/predictions/task1.csv` |

Run from the repository root with the project `.venv` kernel. Order does not matter, but `task1.ipynb` is the only one that writes the team prediction file.

### Setup and data

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task1/requirements.txt
```

Inputs: `data/task1/data/raw/train.csv`, `test.csv`, `datacard.txt`, and the versioned template `submissions/sample_submission.csv`. Raw data and outputs are local files excluded from Git. Download the files from the Kaggle competition *player-intelligence-system-cpe-342-ml* (folder `01_binary_classification`).

### Method

- `train.csv` has 104,000 rows, but **13,184 have no `is_cheater` label**; only the 90,816 labeled rows are used (34.9% cheaters). 31 numeric features, ~12% missing values (train) / ~8% (test). Missingness is not related to the label.
- Validation: Stratified 5-fold, seed 42, out-of-fold (OOF) predictions. Imputers/scalers live inside each fold's pipeline.
- Models: logistic regression baseline (median impute + scale, balanced class weight), LightGBM, XGBoost, CatBoost. The GBDT models handle missing values natively.
- **Final model:** mean-probability blend of LightGBM, XGBoost and CatBoost, refit on all labeled rows.
- **Threshold:** chosen on the OOF blend predictions to maximise F2 (0.1855). F2 weights recall, so the best threshold is far below 0.5 and about 61% of test rows are flagged.
- No pretrained model, no AutoML, no test rows used for fitting or pseudo-labeling.

### Local results (OOF, not Kaggle scores)

| Model | AUC | F2 at 0.5 | F2 at best threshold |
| --- | --- | --- | --- |
| Flag everyone (reference) | – | – | 0.729 |
| Logistic regression | 0.765 | 0.664 | 0.765 |
| LightGBM | 0.892 | 0.626 | 0.837 |
| XGBoost | 0.890 | 0.621 | 0.835 |
| CatBoost | 0.889 | 0.631 | 0.836 |
| **Blend (final)** | **0.892** | 0.626 | **0.837** |

F2 at the best threshold is chosen on the same OOF predictions it is scored on, so it is slightly optimistic. Fold-to-fold standard deviation is about 0.001.

**Unbiased estimate (nested CV, `task1_nested_cv.ipynb`).** Outer 5-fold; blend weights (0.1 grid on the simplex) and the threshold are chosen on an inner 5-fold CV of each outer-training part, then scored once on the outer fold:

| Procedure | Outer F2 (mean ± SD) |
| --- | --- |
| LightGBM alone | 0.8370 ± 0.0013 |
| Weighted blend (weights ≈ 0.7 / 0.1 / 0.2) | 0.8368 ± 0.0016 |
| Equal blend (final) | 0.8364 ± 0.0016 |

Weighted − equal = +0.0004 (paired SE 0.0003); all differences are within about 1–1.5 paired SE, so the equal blend is kept. The optimism from picking the threshold on the scored OOF is small (0.8371 vs 0.8364).

Everything in `task1_experiments.ipynb` (missing-count feature, pairwise products/ratios, domain ratios, model-based imputation of age/friends/level, tree-size and regularisation variants; feature selection and imputers fitted inside each fold) stayed within fold noise of the raw-feature model, so the final pipeline keeps the raw features. This does not prove a ceiling for the data; it only means none of the variants tried here helped. Five features carry most of the signal: `crosshair_placement`, `reports_received`, `account_age_days`, `friend_network_size`, `level`.

The threshold is chosen from train OOF predictions only. Leaderboard scores are never used to choose thresholds, weights or models (competition rule: no test-set probing).

### Team export

`submissions/predictions/task1.csv` has columns `id,task1` (integer 0/1) for all 25,889 IDs in the template. Following the team convention, test row *i* is paired with sample_submission row *i* (rows are not sorted). This pairing has not been verified against the Kaggle evaluator. Check the file and build the team submission with:

```powershell
.\.venv\Scripts\python.exe scripts/build_submission.py --fill-missing
```

Local diagnostics (not in Git): `data/task1/outputs/` — `eda_summary.json`, `baseline_summary.json`, `experiments_summary.csv`, `oof_models.npy`, `test_prediction_trace.csv` (ANS id, player_id, probability, label).

### Git workflow

Work on `task-task1`, commit notebooks, this README, requirements and `submissions/predictions/task1.csv`, push, then open a Pull Request into `develop`.

## ภาษาไทย

จำแนกผู้เล่นโกง (`is_cheater`) metric คือ F2 ซึ่งให้น้ำหนัก recall มากกว่า precision

- `task1_eda.ipynb` สำรวจข้อมูล, `task1_experiments.ipynb` บันทึกการทดลองที่ไม่ช่วยให้ดีขึ้น, `task1.ipynb` คือ pipeline สุดท้ายที่เขียนไฟล์ `submissions/predictions/task1.csv`
- train มี 104,000 แถว แต่ **13,184 แถวไม่มี label** จึงใช้ 90,816 แถวที่มี label (โกง 34.9%) และ feature 31 ตัว
- ประเมินด้วย Stratified 5-fold (seed 42) จากผลทำนาย out-of-fold
- โมเดลสุดท้ายคือเฉลี่ย probability ของ LightGBM, XGBoost และ CatBoost แล้วใช้ threshold 0.1855 ที่ให้ F2 สูงสุดบน OOF ทำให้ทำนายว่าโกงประมาณ 61% ของ test ซึ่งเป็นผลของ metric ที่เน้น recall
- F2 ใน OOF ≈ 0.837 (ยังไม่ใช่คะแนน Kaggle) ค่าประมาณแบบไม่ลำเอียงจาก nested CV (เลือกน้ำหนักและ threshold ใน inner fold เท่านั้น) ได้ 0.8364 สำหรับ equal blend, 0.8368 สำหรับ weighted blend และ 0.8370 สำหรับ LightGBM เดี่ยว ต่างกันไม่เกิน noise จึงคง equal blend
- การเพิ่ม feature, เติมค่าว่างด้วยโมเดล และจูนพารามิเตอร์ (ทุกขั้นที่ fit ทำใน fold) ไม่ดีขึ้นเกินความผันผวนระหว่าง fold จึงใช้ feature ดิบ ผลนี้ไม่ได้พิสูจน์ว่าเป็นเพดานของข้อมูล
- threshold เลือกจาก OOF ของ train เท่านั้น ไม่ใช้คะแนน leaderboard เลือกค่าใด ๆ (กฎห้าม test set probing)
- ไม่ใช้ test ฝึกโมเดล ไม่ใช้ AutoML และไม่ใช้โมเดล pretrained
- ข้อมูลดิบดาวน์โหลดจาก Kaggle โฟลเดอร์ `01_binary_classification` วางที่ `data/task1/data/raw/` ไฟล์เหล่านี้ไม่อยู่ใน Git
- จับคู่แถวที่ i ของ test กับแถวที่ i ของ sample_submission ตามข้อตกลงทีม ซึ่งยังไม่ได้ยืนยันกับ evaluator ของ Kaggle

ทำงานใน branch `task-task1` แล้ว push และเปิด PR เข้า `develop`
