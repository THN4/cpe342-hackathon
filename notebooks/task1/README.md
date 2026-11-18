# Task 1 — Anti-Cheat Pre-Filter

## English

Binary classification of `is_cheater`; metric **F2** (recall-weighted).

### Notebooks

| Notebook | Purpose |
| --- | --- |
| [task1_eda.ipynb](task1_eda.ipynb) | Data exploration: target, missing values, ranges, per-feature AUC, train/test shift |
| [task1_experiments.ipynb](task1_experiments.ipynb) | Feature engineering, model-based imputation, feature subsets, hyperparameters (record of what did **not** help) |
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

Everything in `task1_experiments.ipynb` (missing-count feature, pairwise products/ratios, domain ratios, model-based imputation of age/friends/level, tree-size and regularisation variants) landed within 0.835–0.838 F2, i.e. inside fold noise. The ceiling for this data therefore appears to be about F2 0.837 and the final pipeline keeps the raw features. Five features carry most of the signal: `crosshair_placement`, `reports_received`, `account_age_days`, `friend_network_size`, `level`.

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
- F2 ใน OOF ≈ 0.837 (ยังไม่ใช่คะแนน Kaggle) การเพิ่ม feature, เติมค่าว่างด้วยโมเดล และจูนพารามิเตอร์ให้ผลอยู่ในช่วง 0.835–0.838 เท่ากับความผันผวนระหว่าง fold จึงใช้ feature ดิบ
- ไม่ใช้ test ฝึกโมเดล ไม่ใช้ AutoML และไม่ใช้โมเดล pretrained
- ข้อมูลดิบดาวน์โหลดจาก Kaggle โฟลเดอร์ `01_binary_classification` วางที่ `data/task1/data/raw/` ไฟล์เหล่านี้ไม่อยู่ใน Git
- จับคู่แถวที่ i ของ test กับแถวที่ i ของ sample_submission ตามข้อตกลงทีม ซึ่งยังไม่ได้ยืนยันกับ evaluator ของ Kaggle

ทำงานใน branch `task-task1` แล้ว push และเปิด PR เข้า `develop`
