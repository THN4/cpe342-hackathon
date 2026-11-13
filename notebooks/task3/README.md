# Task 3 - Improved Monthly Spending Prediction

## English

Use one notebook: [task3.ipynb](task3.ipynb). English and Thai explanations
are separate from Python code. Select the project `.venv` kernel and run top to bottom.

### Setup and supplied data

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt
```

Inputs: `data/task3/data/raw/train.csv`, `test.csv`, `datacard.txt`,
and `submissions/sample_submission.csv`. Keep raw inputs unchanged.
Only supplied Train is used for fitting or model selection.

### What changed

- Preserve the original seed-42 80/20 holdout and original baseline for comparison.
- Add 12 deterministic row-wise features to the 32 original predictors:
  missingness count, playtime, ratios, spending differences and log transforms.
  Undefined ratios become missing; no fitted preprocessing statistics or targets
  enter feature construction.
- Compare an original-feature tuned regressor, an engineered-feature regressor,
  and a two-stage model. The latter classifies positive spending, then predicts
  amounts using only positive-spending fitting rows.
- Compare a fixed 50/50 blend of the tuned direct regressor and two-stage model.
  The spending gate is fixed at probability 0.5. Test is never used to tune either.
- Reset candidate results when rerunning the training cell, avoiding stale scores.
- Default to exporting Task 3 only; the teammate combines tasks and submits.

### Validation results

Primary holdout: 83,200 fitting rows and 20,800 validation rows, seed 42,
stratified by zero versus positive spending.

| Model | MAE (THB) | Task 3 score |
| --- | ---: | ---: |
| Original baseline | 2,924.36 | 0.777280 |
| Tuned original features | 2,820.99 | 0.783447 |
| Engineered-feature regressor | 2,834.32 | 0.782647 |
| Two-stage spending model | 2,810.34 | 0.784088 |
| Fixed 50/50 blend (selected) | **2,781.80** | **0.785811** |

The selected blend reduces primary-holdout MAE by **4.87%** relative to the original.
It also improves on the unchanged baseline in two additional split checks:

| Split seed | Original MAE | Selected MAE | Original score | Selected score |
| --- | ---: | ---: | ---: | ---: |
| 42 | 2,924.36 | 2,781.80 | 0.777280 | 0.785811 |
| 73 | 3,137.03 | 2,979.58 | 0.778111 | 0.786874 |
| 123 | 3,008.59 | 2,878.21 | 0.776060 | 0.783665 |

These are overlapping holdouts and include the model-selection split.
They check split sensitivity, not an independent final Test estimate.
None of these values is a Kaggle score. No Kaggle submission was made.

### Final refit and prediction

Refit the selected bundle on all 104,000 labeled rows, fixing each component's
iteration count from the original fitting run and disabling internal early stopping.
The direct model uses 396 iterations, the spender classifier 111,
and the positive-amount regressor 430.
Predict all 25,889 Test rows with the same deterministic feature function.

The joblib output is a dictionary of ordinary scikit-learn estimators, feature names
and blend settings. Define `make_features` and `predict_candidate` from the notebook
before using that bundle. No custom estimator class is pickled.

### Handoff to the team

Commit only the Task 3 notebook, this README, requirements when changed,
and `submissions/predictions/task3.csv` with exactly `id,task3`.
The export follows the team's existing Test-row-to-ANS-row convention
documented in [Task 5 notes](../../doc/TASK5_PROGRESS_TH.md).
Original player IDs and row numbers are retained in a local trace.

Push `task-task3` and open a PR targeting `develop`; the user reviews and merges it.
The teammate combines tasks and submits to Kaggle. The shared Actions workflow
produces the downloadable submission artifact after merge.

`BUILD_TRIAL_SUBMISSION = False` is the default. Set it to True only to
run the existing shared builder locally with `--fill-missing`.
Other tasks' prediction files are never rewritten by this notebook.

### Local diagnostics (excluded from Git)

- `data/task3/outputs/validation_metrics.csv`
- `data/task3/outputs/validation_predictions.csv`
- `data/task3/outputs/split_sensitivity.csv`
- `data/task3/outputs/test_prediction_trace.csv`
- `data/task3/outputs/run_summary.json`
- `data/task3/outputs/*.png`
- `data/task3/models/task3_improved.joblib`

`RUN_SPLIT_CHECKS = True` reproduces both additional splits.
Keep the split and seed fixed while comparing candidate changes.
No AutoML framework, pretrained model, Test fitting or pseudo-labeling is used.

## ภาษาไทย

ใช้ Notebook เพียงไฟล์เดียวคือ `notebooks/task3/task3.ipynb`
มีคำอธิบายอังกฤษและไทยแยกจาก Code Cell รุ่นนี้ยังใช้ Validation ชุดเดิม
เพื่อเทียบกับ baseline อย่างตรงกัน เพิ่ม feature 12 ตัว ทดลองปรับพารามิเตอร์
โมเดลสองขั้น และเฉลี่ยคำตอบแบบ 50/50 ที่กำหนดน้ำหนักไว้คงที่

ผลที่เลือกได้ MAE 2,781.80 บาท จากเดิม 2,924.36 บาท ลดลง 4.87%
คะแนน Task 3 ในเครื่องเพิ่มจาก 0.777280 เป็น 0.785811
และดีขึ้นเมื่อแบ่งข้อมูลตรวจซ้ำด้วย seed 73 และ 123
แต่ชุดตรวจเหล่านี้ซ้อนทับกัน จึงยังไม่ใช่คะแนนทดสอบอิสระหรือคะแนน Kaggle

ฝึกโมเดลสุดท้ายด้วย Train ทั้งหมดโดยไม่ใช้ Test ฝึกหรือเลือกโมเดล
ส่งออกเฉพาะ `submissions/predictions/task3.csv` ให้เพื่อนรวมกับ Task อื่นและส่งต่อ
ค่าเริ่มต้นจะไม่สร้างไฟล์รวมในเครื่อง และไม่ส่ง Kaggle อัตโนมัติ

ส่งงานผ่าน PR เข้า `develop` ให้ผู้ใช้กด merge เอง
จากนั้น Actions จึงสร้าง artifact ให้ทีมดาวน์โหลดตามขั้นตอนเดิม
ไฟล์ของ Task 4/5 เป็นงานของเพื่อนและไม่ได้แก้ไขในงานนี้
