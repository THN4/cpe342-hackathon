# Task 3 — Player Monthly Spending Prediction

## English

One notebook: [task3.ipynb](task3.ipynb), with English and Thai explanations
separate from Python code. Select the project `.venv` kernel and run top to bottom.

### Setup and data

Run from the repository root if the environment is not already installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt
```

Inputs are `data/task3/data/raw/train.csv`, `test.csv`, `datacard.txt`,
and the versioned team template `submissions/sample_submission.csv`.
Raw data and fitted models are local files excluded from Git.

### Method and local baseline result

- 104,000 labeled rows; 32 predictors. Exclude player_id and spending_30d from X.
- Reserve 20% (20,800 rows) for validation, stratified by zero/positive spending,
  random seed 42. Fit on the remaining 83,200 rows.
- Compare a median baseline, absolute-error histogram gradient boosting,
  and log1p-target histogram gradient boosting.
- The selected absolute-error model achieved validation MAE 2,924.36 THB
  and Task 3 score 0.777280, versus 0.500036 for the median baseline.
- Refit on all labeled rows using 192 boosting iterations and predict
  all 25,889 Test rows. Handle numeric missing values natively and mark
  primary_game/platform/segment as nominal categories.

These are single-holdout model-selection results, not Kaggle scores.
Do not fit on Test or use Test pseudo-labels. No pretrained model or AutoML
framework is used. Input hashes and installed versions are recorded locally.

### Team export and trial submission

The notebook writes `submissions/predictions/task3.csv` with exactly
`id,task3`, matching every ID in the team template.
It uses the same Test-row-to-template-row convention as the team's Task 5
pipeline; see [Task 5 notes](../../doc/TASK5_PROGRESS_TH.md).
The mapping has not been independently verified against the Kaggle evaluator.

The final code cell runs the existing team builder:

```powershell
.\.venv\Scripts\python.exe scripts/build_submission.py --fill-missing
```

This preserves real available task files and fills missing tasks/IDs with
the defaults documented in [the submission guide](../../submissions/README.md).
The latest trial CSV is `submissions/output/submission.csv`; each run also
creates a timestamped history copy. Mock task scores do not reflect models.
Upload manually after reviewing the file. This notebook does not upload.

### Git workflow

Commit the Task 3 notebook, this README, requirements, and
`submissions/predictions/task3.csv` on `task-task3`.
Push that branch and open a Pull Request targeting `develop`.
The current Actions workflow runs on relevant pushes to `develop` after merge,
and attaches latest/history CSVs as a downloadable artifact.

### Local diagnostics

- `data/task3/outputs/validation_metrics.csv`
- `data/task3/outputs/validation_predictions.csv`
- `data/task3/outputs/test_prediction_trace.csv`: ANS ID, source row, player_id, THB.
- `data/task3/outputs/run_summary.json`: settings, versions, hashes, builder report.
- `data/task3/outputs/*.png`
- `data/task3/models/task3_baseline.joblib`

## ภาษาไทย

ใช้ Notebook เพียงไฟล์เดียวคือ `notebooks/task3/task3.ipynb`
มีคำอธิบายอังกฤษและไทยแยกจาก Code Cell เลือก Kernel ของ `.venv`
แล้วรันจากบนลงล่างเพื่ออ่านข้อมูล สำรวจค่าว่าง แบ่ง Validation
เปรียบเทียบ baseline ฝึกโมเดล และสร้างคำทำนาย Test

ไฟล์ส่งทีมคือ `submissions/predictions/task3.csv` คอลัมน์ `id,task3`
จับคู่ Test กับรหัส ANS ตามลำดับแถวเหมือน pipeline Task 5 ของทีม
ส่วน player_id และแถวต้นฉบับเก็บในไฟล์ trace สำหรับตรวจสอบ

ใช้ `scripts/build_submission.py --fill-missing` เพื่อรวมคำทำนายจริงของ
Task ที่มีไฟล์แล้ว และเติมค่า mock ให้ Task ที่ยังขาด ตามคู่มือ submissions
ไฟล์ทดลองส่งล่าสุดอยู่ที่ `submissions/output/submission.csv`
คะแนนรวมบน Kaggle จะได้รับผลจาก Task ที่เป็น mock ด้วย

ผลรอบแรกเฉพาะ Validation ของ Task 3 ได้คะแนน 0.777280 และ MAE 2,924.36 บาท
คะแนนนี้ใช้เลือกโมเดลในเครื่อง ยังไม่ใช่คะแนน Kaggle

ทำงานใน branch `task-task3` แล้ว push และเปิด PR เข้า `develop`
ตามคู่มือทีม เก็บข้อมูลดิบ โมเดล และไฟล์ผลลัพธ์ภายในเครื่อง
โค้ดหลักทั้งหมดของ Task 3 อยู่ใน Notebook
