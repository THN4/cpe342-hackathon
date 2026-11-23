# Task 1: Anti-Cheat Pre-Filter

## 23 November 2026 update — Macro F2

The team records **Macro F2 over classes 0 and 1** as the competition metric in
[`ALL_Kaggle.ipynb`](../ALL/ALL_Kaggle.ipynb). The competition pages could not be
read directly from this environment. This update keeps the imputed LightGBM
model and changes the threshold objective from Binary F2 to Macro F2.

| Procedure | Macro F2 on reserved Train rows |
| --- | ---: |
| Imputed LightGBM, prior binary threshold policy | 0.735106 |
| Imputed LightGBM, Macro F2 threshold | **0.782563** |
| Fixed raw blend, Macro F2 threshold | 0.783558 |
| Optuna-tuned raw blend, Macro F2 threshold | 0.779799 |

The same imputed model improved by **0.047457** on 18,164 reserved rows
(paired bootstrap interval 0.04115–0.05385, conditional on the fitted models
and this holdout). The 16-trial Optuna blend scored below the fixed blend, so
this change retains the imputed model and corrects only its decision rule.
The holdout was reserved from the current search and overlaps historical
Train experiments. The change has no observed Kaggle score.

Run [`task1.ipynb`](task1.ipynb) to calibrate on pooled three-fold Train OOF
probabilities and generate the revised team CSV. This run selected cutoff
**0.38450662** and exported 25,889 rows, including 10,503 positives.
The [validation record](task1_macro_validation_20261123.json) contains the
split, comparisons and tuning settings. The prior CSV can be recovered from
[`69bab76`](https://github.com/THN4/cpe342-hackathon/blob/69bab76/submissions/predictions/task1.csv).

**ภาษาไทย:** รุ่นนี้ใช้โมเดลเดิม แต่เลือก threshold ด้วย Macro F2 ทำให้คะแนน
ชุดกันไว้เพิ่มจาก 0.735106 เป็น 0.782563 ส่วน blend ที่จูน Optuna แพ้ blend เดิม
ที่ใช้ Macro F2 จึงยังเก็บโมเดลเดิม ผลคะแนน Kaggle ของ CSV ใหม่นี้ยังไม่ทราบครับ

## Historical experiment — 21 November 2026

The results below used Binary F2. They document the previous model and CSV.

## English

**Experimental candidate, not a confirmed replacement for the previous best submission.** Exploratory nested F2 improves by 0.000826, below our minimum promotion gain of 0.001. The earlier pooled-threshold variant failed confirmation. This candidate has no measured Kaggle score yet.

### Files and setup

| File | Purpose |
| --- | --- |
| [task1.ipynb](task1.ipynb) | Main notebook: Train-only threshold fitting, refit, Task 1 CSV export |
| [task1_pipeline.py](task1_pipeline.py) | Fold-local reconstruction, classifiers, and threshold rules |
| [task1_experiments.ipynb](task1_experiments.ipynb) | Recorded evidence and optional reproduction |
| [task1_improvement_experiments.py](task1_improvement_experiments.py) | Reproduce finalist confirmation/nested comparisons without reading Test |
| [task1_validation_20261121.json](task1_validation_20261121.json) | All results, hashes, versions, and limitations |
| [task1_eda.ipynb](task1_eda.ipynb) | Existing exploratory analysis; not used to generate this candidate |

Use the project `.venv` as the notebook kernel. English and Thai explanations are separated. Only `task1.ipynb` writes the team prediction file.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebooks/task1/requirements.txt
```

Download Task 1 `train.csv`, `test.csv`, and `datacard.txt` into `data/task1/data/raw/`. The template is `submissions/sample_submission.csv`. Raw data, models, and detailed outputs are excluded from Git.

This run used Python 3.13.15, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, and CatBoost 1.2.10. Requirements are not pinned; different environments can change predictions. Input hashes and installed versions are recorded locally. Earlier input hashes are unavailable, so a different/older dataset has **not** been established as the cause of the previous score decrease.

### Data and method

Target: `is_cheater`; metric: **F2**, emphasizing recall. Train has 104,000 rows, including 90,816 labeled and 13,184 unlabeled rows. Only labeled rows fit the binary classifier. Test has 25,889 rows. Exclude `player_id` from predictors.

The reference is the peer's equal-probability LightGBM/XGBoost/CatBoost blend. The candidate is a single LightGBM with **33 inputs**: all 31 original features plus reconstructed copies of `account_age_days` and `friend_network_size`. Each copy preserves observed values and fills missing values using a LightGBM regressor on the other 30 raw features. Original columns retain their NaNs.

Reconstructors fit only the current fitting fold plus observed feature values from unlabeled **Train** rows. Inner/outer validation rows are excluded from reconstruction fitting. No inferred `is_cheater` labels are used. Classifier: 600 trees, learning rate 0.02, 31 leaves, minimum child size 40, row/column sampling 0.8, seed 42. Reconstructors: 200 trees, learning rate 0.05, 31 leaves, minimum child size 50, L2 penalty 5, seed 42.

The exported candidate uses the **median of three individually optimized inner-fold F2 thresholds**. The alternative rules were pooled inner-OOF F2 maximization and calibrated expected-F2 maximization. All preprocessing and threshold fitting occur inside each evaluated outer training partition.

### Validation evidence

Reserve a stratified 20% confirmation split (seed 20261121): 72,652 development rows, 18,164 confirmation rows. Screen 22 candidates with development-only three-fold OOF predictions (seed 42): ratios/logs, skill differences, splines, histograms, mixture copulas, alternative trees, weights, missing-value augmentation, blends, and reconstruction. The selected reconstructed LightGBM had development F2 **0.837773** versus reference **0.836195**; these are threshold-tuned selection scores.

Freeze that candidate and its pooled threshold before evaluating confirmation once:

| Procedure | Confirmation F2 |
| --- | ---: |
| Raw three-model blend | 0.835684 |
| Reconstructed LightGBM, pooled threshold | 0.834882 |
| Difference | **-0.000803** |

**Confirmation failed.** The confirmation outcomes were not used to adjust thresholds. A later replay of this split is not independent evidence.

Subsequently compare three model procedures and three threshold rules using **exploratory nested 5 x 3 CV** on all labeled Train (outer seed 342, inner seed 7). Evaluate each outer validation row exactly once:

| Procedure | Pooled outer F2 | Gain | Winning folds |
| --- | ---: | ---: | ---: |
| Raw blend, pooled inner threshold (reference) | 0.836795 | 0 | — |
| Reconstructed LightGBM, median inner thresholds | **0.837621** | **+0.000826** | **5/5** |
| Reconstructed LightGBM, pooled inner threshold | 0.837578 | +0.000783 | 5/5 |
| Reconstructed LightGBM, expected-F2 threshold | 0.837497 | +0.000702 | 4/5 |
| Raw LightGBM, expected-F2 threshold | 0.837314 | +0.000519 | 4/5 |

All nine comparisons are recorded in the validation JSON. The predeclared gate for this additional comparison required gain **at least 0.001 and at least 4/5 winning folds**. **None passed.** The median-threshold candidate is exported as a reviewable experiment for the requested trial, not automatically promoted as champion.

The nested result is **not independent confirmation**: the model family was selected using overlapping development data, and the threshold rule was selected among these nine results. Fold separation prevents direct preprocessing/threshold leakage within each procedure, but does not remove selection optimism. The median candidate has no untouched confirmation result.

A descriptive paired bootstrap on the fixed nested OOF decisions gives an approximate gain interval `[0.0000015, 0.0016236]`. This conditions on fitted decisions and ignores model selection and dependence from overlapping CV training sets. It is not definitive statistical evidence.

### Final refit and outputs

Generate three-fold OOF probabilities on all labeled Train (seed 7) to fit the selected threshold rule. The final threshold is **0.1833146742446101**; calibration F2 is **0.837569**, a post-selection/threshold-fitting score, not an unbiased validation result. Refit the classifier on all labeled Train and reconstructors on permitted observed Train features, then predict Test once.

- `submissions/predictions/task1.csv`: exactly `id,task1`, 25,889 rows, binary labels; **15,764 positives** in this run.
- `data/task1/models/task1_imputed_candidate.joblib`: local native model bundle and threshold.
- `data/task1/outputs/candidate_20261121/`: local threshold-training OOF, Test row/ID/probability trace, and run summary.

IDs follow the existing team convention: sample-template IDs paired with source Test row order. The hidden evaluator mapping has not been independently verified. Checks cover unique IDs, row order, schema, binary labels, saved-model reload parity, and unchanged Task 2–5 hashes. No combined submission is created and no Kaggle submission is made.

### Previous submission comparison

Downloaded artifacts from [Actions 24](https://github.com/THN4/cpe342-hackathon/actions/runs/44613062504) and [Actions 25](https://github.com/THN4/cpe342-hackathon/actions/runs/44892128977) differ in **167 Task 1 labels**; Task 2–5 labels are identical. The user reported team Kaggle scores **0.76225 → 0.76196**, describing the newer submission as the Task 1 rerun. Associating those scores with these runs is inferred from that description, not verified against Kaggle history. Team scores are not Task 1 F2.

The [previous prediction file](https://github.com/THN4/cpe342-hackathon/blob/d62149d333c8df06e778cda4e7018a2d7ab76f9c/submissions/predictions/task1.csv) remains available for rollback. This update does not establish a new Kaggle best.

### Reproduction and checks

Run `task1.ipynb` to export only Task 1 predictions. Reproduce finalist comparisons without reading Test or changing submissions:

```powershell
.\.venv\Scripts\python.exe notebooks/task1/task1_improvement_experiments.py --mode all
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task1_pipeline.py -v
```

Use `--mode confirmation` or `--mode nested` for one comparison. Results go into a new timestamped directory under `data/task1/outputs/improvement_runs/`. The script reproduces the finalist comparisons, not every discarded screen candidate. Replaying confirmation does not create a new independent holdout.

Seven focused tests cover reconstruction fitting boundaries, preservation of raw inputs/order, identifier exclusion, ensemble averaging, and threshold calculations. The main notebook was executed end to end and its CSV/saved-model outputs checked locally.

### Report insights

- F2 needs a recall-oriented threshold. Choose it on training partitions and evaluate on separate validation partitions.
- Reconstruction preserves original missingness while adding a small exploratory gain.
- Ratios, complex density models, weights, and ensembles did not clearly beat this simpler candidate during screening.
- Development gains can disappear on confirmation; document failures as well as wins.
- Further reuse of the same data does not create independent evidence. Respect submission limits and avoid leaderboard-driven threshold searches.

## ภาษาไทย

**สถานะ: รุ่นทดลอง ยังไม่ยืนยันว่าดีกว่าคะแนน Kaggle เดิม**

### วิธีทำ

Task 1 ทำนาย `is_cheater` โดยใช้ F2 ซึ่งเน้น recall เราใช้ Train ที่มีคำตอบ 90,816 แถวฝึกตัวจำแนก และตัด `player_id` ออกจาก feature

เพิ่ม feature จาก 31 เป็น 33 ตัว โดยสร้างสำเนาที่เติมค่าว่างของ `account_age_days` และ `friend_network_size` ด้วย LightGBM regressor แล้วใช้ LightGBM classifier คอลัมน์เดิมและค่าว่างเดิมยังอยู่ โมเดลเติมค่าฝึกภายใน fitting fold และใช้ค่า feature ที่สังเกตได้จากแถว Train ที่ไม่มี label เพิ่มได้ โดยไม่ได้สร้าง label การโกงขึ้นมาเอง ไม่มีข้อมูลภายนอก โมเดลสำเร็จรูป AutoML หรือ Test ในการฝึก

เลือก threshold ด้วย median ของ threshold ที่ให้ F2 ดีที่สุดใน inner folds ทั้งสาม แทนค่าที่ดีที่สุดจาก OOF รวมเพียงค่าเดียว

### ผลและข้อจำกัด

- ทดลองเบื้องต้น 22 แบบ แล้วเลือกวิธีเติมค่า แต่รุ่น pooled threshold **แพ้บน confirmation**: 0.834882 เทียบ 0.835684
- จากนั้นทดลอง nested CV แบบ 5 outer / 3 inner folds รุ่นเติมค่าและ median threshold ได้ **0.837621** เทียบ **0.836795** เพิ่มประมาณ **0.000826** และดีกว่าทั้งห้า outer folds
- ผลเพิ่มต่ำกว่าเกณฑ์ 0.001 จึง **ไม่ผ่านเกณฑ์เลื่อนเป็นรุ่นหลัก** การเลือกวิธีจาก nested รอบนี้ยังมีความเอนเอียงจากการลองหลายแบบ ไม่มี holdout ใหม่ยืนยันรุ่น median
- ค่า 0.837569 ในขั้นฝึก threshold สุดท้ายเป็นคะแนนหลังเลือกวิธีและปรับ threshold ไม่ใช่ผลทดสอบอิสระหรือคะแนน Kaggle
- Actions สองรอบเดิมต่างเฉพาะ Task 1 จำนวน 167 แถว ผู้ใช้รายงานคะแนนรวมลดจาก 0.76225 เป็น 0.76196 แต่เราไม่ได้อ่านประวัติ Kaggle โดยตรง และยังพิสูจน์ไม่ได้ว่าเกิดจาก dataset เก่า

### วิธีใช้

เปิด `task1.ipynb` แล้ว Run All ด้วย kernel `.venv` Notebook สร้างเฉพาะ `submissions/predictions/task1.csv` ไม่สร้างไฟล์รวมและไม่ส่ง Kaggle อัตโนมัติ รอบนี้ใช้ threshold 0.1833146742446101 ได้ 25,889 แถว เป็น class 1 จำนวน 15,764 แถว

ดูผลและวิธีทดลองซ้ำใน `task1_experiments.ipynb` และ `task1_validation_20261121.json` ไฟล์รุ่นก่อนยังเรียกคืนได้จาก Git history การส่งรุ่นนี้เป็นการทดลอง ยังรับประกันไม่ได้ว่าคะแนนจะเพิ่ม
