# Task 4 — Game Title Detection

## 23 November 2026 update — frozen EfficientNet experiment

The supplied image archive contains 31,546 labeled Train screenshots and 25,889
Test screenshots. Its `test.csv` hash matches the corrected ID/file-name release
documented below. The experiment opened only `train.csv` and the referenced
`train/` images. EfficientNet-B0 used permitted ImageNet weights, with no parameter
updates during feature extraction. A 12-trial Optuna study tuned logistic
regularization and class weights on fixed embeddings. Pixel hashes grouped
duplicates before splitting Train; the scaler fitted only the fitting partition.

On 6,310 reserved Train images, Macro F1 rose from **0.793256** with the fixed
frozen head to **0.817026** with the tuned head. Several capped logistic fits
reported a convergence warning at 250 iterations. The team's fine-tuned B0
previously reported **0.959766** on its separate 3-fold CV. We have no paired
comparison showing a gain over that team model, so the existing Task 4 CSV is
retained. See [the run record](optuna_validation_20261123.json).

Install the regular Task 4 requirements and `optuna==5.1.0`, then run with GPU:

```powershell
python notebooks/task4/optuna_task4.py --image-zip "<official archive.zip>" --trials 12
```

For a CPU experiment, pass `--train-artifact-dir` with the existing team's
`run_metadata.json`, `fold_assignments.csv`, `oof_predictions.csv` and
`oof_probabilities.npy` to evaluate small class decision offsets. This mode
requires Train OOF artifacts from the same model run and uses grouped
calibration within each fold. It does not require access to Test images or
Test probabilities. No offsets were promoted in this round.

**ภาษาไทย:** การจูนหัวจำแนกบน EfficientNet ที่ตรึงน้ำหนักช่วยให้ Macro F1
ของรุ่นทดลองเพิ่มเป็น 0.817026 แต่ยังไม่มีผลบนชุดเดียวกันที่ชนะโมเดลทีม
ที่ fine-tune จึงเก็บ CSV เดิมไว้

## English

Five-class screenshot classification. Metric: **Macro F1**, with the numeric class mapping
from [datacard.txt](../../data/task4/datacard.txt). The purpose is to route support tickets
to the right game specialists and assist screenshot review for reward campaigns.

### Files, setup and inputs

| File | Purpose |
| --- | --- |
| [task4_game_title_detection.ipynb](task4_game_title_detection.ipynb) | Image audit, grouped CV, fine-tuning, OOF evaluation and test export |
| [task4_colab.ipynb](task4_colab.ipynb) | Colab GPU: Kaggle downloads, 20 epochs, patience 5, Drive checkpoints and resume |
| [README_COLAB_TH.md](README_COLAB_TH.md) | Colab setup, official data inputs, resume and team export instructions |
| [requirements.txt](requirements.txt) | Task 4 dependencies |
| [Test-data update notes](../../doc/TASK4_TEST_UPDATE_20261112.md) | Corrected official test IDs and filename-based alignment |

Run from the repository root or `notebooks/task4/`, using the `.venv-task4` kernel.
For a new Windows/NVIDIA environment, run from the repository root:

```powershell
python -m venv .venv-task4
.\.venv-task4\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv-task4\Scripts\python.exe -m pip install -r notebooks/task4/requirements.txt
```

Inputs are `data/task4/data/raw/train.csv`, `test.csv`, `train/`, `test/`, and `datacard.txt`.
The local shared template is `data/sample_submission.csv`; the versioned team/CI copy is
`submissions/sample_submission.csv`. Raw images, models and local diagnostics are excluded from Git.
The competition package links to a separate image archive; see the [original data README](../../data/task4/README.md).
If a Kaggle download is required, put `KAGGLE_API_TOKEN` in the repository-root `.env`,
using [.env.example](../../.env.example). Existing local data can be used without logging in again.

The notebook currently defaults to `TRAIN_MODEL=False`: it loads existing compatible checkpoints.
Set `TRAIN_MODEL=True` to reproduce training, or when no checkpoints/metadata are available.
The evaluation below was recomputed from the new nine-epoch OOF artifacts on **15 November 2026**;
this README update did not retrain the model or change predictions.

### Data findings

- **31,546 labeled training screenshots** and **25,889 test screenshots**; all five classes are present.
- Training labels are game names in the original local `class` column; they are encoded to `0–4`.
  The loader also supports numeric labels and filename columns in the newer archive schema.
- The corrected test file has `id,file_name,label`: `id` is the official ANS ID,
  `file_name` identifies the screenshot, and `label` is empty. Test labels are not used.
- The largest class, 7-11 Knights, has **12,429 images (39.40%)**; Roblock has
  **3,188 (10.11%)**, a **3.90:1** count ratio. Macro F1 is therefore more informative
  about minority-game performance than accuracy alone.
- The saved training audit contains **zero duplicate pixel hashes**. Hash grouping is still
  enabled to keep exact duplicates together if later data contains them.

### Method and cross-validation design

- **Model:** EfficientNet-B0 with ImageNet-pretrained weights and a five-class linear head.
- **Preprocessing:** RGB conversion, whole-image resize to `128×256` (height×width), and
  ImageNet normalization. Training adds modest color jitter; validation/test transforms
  are deterministic. No random crop or flip is used, retaining the whole HUD layout.
- **CV:** `StratifiedGroupKFold`, **3 folds**, shuffle enabled, split seed **342**.
  Groups are hashes of decoded RGB pixels; `GROUP_COLUMN=None` in the measured run.
  Every labeled image receives an OOF prediction from one model that did not train on it.
- **Training:** up to **9 epochs per fold**, batch size **32**. Freeze the backbone for
  the first epoch, then fine-tune it. AdamW uses backbone/head learning rates
  `1e-4/1e-3`, weight decay `1e-4`, cosine scheduling and gradient clipping at `1.0`.
  Cross-entropy class weights are computed **only from that fold's training rows**.
  Mixed precision is used on CUDA; patience is 4 epochs.
- **Selection:** save the checkpoint with the highest validation Macro F1 in each fold.
  The best observed checkpoint was epoch **9 in all three folds**.
- **Final test inference:** average the five-class probabilities of the three selected
  fold models, then take argmax. The current pipeline does **not** refit one model on
  all 31,546 rows, and does not train on Test or use pseudo-labels.

### CV results — local validation, not Kaggle scores

| Fold (displayed 1–3) | Train rows | Validation rows | Best epoch | Macro F1 | Accuracy |
| --- | --- | --- | --- | --- | --- |
| 1 | 21,030 | 10,516 | 9 | 0.961937 | 0.967668 |
| 2 | 21,031 | 10,515 | 9 | 0.957589 | 0.964622 |
| 3 | 21,031 | 10,515 | 9 | 0.959773 | 0.965668 |

Mean fold Macro F1 is **0.959766 ± 0.002174**
(sample standard deviation, `ddof=1`, three folds; not a confidence interval).
The pooled OOF result below is calculated over all 31,546 predictions; pooled F1
need not equal the arithmetic mean of fold F1 because F1 is nonlinear.

| Model / reference | Macro F1 | Weighted F1 | Accuracy |
| --- | --- | --- | --- |
| Always predict 7-11 Knights (reference computed on the same labels) | 0.113055 | — | 0.393996 |
| **EfficientNet-B0, pooled OOF** | **0.959766** | **0.965938** | **0.965986** |

There are **1,073 incorrect OOF predictions (3.40%)**.
OOF measures the selected single model on each held-out fold. It is **not** an independent
validation score of the three-model test ensemble; no ensemble gain is claimed here.

### Comparison with the previous six-epoch run

| Saved run | Best epochs by fold | Pooled OOF Macro F1 | OOF accuracy | Incorrect OOF images |
| --- | --- | --- | --- | --- |
| Previous: 6 epochs | 6 / 6 / 6 | 0.952511 | 0.959424 | 1,280 |
| **Latest: 9 epochs** | **9 / 9 / 9** | **0.959766** | **0.965986** | **1,073** |

Macro F1 increased by **0.007255** (0.7255 percentage points), accuracy by
**0.6562 percentage points**, and OOF errors fell by **207 images (16.17%)**.
The saved fold-assignment artifact is unchanged, so this uses the same validation partition.
This was a new training run, not continuation of a saved epoch-6 model. The cosine
scheduler uses T_max=EPOCHS, so changing 6 to 9 also changes the learning-rate trajectory;
the improvement cannot be attributed solely to three extra passes at an otherwise fixed schedule.
The comparison reuses the same validation folds for model selection, not an independent test.

### Per-class OOF performance

| Class | Game | Support | Train share | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 7-11 Knights | 12,429 | 39.40% | 0.9779 | 0.9848 | 0.9814 |
| 1 | FiveN | 4,407 | 13.97% | 0.9633 | 0.9530 | 0.9581 |
| 2 | Free Fried | 5,596 | 17.74% | 0.9601 | 0.9644 | 0.9623 |
| 3 | PUBE | 5,926 | 18.79% | 0.9576 | 0.9555 | 0.9565 |
| 4 | Roblock | 3,188 | 10.11% | 0.9483 | 0.9329 | 0.9405 |

Confusion matrix: **rows are true classes; columns are predicted classes**.

| True / predicted | 7-11 Knights | FiveN | Free Fried | PUBE | Roblock |
| --- | --- | --- | --- | --- | --- |
| 7-11 Knights | 12,240 | 37 | 38 | 54 | 60 |
| FiveN | 77 | 4,200 | 40 | 47 | 43 |
| Free Fried | 64 | 25 | 5,397 | 95 | 15 |
| PUBE | 63 | 38 | 119 | 5,662 | 44 |
| Roblock | 72 | 60 | 27 | 55 | 2,974 |

### Insights for the combined report

1. **The new run improves overall CV performance.** Fold Macro F1 spans
   0.957589–0.961937, with sample SD 0.002174. Each fold improves over the saved six-epoch
   result, but three folds and reused validation data do not establish generalization to every source.
2. **Roblock remains hardest, and recall did not improve uniformly.** 7-11 Knights has
   F1 0.9814, while Roblock has F1 0.9405, precision 0.9483 and recall 0.9329.
   Roblock F1 improved from 0.9323 mainly alongside a precision increase; its recall is
   slightly below the prior 0.9335. A higher aggregate score does not mean every class metric improves.
3. **PUBE and Free Fried remain the main confusion pair.** PUBE→Free Fried occurs 119 times
   and Free Fried→PUBE 95 times: **214 errors, 19.94% of all OOF errors** (previously 238).
   These classes remain a priority for manual error inspection. The matrix alone does not
   establish whether visual similarity, overlays or label quality caused the errors.
4. **Fewer total errors do not guarantee safer confidence thresholds.** At confidence
   at least 0.90, **438 of 30,084 predictions are wrong (1.46%)**; the six-epoch run had
   345 of 29,109 wrong (1.19%). Coverage and model confidence also changed. This is not a
   full calibration evaluation, but it shows that accuracy alone cannot select an automatic
   routing threshold. Reviewing only low-confidence cases would still miss 438 errors.
5. **The nine-epoch run still has not demonstrated a plateau.** All three folds completed
   9 epochs and selected epoch 9. Early stopping was configured with patience 4 but did not
   trigger in this run. More epochs are a possible experiment, not a guaranteed improvement.
   No ablation isolates pretraining, augmentation, class weighting or ensemble gain.
6. **Correct identity alignment matters independently of model quality.** The official
   test update changed the image attached to every row versus the old file. Matching the
   previous cached predictions by filename changed **20,493 submitted class values** without
   retraining at that time. The current team file has subsequently been regenerated using
   the new nine-epoch models. Both use official ANS ID matching, not the old row-order rule.

The final test predictions have a different class mix from the training labels:

| Game | Train label share | Predicted test count | Predicted test share |
| --- | --- | --- | --- |
| 7-11 Knights | 39.40% | 5,542 | 21.41% |
| FiveN | 13.97% | 5,058 | 19.54% |
| Free Fried | 17.74% | 4,062 | 15.69% |
| PUBE | 18.79% | 6,910 | 26.69% |
| Roblock | 10.11% | 4,317 | 16.68% |

These are **predicted** test shares, not ground-truth class frequencies. The difference
is a reason to inspect possible distribution shift, not evidence that label shift has
been established. Do not alter predictions just to force the test mix to match Train.

### Evaluation limitations and next experiments

- The validation fold selects the best epoch and also supplies the reported OOF score;
  checkpoint selection can introduce optimism. Use a separate holdout or nested/repeated
  evaluation for stronger claims after further model/hyperparameter selection.
- Pixel hashes prevent exact duplicates from crossing folds, but not nearby video
  frames or screenshots from the same stream, player or session. Those identifiers
  were not grouped in this run. If available, use source/session groups in a follow-up CV.
- There is no measured calibration, latency, support-routing time saving, or reward-fraud
  detection result. This is game identification, not proof that a screenshot is genuine.
- Pretraining and the three-model ensemble are implementation choices; their incremental
  benefits were not measured against matched scratch/single-model experiments here.
- Next work: inspect the PUBE/Free Fried and Roblock errors, run source-aware validation,
  test longer fine-tuning, and measure calibrated review coverage versus residual errors.

### Team export and reproducibility

The notebook writes [submissions/predictions/task4.csv](../../submissions/predictions/task4.csv)
with exactly `id,task4`, integer classes `0–4`, and all **25,889 official ANS IDs**.
Images are loaded using `file_name`; predictions are joined by `id`, regardless of row order.
The corrected test CSV SHA-256 is
`e04403485355a19e78c08422d7e25854fabf320538346038e18ec0d189595344`.

Build the combined team submission from the repository root:

```powershell
python scripts/build_submission.py
```

The latest combined CSV is `submissions/output/submission.csv`, with timestamped copies
in `submissions/output/history/`. Missing tasks/IDs are filled with **0**; available
predictions are retained. The notebook does not upload to Kaggle.

Local evidence used for these tables (not tracked in Git):

- `data/task4/outputs/oof_predictions.csv`: true/predicted classes, fold and confidence.
- `data/task4/outputs/oof_probabilities.npy`: OOF probabilities, checked against argmax predictions.
- `data/task4/outputs/fold_assignments.csv`: image names, labels, pixel hashes and fold IDs.
- `data/task4/outputs/training_history.csv`: all 27 fold/epoch records from the nine-epoch run.
- `data/task4/outputs/run_metadata.json`: mapping, image size, seeds, best epochs and recorded OOF score.
- `data/task4/outputs/cv_report_summary.json`: recomputed fold/per-class metrics and confusion matrix.
- `data/task4/outputs/test_data_update.json`: test-update audit and original-file backup locations.
- `data/task4/models/efficientnet_b0_fold0.pt` through `fold2.pt`: selected checkpoints.

Internal fold IDs in CSVs are `0–2`; the README displays them as `1–3`.
The saved run uses PyTorch `2.7.1+cu126`, seed 342 and the datacard class mapping.
Recompute report numbers by joining the saved OOF/fold artifacts on image filename,
checking label/fold agreement, then computing Macro F1 and the confusion matrix.

Work on `task-task4`, commit the notebook, this README, requirements and team prediction
file, then open a Pull Request into `develop`.

## ภาษาไทย — สรุปสำหรับรวมรายงาน

Task 4 จำแนกเกมจาก screenshot เพื่อช่วยส่งต่อ ticket และช่วยตรวจภาพในกิจกรรมรับรางวัล
ใช้ข้อมูลฝึก 31,546 ภาพและ test 25,889 ภาพ แบ่งเป็น 5 คลาสตาม datacard:
0=7-11 Knights, 1=FiveN, 2=Free Fried, 3=PUBE และ 4=Roblock
คลาสใหญ่สุดมีสัดส่วน 39.40% และเล็กสุด 10.11% จึงประเมินด้วย Macro F1
และจัดการความไม่สมดุลด้วย weighted cross-entropy ซึ่งคำนวณน้ำหนักจาก training fold เท่านั้น
ไม่ได้ปรับจำนวนภาพให้ทุกคลาสเท่ากันด้วย oversampling หรือ undersampling

โมเดลคือ EfficientNet-B0 เริ่มจากน้ำหนัก ImageNet ใช้ภาพ RGB ขนาด 128×256
และ normalization ตาม ImageNet เพิ่ม color jitter เล็กน้อยเฉพาะภาพฝึก ไม่ crop หรือ flip
ประเมินด้วย StratifiedGroupKFold 3 folds, seed 342 และใช้ pixel hash จัดกลุ่มภาพซ้ำ
รอบล่าสุดฝึกใหม่ครบ **9 epochs ต่อ fold รวม 27 บันทึก fold/epoch**
freeze backbone ใน epoch แรกแล้ว fine-tune ต่อ โดยใช้ AdamW กับ cosine learning-rate schedule
มี early stopping ที่ patience 4 แต่ไม่หยุดก่อนครบ 9 epochs ในรอบนี้
ทุก fold เลือก best checkpoint ที่ epoch 9
ผล test ใช้ค่าเฉลี่ย probability จาก checkpoint ทั้ง 3 folds แล้วเลือก argmax
ไม่ใช้ test ฝึกโมเดลหรือทำ pseudo-labeling

ผลรอบใหม่ได้ **OOF Macro F1 = 0.959766**, Weighted F1 = 0.965938
และ Accuracy = 0.965986 คะแนน Macro F1 ราย fold คือ 0.961937, 0.957589
และ 0.959773 เฉลี่ย 0.959766 ส่วนเบี่ยงเบนมาตรฐานตัวอย่าง 0.002174
เทียบรอบ 6 epochs เดิมที่ใช้ fold เดียวกัน Macro F1 เพิ่มจาก 0.952511 เป็น 0.959766
หรือเพิ่ม 0.007255 และจำนวนภาพผิดลดจาก 1,280 เหลือ 1,073 ภาพ ลดลง 207 ภาพ
อย่างไรก็ตาม การเปลี่ยน EPOCHS ทำให้ cosine schedule เปลี่ยนด้วย จึงยังแยกไม่ได้ว่า
ผลดีขึ้นมาจากจำนวน epoch เพียงอย่างเดียว คะแนนทั้งหมดเป็น validation ในเครื่อง ไม่ใช่คะแนน Kaggle
และ OOF แต่ละภาพมาจากโมเดล held-out fold ตัวเดียว จึงไม่ใช่การวัด ensemble 3 โมเดลอย่างอิสระ

Insight สำคัญคือ **Roblock ยังมี F1 ต่ำสุด 0.9405** แม้ดีขึ้นจาก 0.9323
แต่ recall ลดเล็กน้อยจาก 0.9335 เป็น 0.9329 ขณะที่ 7-11 Knights มี F1 สูงสุด 0.9814
คู่ที่สับสนมากที่สุดยังเป็น **PUBE กับ Free Fried รวม 214 ภาพ หรือ 19.94% ของภาพผิดทั้งหมด**
นอกจากนี้ confidence ตั้งแต่ 0.90 ยังผิด 438 จาก 30,084 ภาพ (1.46%)
แม้ภาพผิดรวมจะลดลง แต่จำนวนความผิดพลาดที่ confidence สูงเพิ่มจากรอบก่อน
จึงไม่ควรใช้ accuracy หรือ confidence เพียงอย่างเดียวกำหนด threshold สำหรับส่งต่ออัตโนมัติ
ทุก fold ได้คะแนนดีที่สุดที่ epoch สุดท้าย จึงยังสรุปไม่ได้ว่าโมเดลลู่เข้าแล้ว

ข้อจำกัดคือใช้ validation fold เดียวกันเลือก checkpoint และรายงานคะแนน ทำให้อาจมี selection optimism
pixel hash กันได้เฉพาะภาพซ้ำตรงกัน แต่ไม่กันเฟรมใกล้เคียงจาก stream/session เดียวกัน
ยังไม่มี ablation วัดประโยชน์ของแต่ละเทคนิค และยังไม่ได้วัดผลลดเวลาทำงานจริง
ไฟล์ test ฉบับแก้ไขจับคู่ด้วย file_name และ ANS ID โดยตรง
คำตอบจากโมเดล 9 epochs อยู่ที่ submissions/predictions/task4.csv ครบ 25,889 ID
