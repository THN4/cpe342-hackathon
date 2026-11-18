# Task 4 บน Google Colab

เปิด [task4_colab.ipynb](task4_colab.ipynb) ผ่าน Colab → File → Upload notebook
แล้วเลือก Runtime → Change runtime type → GPU เช่น T4 จากนั้น Run all

Notebook นี้รันได้เอง ไม่ต้อง clone repository รับ Kaggle token จาก Colab Secrets และไม่แก้
notebook Windows เดิม ใช้ EfficientNet-B0 pretrained, ภาพเต็ม 128×256, 3 folds,
สูงสุด **20 epochs ต่อ fold**, **patience 5** และเฉลี่ย probability จาก best checkpoint
ของแต่ละ fold เป็นการทดลองใหม่ ไม่ได้ต่อจาก checkpoint 9 epochs เดิม

## เตรียมข้อมูล

- เข้าร่วมการแข่งขันและยอมรับกฎด้วยบัญชี Kaggle ที่จะใช้ดาวน์โหลด
- สร้าง API token ที่ [Kaggle Settings](https://www.kaggle.com/settings/api) แล้วเพิ่ม
  Colab Secret (ไอคอนรูปกุญแจด้านซ้าย) ชื่อ `KAGGLE_API_TOKEN` และเปิด Notebook access
  หากไม่ตั้ง Secret ระบบจะให้กรอก token ผ่านช่องซ่อนค่า ไม่ต้องใส่ลงใน source code
- ค่าเริ่มต้น `DATA_SOURCE_PATH=''` ดาวน์โหลดจาก Kaggle competition
  `player-intelligence-system-cpe-342-ml` ด้วย `kagglehub.competition_download()`
  พร้อมโหลด `sample_submission.csv` อัตโนมัติ ไม่ต้องอัปโหลด CSV เอง
- หากแพ็กเกจ Kaggle มีเพียง README ที่ลิงก์ ZIP ภาพ ระบบจะดาวน์โหลด ZIP ภาพจากลิงก์
  Google Drive ที่ผู้จัดระบุไว้โดยอัตโนมัติ นี่เป็นข้อมูลชุดเดียวกับการแข่งขัน
- ใช้ Train/Test CSV จากแพ็กเกจ Kaggle ก่อน CSV ใน ZIP ภาพ หากมีให้ เพื่อรับข้อมูลแก้ไข
  รุ่นที่ผู้จัดเผยแพร่บน Kaggle ส่วนภาพจะโหลดจาก `file_name` และส่งคำตอบด้วย ANS `id`
- หากผู้จัดอัปเดตข้อมูล ตั้ง `FORCE_KAGGLE_DOWNLOAD=True` เพื่อดาวน์โหลดใหม่แทน cache
- หากมี ZIP หรือโฟลเดอร์ข้อมูลบน Drive อยู่แล้ว ให้กำหนด `DATA_SOURCE_PATH`
  เช่น `/content/drive/MyDrive/CPE342/task4_images.zip` โฟลเดอร์ที่แตกแล้วต้องมี
  `train.csv`, `test.csv`, `train/` และ `test/` (รองรับ `data/train/`, `data/test/` ด้วย)
- เมื่อใช้ local ZIP/folder แทน Kaggle ให้ตั้ง `SAMPLE_SUBMISSION_PATH` หาก template
  ไม่ได้อยู่ใน ZIP หรือ Drive inputs อยู่แล้ว
- Test ต้องเป็นรุ่นแก้ไขที่มี `id,file_name,label` โดย label ว่าง หาก ZIP ยังเป็นรุ่นเก่า
  ให้ใส่ path ของ CSV ทางการรุ่นแก้ไขใน `TEST_CSV_OVERRIDE` แล้วรันเซลล์โหลดข้อมูลใหม่

ใช้เฉพาะข้อมูลจากผู้จัดและ weights pretrained ที่กฎอนุญาต Train ใช้ฝึก/เลือก checkpoint;
Test ใช้ inference เท่านั้น ไม่มี pseudo-labeling หรือปรับ label ด้วยมือ
token ใช้เฉพาะ authentication ใน runtime ไม่ถูกพิมพ์หรือบันทึกลง checkpoint/config/Drive

## ที่เก็บผลและการรันต่อ

ค่าเริ่มต้นบันทึกลง:

```text
/content/drive/MyDrive/CPE342/task4_colab/
  inputs/sample_submission.csv
  runs/efficientnet_b0_20ep_p5_seed342/
    training_config.json
    models/best_fold0.pt ... best_fold2.pt
    models/last_fold0.pt ... last_fold2.pt
    outputs/training_history.csv
    outputs/fold_assignments.csv
    outputs/oof_predictions.csv
    outputs/oof_probabilities.npy
    outputs/fold_metrics.csv
    outputs/test_prediction_trace.csv
    outputs/test_probabilities.npy
    outputs/run_metadata.json
    task4.csv
```

ภาพถูกแตก/คัดลอกไป `/content` เพื่ออ่านจาก local disk ระหว่างฝึก Drive เก็บเฉพาะ
checkpoint และผลต่อเนื่อง เมื่อ runtime หลุด ให้เปิด GPU และ Run all ด้วย
`RUN_NAME`/ข้อมูล/config เดิม และ `RESUME_TRAINING=True` โมเดลจะรันต่อจากสิ้นสุด epoch
ที่บันทึกสำเร็จล่าสุด หรือข้ามการฝึกของ fold ที่เสร็จแล้ว ถ้าหลุดกลาง epoch จะทำ epoch
นั้นใหม่ การเปลี่ยน GPU อาจทำให้ผลไม่เหมือนเดิมทุกบิต

เปลี่ยน `RUN_NAME` เมื่อเปลี่ยน epochs, patience, batch size, worker count, training data
หรือเวอร์ชันไลบรารี เพื่อไม่ปะปนกับ checkpoint คนละการทดลอง หาก GPU memory ไม่พอ
ลอง `BATCH_SIZE=16` กับชื่อ run ใหม่ ใช้ `TRAIN_MODEL=False` กับ config เดิมเพื่อโหลด
โมเดลที่ฝึกครบแล้วและ export ซ้ำ

## ส่งผลให้ทีม

Notebook ดาวน์โหลด `task4.csv` ให้อัตโนมัติ และเก็บสำเนาไว้ใน Drive ไฟล์มีเพียง
`id,task4` โดยใช้ ANS IDs และเลขคลาส 0–4 ตาม datacard ให้นำกลับมาแทน
`submissions/predictions/task4.csv` ใน repository แล้วใช้ตัวรวม submission ของทีม
ไฟล์สองคอลัมน์นี้ยังไม่ใช่ submission รวมทั้ง 5 tasks

เปรียบเทียบ pooled OOF Macro F1 กับรอบ 9 epochs เดิม **0.959766** บน folds เดิม
การเพิ่ม epochs ทำให้ cosine schedule เปลี่ยนด้วย จึงเป็นการเปรียบเทียบ recipe ใหม่
ไม่ใช่แยกผลของจำนวน epoch เพียงอย่างเดียว คะแนน OOF ใช้เลือก checkpoint และไม่ใช่คะแนน Kaggle

อ้างอิง: [KaggleHub authentication/download](https://github.com/Kaggle/kagglehub),
[Colab Drive/upload](https://colab.research.google.com/notebooks/io.ipynb),
[PyTorch checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
