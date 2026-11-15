# Task 4: Game Title Detection

จำแนก screenshot ด้วย EfficientNet-B0 แบบ transfer learning และ 3-fold ensemble
เลือก checkpoint ด้วย validation Macro F1 และบันทึกผล OOF สำหรับตรวจสอบโมเดล

| เลขคลาสตาม datacard | เกม |
| --- | --- |
| 0 | 7-11 Knights |
| 1 | FiveN |
| 2 | Free Fried |
| 3 | PUBE |
| 4 | Roblock |

## โครงสร้างตาม develop

```text
notebooks/task4/task4_game_title_detection.ipynb
scripts/setup_task4.ps1
data/task4/README.md
data/task4/datacard.txt
data/task4/data/raw/
  train.csv
  test.csv
  train/
  test/
data/task4/models/
data/task4/outputs/
data/sample_submission.csv                  # แม่แบบต้นฉบับ local ไม่ติดตามใน Git
submissions/sample_submission.csv           # แม่แบบสำหรับ CI
submissions/predictions/task4.csv
```

- [Notebook](task4_game_title_detection.ipynb): EDA, train, validation และ inference
- [README ต้นฉบับ](../../data/task4/README.md): ลิงก์ดาวน์โหลดภาพจาก Google Drive
- [datacard ต้นฉบับ](../../data/task4/datacard.txt): รายละเอียดข้อมูลและเลขคลาส
- `data/task4/data/raw/`: ข้อมูลต้นฉบับที่ดาวน์โหลด ไม่ติดตามใน Git
- `data/task4/models/`: checkpoint ของการรันใหม่ ไม่ติดตามใน Git
- `data/task4/outputs/`: metric, probabilities, ID mapping และ template preview ไม่ติดตามใน Git
- `submissions/predictions/task4.csv`: คำตอบ ANS IDs สำหรับส่งทีม ติดตามใน Gitตามรูปแบบ Task 5

## ติดตั้งและรันบน Windows

จาก repository root รัน `./scripts/setup_task4.ps1`
สคริปต์สร้าง `.venv-task4` พร้อม PyTorch 2.7.1 / torchvision 0.22.1 (CUDA 12.6)
และทดสอบ EfficientNet บน GPU การดาวน์โหลด CUDA ครั้งแรกประมาณ 2.7 GB
ใน VS Code เลือก kernel `.venv-task4/Scripts/python.exe` แล้วเปิด notebook ที่ตำแหน่งใหม่
กด Restart Kernel และ Run All เมื่อต้องการฝึกและสร้างผลทำนายใหม่
ค่าเริ่มต้น `TRAIN_MODEL=False` ใช้ checkpoint เดิมเพื่อทำ inference กับ test ใหม่โดยไม่ฝึกซ้ำ
หากยังไม่มี checkpoint หรือต้องการฝึกใหม่ ให้ตั้ง `TRAIN_MODEL=True` ก่อน Run All
ค่าฝึกปัจจุบันคงไว้จาก notebook เดิม; ปรับ EPOCHS, BATCH_SIZE และ N_FOLDS ใน configuration ได้

Notebook ค้นหา repository root จากโฟลเดอร์ปัจจุบันขึ้นไป จึงเปิดจาก repo root
หรือ notebooks/task4 ได้โดยไม่เปลี่ยนพาธ
หากนำไปใช้เป็น standalone Kaggle notebook จะสร้างโครงสร้างเดียวกันภายใต้ /kaggle/working

## Kaggle API

สร้าง token ด้วย Generate New Token ที่ https://www.kaggle.com/settings/api
แล้วใส่ KAGGLE_API_TOKEN ใน `.env` ที่ repository root ตาม [.env.example](../../.env.example)
Notebook โหลดด้วย python-dotenv โดยไม่แสดง token และ `.env` ถูกยกเว้นใน Git
เมื่อมีข้อมูล local ครบแล้วไม่จำเป็นต้อง authenticate ใหม่
หากต้องดาวน์โหลด ให้เข้าร่วมและยอมรับกติกาการแข่งขันด้วยบัญชีเดียวกันก่อน

## ข้อมูลและการจับคู่คำตอบ

Kaggle package มีเพียงเอกสาร Task 4; ภาพและ CSV อยู่ใน ZIP ตามลิงก์ Google Drive ของ README
ตัวโหลดค้นหาข้อมูลที่ data/task4/data/raw ก่อน แล้วจึงค้นหา Kaggle input หรือดาวน์โหลด
ZIP มี train 31,546 ภาพ และ test 25,889 ภาพ คอลัมน์ class ของ train เป็นชื่อเกมแบบข้อความ

test.csv ฉบับแก้ไขมีคอลัมน์ id,file_name,label โดย id เป็น ANS ID และ label ว่าง
โหลดภาพจาก file_name แล้วจับคู่กับ sample submission ด้วย id โดยตรง ไม่ใช้ลำดับแถวของ test เวอร์ชันเก่า
ไฟล์ data/task4/outputs/submission_id_mapping.csv บันทึกคู่ image ID กับ ANS ID

คำตอบสำหรับทีมต้องมีคอลัมน์ id,task4 และ ANS IDs ครบ 25,889 แถว
บันทึกที่ submissions/predictions/task4.csv ไม่ใช่ CSV ที่ใช้ image IDs
ทดสอบรวมไฟล์จาก repo root ด้วย `python scripts/build_submission.py --fill-missing`
Task อื่นที่ยังไม่มี prediction จะใช้ placeholder ตาม [คู่มือ submissions](../../submissions/README.md)
โค้ดนี้ไม่อัปโหลด Kaggle อัตโนมัติ

## ผลรันเดิมที่เก็บรักษาไว้

โมเดลเดิมอยู่ใน data/task4/models/legacy_run
ผลเดิมและสำเนา notebook พร้อม output อยู่ใน data/task4/outputs/legacy_run
สำเนาภาพที่เคยแตกไว้ใน output เดิมย้ายไปเก็บใน data/task4/data/raw/previous_extraction แล้ว

การจัดโครงสร้างไม่ได้ฝึกโมเดลซ้ำ ผลสำหรับส่งทีมที่นำมาจากรอบเดิมถูกแปลงเฉพาะเลขคลาส
ตาม mapping ใน run_metadata ให้ตรงกับ datacard โดยไม่เปลี่ยนเกมที่โมเดลทำนาย
ตรวจที่มาได้ใน data/task4/outputs/prediction_export_metadata.json
เมื่อรัน notebook ใหม่ จะใช้โฟลเดอร์โมเดลและ output หลักแยกจากผลเดิม

## การเก็บข้อมูลตาม data/README.md

ชุดหลักอยู่ตรง `data/task4/data/raw/train.csv`, `test.csv`, `train/` และ `test/`
โดยคงเนื้อหาต้นฉบับไว้ รวม README.md และ datacard.txt ใน raw ด้วย
มีสำเนาเอกสารใน data/task4 สำหรับติดตามใน Git ตามที่ขอไว้ก่อนหน้า
แม่แบบต้นฉบับอยู่ที่ data/sample_submission.csv และถูกยกเว้นใน Git
ไฟล์ข้อมูลที่แปลงหรือทำความสะอาดในอนาคตให้เก็บที่ data/task4/data/processed
โมเดลและผลประเมินยังอยู่ที่ models และ outputs ของ Task 4 ตามลำดับ
คำตอบใน submissions/predictions/task4.csv เป็นไฟล์ส่งทีมตาม workflow ของ develop

## อัปเดต test.csv ตามประกาศ 12 พฤศจิกายน 2026

ไฟล์ใหม่ใช้ ANS ID พร้อม file_name และสลับลำดับภาพจากไฟล์เดิมทุกแถว
ภาพและ label ฝึกไม่เปลี่ยน จึงใช้ probability ที่บันทึกไว้จับคู่ใหม่ด้วยชื่อภาพได้โดยไม่ฝึกซ้ำ
ใช้สคริปต์ต่อไปนี้จาก repo root เพื่อดาวน์โหลดไฟล์ล่าสุด ตรวจภาพ สำรองไฟล์เดิม
แล้วอัปเดต raw/test.csv, probabilities, ID mapping และคำตอบส่งทีม:

```powershell
python scripts/update_task4_test.py --download
```

หรือใช้ ZIP ที่ดาวน์โหลดจากลิงก์ README แล้วด้วย `--archive <path-to-zip>`
สคริปต์จะหยุดก่อนเปลี่ยนไฟล์หากภาพเปลี่ยนหรือผลเดิมไม่ตรงกับ test เดิม ต้องทำ inference ใหม่ในกรณีนั้น
สำรอง CSV ต้นฉบับไว้ใน data/task4/data/raw/releases และผลเดิมใน data/task4/outputs/test_updates
ผลเปรียบเทียบล่าสุดอยู่ใน data/task4/outputs/test_data_update.json
การแก้รอบนี้เปลี่ยนคำตอบส่งทีม 20,493 จาก 25,889 แถว โดยคงโมเดลและข้อมูลฝึกเดิม

## ติดตั้ง dependencies ตามโครงสร้างส่วนกลาง

รายการ dependencies อยู่ใน [requirements.txt](requirements.txt) ตามรูปแบบเดียวกับ Task 1/3
ใช้ environment `.venv-task4` เดิมได้ ไม่ต้องติดตั้ง PyTorch ทับ environment ส่วนกลาง
จาก repository root:

```powershell
./scripts/setup_task4.ps1
# หากมี torch / torchvision ที่เข้าคู่กันอยู่แล้ว:
./.venv-task4/Scripts/python.exe -m pip install -r notebooks/task4/requirements.txt
```

Notebook หลักคือ [task4_game_title_detection.ipynb](task4_game_title_detection.ipynb)
บันทึกการแก้ test.csv: [TASK4_TEST_UPDATE_20261112.md](../../doc/TASK4_TEST_UPDATE_20261112.md)
คำตอบส่งทีม: submissions/predictions/task4.csv โดยใช้ ANS ID ตามไฟล์ test ใหม่
ตัวรวมล่าสุดเขียน submissions/output/submission.csv และเก็บสำเนาที่ submissions/output/history
ไฟล์ข้อมูล โมเดล และ output ที่มีขนาดใหญ่ยังไม่ติดตามใน Git ตาม data/README.md
