# CPE342 Player Intelligence System

โครงงาน Machine Learning สำหรับ CPE342 แบ่งเป็น 5 งานย่อย ดูสรุปโจทย์ภาษาไทยได้ที่ [doc/PROJECT_GUIDE_TH.md](doc/PROJECT_GUIDE_TH.md)

วิธีส่งผลทำนายราย Task และการรวมไฟล์ Kaggle อัตโนมัติอยู่ที่ [submissions/README.md](submissions/README.md)

## โครงสร้าง

```text
doc/                         คู่มือและเอกสารประกอบ
data/
  sample_submission.csv      แม่แบบส่ง Kaggle (สำเนาต้นฉบับ)
  task1/data/raw/             ข้อมูลดิบ Task 1
  task2/data/raw/             ข้อมูลดิบ Task 2
  task3/data/raw/             ข้อมูลดิบ Task 3
  task4/data/raw/             ข้อมูลดิบ Task 4
  task5/data/raw/             ข้อมูลดิบ Task 5
notebooks/task1/ ...         Notebook แยกตาม Task
submissions/
  sample_submission.csv      แม่แบบที่ Actions ใช้เป็นฐาน
  predictions/task1.csv      prediction ของแต่ละ Task (task2–task5 เช่นเดียวกัน)
  output/submission.csv      ไฟล์ล่าสุดที่สคริปต์เขียนทับทุกครั้ง
  output/history/            ไฟล์เวอร์ชันแยกตามเวลา (Actions artifact 90 วัน)
```

ข้อมูลดิบที่ดาวน์โหลดมาเก็บใน `data/<task>/data/raw/` และไม่ควรเขียนทับ แนะนำเก็บข้อมูลขนาดใหญ่ไว้ในเครื่องและไม่ commit เข้า Git เพื่อให้ repository ใช้ง่าย; สมาชิกให้ดาวน์โหลดจาก Kaggle/แหล่งที่รายวิชาอนุญาต หากทีมตั้งใจให้ Git จัดการข้อมูล ให้ตกลงใช้ Git LFS ก่อนเพิ่มไฟล์

## เตรียมพื้นที่ทำงาน

```powershell
New-Item -ItemType Directory -Force src/task1,src/task2,src/task3,src/task4,src/task5,notebooks/task1,notebooks/task2,notebooks/task3,notebooks/task4,notebooks/task5,submissions
```

ทำ EDA, train, evaluate และ predict ใน Notebook ของ Task ที่เกี่ยวข้อง โดยให้ Notebook บันทึก prediction ตามรูปแบบใน [คู่มือ submissions](submissions/README.md) ห้ามใช้ Test ฝึกโมเดลตามกติกาโครงงาน และควรตรวจคำชี้แจงล่าสุดสำหรับ Task 5

## Task 3: Monthly Spending Prediction

- Notebook: [notebooks/task3/task3.ipynb](notebooks/task3/task3.ipynb)
- Setup, validation results, and team workflow: [notebooks/task3/README.md](notebooks/task3/README.md)
- Install: `.\.venv\Scripts\python.exe -m pip install -r notebooks/task3/requirements.txt`
- Team prediction: `submissions/predictions/task3.csv` (`id,task3`)
- Trial CSV: run `python scripts/build_submission.py --fill-missing`; missing tasks use the defaults in the submission guide.

## Task 4: Game Title Detection

- Notebook: [notebooks/task4/task4_game_title_detection.ipynb](notebooks/task4/task4_game_title_detection.ipynb)
- วิธีติดตั้ง รัน และตำแหน่งไฟล์: [notebooks/task4/README.md](notebooks/task4/README.md)
- เอกสารข้อมูลต้นฉบับ: [data/task4/README.md](data/task4/README.md), [datacard.txt](data/task4/datacard.txt)
- ติดตั้ง local: `./scripts/setup_task4.ps1` แล้วเลือก kernel `.venv-task4/Scripts/python.exe`
- เก็บ `KAGGLE_API_TOKEN` ใน `.env` ที่ repository root ตาม `.env.example`
- คำตอบส่งทีม: `submissions/predictions/task4.csv` ตาม schema ของตัวรวม submission

- Dependencies Task 4: [notebooks/task4/requirements.txt](notebooks/task4/requirements.txt)
- การแก้ test.csv ล่าสุด: [doc/TASK4_TEST_UPDATE_20261112.md](doc/TASK4_TEST_UPDATE_20261112.md)
