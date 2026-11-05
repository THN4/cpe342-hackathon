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
  output/history/            ไฟล์ submission แบบ timestamp แยกตามรอบ
```

ข้อมูลดิบที่ดาวน์โหลดมาเก็บใน `data/<task>/data/raw/` และไม่ควรเขียนทับ แนะนำเก็บข้อมูลขนาดใหญ่ไว้ในเครื่องและไม่ commit เข้า Git เพื่อให้ repository ใช้ง่าย; สมาชิกให้ดาวน์โหลดจาก Kaggle/แหล่งที่รายวิชาอนุญาต หากทีมตั้งใจให้ Git จัดการข้อมูล ให้ตกลงใช้ Git LFS ก่อนเพิ่มไฟล์

## เตรียมพื้นที่ทำงาน

```powershell
New-Item -ItemType Directory -Force src/task1,src/task2,src/task3,src/task4,src/task5,notebooks/task1,notebooks/task2,notebooks/task3,notebooks/task4,notebooks/task5,submissions
```

ทำ EDA, train, evaluate และ predict ใน Notebook ของ Task ที่เกี่ยวข้อง โดยให้ Notebook บันทึก prediction ตามรูปแบบใน [คู่มือ submissions](submissions/README.md) ห้ามใช้ Test ฝึกโมเดลตามกติกาโครงงาน และควรตรวจคำชี้แจงล่าสุดสำหรับ Task 5
