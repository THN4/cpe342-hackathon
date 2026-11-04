# ส่งผลทำนายของแต่ละ Task และรวมไฟล์ด้วย GitHub Actions

## เจ้าของ Task ต้องส่งไฟล์อะไร?

ให้แต่ละคนทำงานใน branch ของ Task ตัวเอง และสร้างไฟล์ CSV ตาม path และชื่อคอลัมน์นี้:

| Task | ไฟล์ที่ต้องเพิ่ม | คอลัมน์ |
| --- | --- | --- |
| 1 | `submissions/predictions/task1.csv` | `id,task1` |
| 2 | `submissions/predictions/task2.csv` | `id,task2` |
| 3 | `submissions/predictions/task3.csv` | `id,task3` |
| 4 | `submissions/predictions/task4.csv` | `id,task4` |
| 5 | `submissions/predictions/task5.csv` | `id,task5` |

ตัวอย่าง:

```csv
id,task1
ANS00001,0
ANS00002,1
```

ในไฟล์จริงต้องมี prediction **ครบทุก ID** ใน `submissions/sample_submission.csv` โดยใช้ ID เดิมตรงตัว เรียงแถวอย่างไรก็ได้เพราะระบบรวมด้วย `id` ห้ามส่ง probability แทน class สำหรับ Task 1, 2, 4 และ 5

รูปแบบค่าที่คาดหวัง:

- Task 1: `0` หรือ `1`
- Task 2: `0`, `1`, `2`, `3`
- Task 3: จำนวนเงินจริงที่ทำนายในหน่วย THB เป็นตัวเลข finite
- Task 4: เลขคลาส `0`–`4` ตาม datacard: `0=7-11 Knights`, `1=FiveN`, `2=Free Fried`, `3=PUBE`, `4=Roblock`
- Task 5: `0` หรือ `1`

ไฟล์แม่แบบ `sample_submission.csv` ถูกเก็บใน repository เพื่อให้ CI ทำงานได้โดยไม่ต้องมีไฟล์ข้อมูลที่ถูกกันออกจาก Git

## ขั้นตอนบน branch ของตัวเอง

1. บันทึกคำทำนายจาก test ของ Task ตัวเองเป็นไฟล์ตามตารางด้านบน
2. ตรวจว่ามี `id` และคอลัมน์ Task ถูกชื่อ จำนวนแถวเท่ากับแม่แบบ และ ID ไม่ซ้ำ/ไม่หาย
3. Commit เฉพาะไฟล์ Task ตัวเอง พร้อมโค้ดที่จำเป็น
4. เปิด Pull Request เข้า `develop` แล้วให้ Actions ตรวจไฟล์
5. เมื่อมีผลครบ 5 Task และ merge เข้า `develop` แล้ว workflow จะรวมเป็น artifact ชื่อ `kaggle-submission` ให้ดาวน์โหลด
6. ตรวจไฟล์ `submission.csv` ที่ดาวน์โหลด แล้วอัปโหลด Kaggle ด้วยตนเอง

ถ้า Task อื่นยังไม่พร้อม Pull Request ยังรวมเข้า `develop` ได้ แต่ workflow รวมไฟล์จะหยุดพร้อมบอกว่าไฟล์ Task ใดขาด ไฟล์แต่ละ Task เป็นคนละ path จึงลดโอกาสชนกัน

## Workflow ตรวจและรวม

`scripts/build_submission.py` อ่านแม่แบบและ prediction CSV ทั้ง 5 ไฟล์ ตรวจ schema, ID ที่หาย/ซ้ำ/เกิน, ค่า prediction และรวมด้วย ID ก่อนเขียน:

```text
submissions/output/submission.csv
```

ไฟล์ output ถูกกันออกจาก Git; GitHub Actions อัปโหลดเป็น artifact หลัง push เข้า `develop` เมื่อครบทุก Task แล้ว

ทดสอบรวมในเครื่องจาก repository root:

```powershell
python scripts/build_submission.py
```

ถ้าได้รับ `Missing prediction files` ให้ตรวจว่าทุก Task merge ไฟล์ของตัวเองเข้ามาแล้ว

## ขอบเขตการทำงานอัตโนมัติ

Actions ตรวจและจัดเตรียมไฟล์เท่านั้น ยังไม่ส่งขึ้น Kaggle อัตโนมัติ ผู้รับผิดชอบควรตรวจ artifact สุดท้ายและส่งด้วยบัญชี Kaggle ของทีม เพื่อยืนยันว่าเป็น submission รุ่นที่ต้องการ
