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
5. เมื่อ merge เข้า `develop` แล้ว workflow จะรวมเป็น artifact ชื่อ `kaggle-submission` ให้ดาวน์โหลด หาก Task ใดไม่มีไฟล์หรือมี ID ขาด workflow จะเติมค่า baseline ตามตารางด้านล่างเพื่อให้ได้ไฟล์ครบทุกคอลัมน์
6. ตรวจไฟล์ `submission.csv` ที่ดาวน์โหลด แล้วอัปโหลด Kaggle ด้วยตนเอง

Task อื่นยังไม่พร้อมก็สามารถสร้าง submission เพื่อทดลองส่ง Task ที่มีได้ ไฟล์ Task อื่นที่ถูกเติมเป็นเพียง placeholder และคะแนนของงานเหล่านั้นจะไม่สะท้อนผลโมเดล

## Workflow ตรวจและรวม

`scripts/build_submission.py --fill-missing` อ่านแม่แบบและ prediction CSV ตรวจ schema, ID ซ้ำ/เกิน, ค่า prediction และเติมแถว/Task ที่ขาดด้วยค่าเริ่มต้นต่อไปนี้ ก่อนรวมด้วย ID:

| Task | ค่าเติมเมื่อไม่มี prediction |
| --- | --- |
| 1 | `0` |
| 2 | `0` |
| 3 | `0.0` |
| 4 | `0` |
| 5 | `0` |

```text
submissions/output/submission.csv
```

ไฟล์ output ถูกกันออกจาก Git; ทุกครั้งที่มี push เข้า `develop` GitHub Actions จะสร้าง artifact เวอร์ชันใหม่ โดยชื่อ artifact มี run number และ commit SHA เช่น `kaggle-submission-12-a1b2c3d` และไฟล์ CSV ก็มี run number กับ SHA ในชื่อด้วย ดาวน์โหลด artifact จากหน้า run ล่าสุดในแท็บ Actions ได้ โดยแต่ละเวอร์ชันเก็บไว้ 14 วัน.

สร้าง submission แบบเติมค่า default ในเครื่องจาก repository root:

```powershell
python scripts/build_submission.py --fill-missing
```

หากต้องการให้การตรวจหยุดเมื่อข้อมูล Task ใดขาด ให้รันโดยไม่ใส่ `--fill-missing`.

## ขอบเขตการทำงานอัตโนมัติ

Actions ตรวจและจัดเตรียมไฟล์เท่านั้น ยังไม่ส่งขึ้น Kaggle อัตโนมัติ ผู้รับผิดชอบควรตรวจ artifact สุดท้ายและส่งด้วยบัญชี Kaggle ของทีม เพื่อยืนยันว่าเป็น submission รุ่นที่ต้องการ
