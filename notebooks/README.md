# คู่มือ Notebook แยกตาม Task

รัน Notebook หลักของงานที่รับผิดชอบจากบนลงล่าง โดยเตรียมข้อมูลก่อนและตรวจ CSV ที่ได้ทุกครั้ง Notebook ทุกไฟล์อยู่ในโฟลเดอร์ของ Task เดียวกัน

| Task | Notebook | ข้อมูลที่ต้องเตรียม | ผลลัพธ์หลัก | คู่มือ |
|---|---|---|---|---|
| 1 — ตรวจจับบัญชีโกง | [task1.ipynb](task1/task1.ipynb) | `train.csv`, `test.csv` ใน `data/task1/data/raw/` และ `submissions/sample_submission.csv` | `submissions/predictions/task1.csv` | [README](task1/README.md) |
| 2 — จำแนกประเภทผู้เล่น | [task2.ipynb](task2/task2.ipynb) | `train.csv`, `test.csv` และ sample submission; กำหนด path ใน Notebook ได้ | `submissions/predictions/task2.csv` เมื่อรันจาก repo; รายงานอยู่ใน `task2_outputs/` | [README](task2/README.md) |
| 3 — ทำนายยอดใช้จ่าย | [task3.ipynb](task3/task3.ipynb) | `train.csv`, `test.csv` ใน `data/task3/data/raw/` และ `submissions/sample_submission.csv` | `submissions/predictions/task3.csv` | [README](task3/README.md) |
| 4 — จำแนกเกมจากภาพ | [task4.ipynb](task4/task4.ipynb) | ไฟล์ Competition และ ZIP/โฟลเดอร์ภาพ Task 4 | `/kaggle/working/task4.csv`; ดาวน์โหลดแล้วนำไปวางที่ `submissions/predictions/task4.csv` | [README](task4/README.md) |
| 5 — ตรวจจับพฤติกรรมผิดปกติ | [task5.ipynb](task5/task5.ipynb) | `test.csv` ใน `data/task5/data/raw/` หรือแก้ `TASK5_TEST_CSV` ให้ชี้ไปยัง input | `submissions/predictions/task5.csv` เมื่อรันจาก repo | [README](task5/README.md) |

Task 1–3 เป็น Notebook สำหรับข้อมูลตารางและรัน CPU ได้; Task 4 ใช้ GPU สำหรับฝึกภาพ; Task 5 เป็น Unsupervised Isolation Forest โดยใช้อัตรา anomaly ที่กำหนดไว้ใน Notebook อ่านวิธีติดตั้งและรายละเอียด input/output ใน README ราย Task ก่อนเริ่ม

หลังได้ผลลัพธ์ครบแล้ว ให้ใช้ [คู่มือรวม submission](../submissions/README.md) เพื่อ validate และสร้างไฟล์ Kaggle รวม
