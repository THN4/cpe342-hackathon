# Task 3 — ทำนายยอดใช้จ่าย 30 วัน

## ไฟล์หลัก

- `task3.ipynb` — อธิบาย feature engineering ฝึกโมเดล สร้างคำตอบ และวาดกราฟ
- `requirements.txt` — ไลบรารีสำหรับ Python kernel

## วิธีรัน

1. สร้าง environment แล้วติดตั้ง `python -m pip install -r notebooks/task3/requirements.txt`
2. วาง `train.csv` และ `test.csv` ใน `data/task3/data/raw/` พร้อม `submissions/sample_submission.csv`
3. เปิด Notebook จาก repo เลือก kernel ดังกล่าว แล้ว Run All
4. ใช้ `submissions/predictions/task3.csv` เป็นคำตอบราย Task

ใช้ CPU 4 threads ไม่ต้องใช้ GPU แนะนำแยก environment จาก Task 1 เพราะเวอร์ชันไลบรารีต่างกัน

## วิธีทำงาน

กู้ข้อมูลที่คำนวณกลับได้จากความสัมพันธ์ภายในแถวและสร้าง feature พฤติกรรม จากนั้นฝึก Histogram, LightGBM quantile และ CatBoost joint quantile บน Train แล้วรวมคำทำนายด้วยน้ำหนัก 0.125, 0.375 และ 0.50 ตามลำดับ เป้าหมายคือยอด `spending_30d` และ metric คือ MAE/NMAE

## ผลลัพธ์และกราฟ

- คำตอบ `id,task3`: `submissions/predictions/task3.csv`
- รายงานและกราฟ: `data/task3/outputs/main/` และ `data/task3/outputs/main/figures/`
- กราฟแสดงยอดใช้จ่าย Train, missing values และการกระจายยอดทำนาย โดยแปลงแกนเป็น log1p เพื่อให้อ่านง่าย ไฟล์ส่งออกยังเป็นหน่วยบาท
