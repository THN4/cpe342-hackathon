# Task 2 — จำแนกประเภทผู้เล่น

## ไฟล์หลัก

- `task2.ipynb` — เปิดเพื่ออ่านคำอธิบาย ฝึกโมเดล สร้างคำตอบ และวาดกราฟ
- `requirements.txt` — ไลบรารีสำหรับ kernel ของ Task นี้

- `task2_pipeline.py` — helper ที่ Notebook import จึงต้องเก็บไว้คู่กัน

## วิธีรัน

1. สร้าง Python environment แยก แล้วติดตั้งด้วย `python -m pip install -r notebooks/task2/requirements.txt`
2. วาง `train.csv` และ `test.csv` ใน `data/task2/data/raw/` และเตรียม `submissions/sample_submission.csv`
3. เปิด Notebook ภายใน repo เลือก kernel ของ environment นั้น แล้ว Run All
4. ใช้ `submissions/predictions/task2.csv` เป็นคำตอบราย Task เพื่อให้ตัวรวม submission ของทีมอ่าน

ใช้ CPU สำหรับการฝึก ไม่ต้องใช้ GPU เวอร์ชันไลบรารีของ Task 1 กับ Task 3 ต่างกัน จึงควรแยก environment เพื่อทำซ้ำผลที่ยืนยันไว้

## วิธีทำงาน

Axis features + LightGBM / XGBoost / CatBoost / Logistic Regression; เลือก blend ด้วย Train OOF Macro F1

Notebook อธิบาย input, feature engineering, การประเมินจาก Train, ขั้น refit/predict และขั้นส่งออกก่อน code cells ที่เกี่ยวข้อง ไม่ใช้ submission เก่าเลือกพารามิเตอร์หรือแก้ prediction

## ผลลัพธ์และกราฟ

- คำตอบทีม: `submissions/predictions/task2.csv` มี `id,task2` ตามลำดับ sample IDs
- ผลประกอบและกราฟ PNG: `data/task2/outputs/` และ `data/task2/outputs/figures/`
- กราฟใช้เพื่ออธิบายผลที่สร้างแล้ว ไม่ใช้สถิติ Test เปลี่ยนวิธีฝึกหรือ threshold

กราฟแสดงจำนวนคลาสใน Train, OOF Macro F1 รายโมเดล และ confusion matrix ของ blend ที่ normalize ตามคลาสจริง

## สถานะการทำซ้ำ #33

ไฟล์ task2.csv เดิมตรง #33 แต่การรัน Notebook ปัจจุบันใหม่ทั้งชุดยังไม่ได้ยืนยันว่าให้ผลตรง #33

การเพิ่มคำอธิบายและกราฟครั้งนี้ไม่ได้ฝึกโมเดลเต็มใหม่ ผลยืนยันอ้างอิงการรันก่อนจัดรูปแบบ โค้ดฝึกและกฎตัดสินคำตอบคงเดิม
