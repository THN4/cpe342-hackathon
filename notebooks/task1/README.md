# Task 1 — ตรวจจับบัญชีโกง

## ไฟล์หลัก

- `task1.ipynb` — เปิดเพื่ออ่านคำอธิบาย ฝึกโมเดล สร้างคำตอบ และวาดกราฟ
- `requirements.txt` — ไลบรารีสำหรับ kernel ของ Task นี้

Notebook รวมฟังก์ชันที่ต้องใช้ไว้ภายในไฟล์แล้ว

## วิธีรัน

1. สร้าง Python environment แยก แล้วติดตั้งด้วย `python -m pip install -r notebooks/task1/requirements.txt`
2. วาง `train.csv` และ `test.csv` ใน `data/task1/data/raw/` และเตรียม `submissions/sample_submission.csv`
3. เปิด Notebook ภายใน repo เลือก kernel ของ environment นั้น แล้ว Run All
4. ใช้ `submissions/predictions/task1.csv` เป็นคำตอบราย Task เพื่อให้ตัวรวม submission ของทีมอ่าน

ใช้ CPU สำหรับการฝึก ไม่ต้องใช้ GPU เวอร์ชันไลบรารีของ Task 1 กับ Task 3 ต่างกัน จึงควรแยก environment เพื่อทำซ้ำผลที่ยืนยันไว้

## วิธีทำงาน

LightGBM + XGBoost + CatBoost และ threshold จาก Train OOF

Notebook อธิบาย input, feature engineering, การประเมินจาก Train, ขั้น refit/predict และขั้นส่งออกก่อน code cells ที่เกี่ยวข้อง ไม่ใช้ submission เก่าเลือกพารามิเตอร์หรือแก้ prediction

## ผลลัพธ์และกราฟ

- คำตอบทีม: `submissions/predictions/task1.csv` มี `id,task1` ตามลำดับ sample IDs
- ผลประกอบและกราฟ PNG: `data/task1/outputs/main/` และ `data/task1/outputs/main/figures/`
- กราฟใช้เพื่ออธิบายผลที่สร้างแล้ว ไม่ใช้สถิติ Test เปลี่ยนวิธีฝึกหรือ threshold

กราฟแสดงสัดส่วน label ที่มีจริงใน Train, missing values ของ Train และจำนวนคลาสที่ทำนาย การเลือก threshold เดิมใช้ Binary F2 ซึ่งต้องแยกจาก Macro F2 ที่เป็น metric ทางการ

## สถานะการทำซ้ำ #33

Linux; เวอร์ชันใน requirements.txt รันโมเดลเดิมแล้วตรง #33 ครบ 25,889 แถว บน Windows เคยต่าง 96 แถว

การเพิ่มคำอธิบายและกราฟครั้งนี้ไม่ได้ฝึกโมเดลเต็มใหม่ ผลยืนยันอ้างอิงการรันก่อนจัดรูปแบบ โค้ดฝึกและกฎตัดสินคำตอบคงเดิม
