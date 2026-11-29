# Task 5 — ตรวจจับบัญชีที่มีพฤติกรรมผิดปกติ

เปิด `task5.ipynb` แล้วรันทุก cell ตามลำดับเพื่อสร้าง prediction สำหรับ Task 5

## เตรียมข้อมูลและรัน

- วาง `test.csv` ไว้ที่ `data/task5/data/raw/test.csv` เมื่อรันจาก repository
- บน Kaggle ให้แนบ Competition/Dataset ที่มี Task 5 `test.csv` แล้วแก้ `TASK5_TEST_CSV` ใน cell ตั้งค่าให้ชี้ไปยัง path ใต้ `/kaggle/input/.../test.csv`
- ตรวจว่าข้อมูลมี 25,889 แถว, `player_id` ไม่ซ้ำ, ไม่มีคอลัมน์ label และมี feature 122 คอลัมน์ตามที่ Notebook ตรวจไว้
- ตั้ง `RATE = 0.20` ไว้แล้ว จึง flag 5,178 จาก 25,889 แถว; เปลี่ยนค่านี้เฉพาะเมื่อต้องการทดลองอัตราอื่นตามข้อกำหนด
- ผลลัพธ์เขียนเป็น `submissions/predictions/task5.csv` เมื่อรันจาก repository; บน Kaggle ให้นำไฟล์ CSV ที่สร้างใน working directory/output กลับมาไว้ใน path นี้

## วิธีทำงาน

- ใช้ Isolation Forest รวมและ Isolation Forest แยก 5 กลุ่มพฤติกรรม
- รวมอันดับคะแนนด้วยน้ำหนัก 70% จากโมเดลรวม และ 30% จากสองกลุ่มที่มีอันดับสูงสุด
- ตั้งสัดส่วน anomaly 20% (25,889 แถว จะ flag 5,178 แถว)

Notebook ใช้ข้อมูล Test สำหรับ unsupervised fitting ตามข้อยกเว้น Task 5 ที่ผู้จัดยืนยันไว้ก่อนหน้า
