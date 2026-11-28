# Task 5 — Account Security Monitoring

เปิด `task5.ipynb` เพื่อสร้าง prediction สำหรับ Task 5

- ใช้ Isolation Forest รวมและ Isolation Forest แยก 5 กลุ่มพฤติกรรม
- รวมอันดับคะแนนด้วยน้ำหนัก 70% จากโมเดลรวม และ 30% จากสองกลุ่มที่มีอันดับสูงสุด
- ตั้งสัดส่วน anomaly 20% (25,889 แถว จะ flag 5,178 แถว)
- อ่านข้อมูลจาก `data/task5/data/raw/test.csv` โดยตรง
- บันทึก `task5.csv` ที่ `submissions/predictions/`

Notebook ใช้ข้อมูล Test สำหรับ unsupervised fitting ตามข้อยกเว้น Task 5 ที่ผู้จัดยืนยันไว้ก่อนหน้า
