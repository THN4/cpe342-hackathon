# Task 5: Account Security Monitoring

อัปเดตการทดลองล่าสุด ณ วันที่ 18 พฤศจิกายน 2026

## สิ่งที่ทำ

Pipeline อยู่ใน [Notebook Task 5](../notebooks/task5/task5_account_security.ipynb) ทำตั้งแต่ตรวจข้อมูล, clean, feature engineering, fit Isolation Forest, ให้คะแนน anomaly, ตั้ง threshold และ export prediction. ไม่มี `src/` ตามรูปแบบที่ผู้ใช้ต้องการ.

## ขั้นตอนและผลล่าสุด

1. **โหลดและตรวจ schema** — 25,889 แถว, `player_id` ไม่ซ้ำ, มี feature ดิบ 122 คอลัมน์ และไม่มี `is_anomaly`.
2. **ตรวจและ clean** — พบ missing 154,112 cells (4.879%). ตัดค่า latitude/longitude ที่เกินขอบเขตโลก 279 ค่า และ count ติดลบ 13,605 ค่าออกจากค่าตัวเลข โดยค่า missing เดิมไม่นับเป็น invalid.
3. **เก็บสัญญาณข้อมูลผิดกฎ** — เพิ่ม invalid indicators 16 คอลัมน์ก่อนแทนค่าผิดช่วง/ค่าติดลบเป็น missing เพื่อให้โมเดลยังรับรู้แถวที่มีค่าผิดกฎ.
4. **Temporal features** — สำหรับ 29 กลุ่มที่วัดซ้ำใน 4 ช่วง เพิ่ม net delta, least-squares trend slope และ volatility (ส่วนเบี่ยงเบนมาตรฐาน) รวม 87 คอลัมน์.
5. **Geospatial features** — เพิ่มระยะทาง Haversine ระหว่างช่วงเวลาติดกัน 3 ระยะ และระยะกระโดดสูงสุด 1 คอลัมน์ รวมทั้งหมดหลัง engineering 229 features. เติม missing ด้วย median แล้วไม่เหลือค่า missing/non-finite.
6. **Fit/predict** — NumPy Isolation Forest, 100 trees, subsample 256, seed 342. Contamination หลักยังคง 20% เพื่อให้เทียบกับรอบถัดไปได้.
7. **ผล 20%** — threshold 0.454006; anomaly 5,178 แถว และ normal 20,711 แถว. F3 คำนวณในเครื่องไม่ได้เพราะไม่มี label.
8. **Export** — [task5.csv](../submissions/predictions/task5.csv) มี 25,889 IDs ไม่ซ้ำ และ 5,178 ค่าเป็น anomaly. ประวัติ full submission: `submissions/output/history/submission_20261118_091020_UTC.csv`.

## Feature engineering เพิ่มและผลเทียบ

เทียบกับเดิมที่มีเฉพาะ delta ช่วง 1→4 (151 features), รุ่นนี้มี slope และ volatility จากทั้ง 4 ช่วง, ระยะการเปลี่ยนตำแหน่งบนผิวโลก, และ invalid flags. ที่ contamination 20% ทั้งสองรุ่นทำนาย anomaly เท่ากัน 5,178 แถว แต่ label ตรงกัน 81.84%: รุ่นใหม่เพิ่ม anomaly 2,351 แถว และเลิก flag anomaly เดิม 2,351 แถว. นี่แสดงว่าการจัดอันดับบัญชีเปลี่ยนพอสมควร แต่ยังบอกไม่ได้ว่ารุ่นไหนคะแนน F3 สูงกว่า.

ไฟล์ 20% ของรุ่นเดิมที่ประกอบกับคอลัมน์ Task อื่นจาก baseline ปัจจุบันเพื่อให้เทียบ Kaggle แบบคุมปัจจัย อยู่ที่:

- `submissions/output/experiments/run_20261118_091019_UTC/submission_task5_original_features_20pct.csv`
- `submissions/predictions/experiments/run_20261118_091019_UTC/task5_original_features_20pct.csv`

## ทดลอง contamination

ใช้ anomaly scores ชุดเดียวกันจาก feature รุ่นใหม่ เปลี่ยนเฉพาะ threshold; คอลัมน์ Task อื่นคงตาม baseline ล่าสุด.

| Contamination | Threshold | Anomaly | Normal |
|---:|---:|---:|---:|
| 10% | 0.463065 | 2,589 | 23,300 |
| 15% | 0.457831 | 3,884 | 22,005 |
| 20% | 0.454006 | 5,178 | 20,711 |
| 25% | 0.451049 | 6,473 | 19,416 |
| 30% | 0.448434 | 7,767 | 18,122 |

Full submissions สำหรับเทียบและ Task 5-only CSV อยู่ใน `submissions/output/experiments/run_20261118_091019_UTC/` และ `submissions/predictions/experiments/run_20261118_091019_UTC/`. คะแนนของแต่ละชุดต้องยืนยันบน Kaggle.

## คำแนะนำการทดลองต่อ

- **Contamination สูงขึ้นมีโอกาสได้คะแนนเพิ่ม** เพราะ F3 ให้น้ำหนัก recall มาก แต่การ flag เพิ่ม 1,295 รายต่อทุก 5 จุดเปอร์เซ็นต์ก็อาจเพิ่ม false positives. จึงยังสรุปว่า 25% หรือ 30% ดีกว่าไม่ได้หากไม่มี Kaggle score.
- เพื่อดูผล feature engineering ให้เทียบ submission รุ่นเดิม 20% กับรุ่นใหม่ 20% ก่อน โดยมีคอลัมน์ Task อื่นเหมือนกัน.
- ถ้ารุ่นใหม่ 20% ได้ผลดีขึ้น ค่อยเทียบรุ่นใหม่ 25% แล้ว 30% ทีละรอบ. แนะนำลอง 25% เป็นรอบถัดไปเพราะเป็นการเพิ่มแบบพอประมาณ; 30% เป็นตัวเลือกถัดจากนั้น.
- ถ้าส่งได้จำกัด ให้ส่งทีละไฟล์และบันทึก score พร้อมระบุว่ารอบนั้นเปลี่ยนเฉพาะ feature set หรือ contamination.

## ข้อจำกัด

ไม่มี label ใน test จึงไม่มี local F3, precision, recall หรือวิธีเลือก contamination ที่อาศัย ground truth. ค่า contamination เป็นจำนวนที่โมเดลถูกสั่งให้ flag โดยประมาณ ไม่ใช่ค่าที่โมเดลค้นพบจาก label. ตามที่ผู้ใช้แจ้ง TA อนุญาตให้ fit บน test สำหรับ Task นี้; โปรดรักษาคำยืนยันเฉพาะ Task นี้ไว้ประกอบ เพราะเอกสาร project มีข้อห้ามทั่วไปเกี่ยวกับ test.

## วิธีใช้งาน

เปิด Notebook แล้วรันทุก cell จาก repository root ด้วย Python ที่มี `pandas` และ `numpy`. Summary อยู่ที่ `data/task5/outputs/eda_summary.json`; prediction หลักอยู่ที่ `submissions/predictions/task5.csv`.
