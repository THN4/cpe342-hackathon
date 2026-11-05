# Task 5: Account Security Monitoring

เอกสารสรุปการทำงาน ณ วันที่ 5 พฤศจิกายน 2026

## สิ่งที่ทำ

ย้าย pipeline ไปไว้ใน [notebooks/task5/task5_account_security.ipynb](../notebooks/task5/task5_account_security.ipynb) ตามที่ขอ และลบ `src/` ออกแล้ว Notebook มีขั้นตอนตั้งแต่ load/ตรวจข้อมูล, clean, ทำ temporal trend features, fit Isolation Forest, เลือก threshold, predict และ export CSV

## ขั้นตอนและผล

1. **โหลดและตรวจ schema** — 25,889 แถว, `player_id` ไม่ซ้ำ, 122 numeric features, ไม่มี `is_anomaly`.
2. **ตรวจคุณภาพข้อมูล** — missing 153,872 cells (4.872%); 25,824 แถวมี missing อย่างน้อยหนึ่งช่อง; ไม่มี infinite values หรือ duplicate rows.
3. **Clean** — แปลง latitude/longitude ที่หลุดช่วงโลกเป็น missing; แปลง refund/guild-change counts ที่ติดลบเป็น missing; impute ด้วย median ของแต่ละ feature.
4. **สร้าง feature แนวโน้ม** — เพิ่ม delta ช่วงที่ 4 ลบช่วงที่ 1 ให้ชุด feature ที่มีข้อมูลทั้งสองช่วง รวมเป็น 151 features หลัง engineering.
5. **Fit/predict** — ใช้ NumPy Isolation Forest จำนวน 100 trees, subsample 256, random seed 342. ตั้ง contamination ไว้ที่ 5% เป็น baseline assumption เพราะไม่มี label สำหรับจูน.
6. **ผลที่ได้** — threshold 0.495752; ทำนาย anomaly 1,295 แถว (5.00%) และ normal 24,594 แถว. F3 วัดไม่ได้เพราะไม่มีเฉลย.
7. **Export** — สร้าง `submissions/predictions/task5.csv` มีคอลัมน์ `id,task5` และครบ 25,889 แถว. เนื่องจาก test ใช้ `player_id` แต่ template รวมใช้ `ANS...`, Notebook จับคู่ตามลำดับแถวของ test กับลำดับแถวใน `data/sample_submission.csv` ตามข้อมูลคำแนะนำที่ให้มา.

## ข้อจำกัดการตีความ

ผู้ใช้ยืนยันว่าได้ถาม TA แล้ว และได้รับคำตอบให้ใช้ `test.csv` fit unsupervised model ได้สำหรับ Task 5. จึงเดินหน้าตามคำยืนยันเฉพาะงานนี้ แม้หน้า 13 ของ PDF จะมีกฎทั่วไปห้าม fit บน Test. ไม่มี label ให้คำนวณ F3 ในเครื่องหรือจูน threshold; คะแนน Kaggle ใช้ประเมิน prediction กับ label ที่ซ่อนไว้ได้.

ค่า contamination 5% เป็นสมมติฐาน ไม่ได้ optimize จาก F3. การแก้พิกัดและ count ติดลบก็ใช้เหตุผลเชิงโดเมนตาม datacard และควรตรวจสอบหาก TA/data owner มีหลักเกณฑ์อื่น.

## วิธีใช้งาน

เปิด Notebook แล้วรันทุก cell จาก repository root ด้วย Python ที่มี `pandas` และ `numpy`. Output summary อยู่ที่ `data/task5/outputs/eda_summary.json` และ prediction อยู่ที่ `submissions/predictions/task5.csv`.
