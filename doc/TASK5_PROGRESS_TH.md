# Task 5: Account Security Monitoring

**อัปเดต 23 พฤศจิกายน 2026:** คำยืนยันจากผู้จัดที่อนุญาตให้ใช้ Test ฝึกยังไม่พร้อมให้ตรวจสอบ จึงปิดการฝึกไว้ในค่าเริ่มต้นของ Notebook และปิดการส่งออกชุดเทียบ threshold อัตโนมัติ ผลเดิมด้านล่างเก็บไว้เพื่ออ้างอิง ในเครื่องยังไม่มี label สำหรับวัด Macro F3 ของ contamination 20% หรือ 25%

เอกสารสรุปการทำงานล่าสุด ณ วันที่ 15 พฤศจิกายน 2026

## สิ่งที่ทำ

ย้าย pipeline ไปไว้ใน [notebooks/task5/task5_account_security.ipynb](../notebooks/task5/task5_account_security.ipynb) ตามที่ขอ และลบ `src/` ออกแล้ว Notebook มีขั้นตอนตั้งแต่ load/ตรวจข้อมูล, clean, ทำ temporal trend features, fit Isolation Forest, เลือก threshold, predict และ export CSV

## ขั้นตอนและผล

1. **โหลดและตรวจ schema** — 25,889 แถว, `player_id` ไม่ซ้ำ, 122 numeric features, ไม่มี `is_anomaly`.
2. **ตรวจคุณภาพข้อมูล (ชุดล่าสุด 11 พ.ย. 2026)** — missing 154,112 cells (4.879%); ไม่มี infinite values หรือ duplicate rows.
3. **Clean** — แปลง latitude/longitude ที่หลุดช่วงโลกเป็น missing; แปลง refund/guild-change counts ที่ติดลบเป็น missing; impute ด้วย median ของแต่ละ feature.
4. **สร้าง feature แนวโน้ม** — เพิ่ม delta ช่วงที่ 4 ลบช่วงที่ 1 ให้ชุด feature ที่มีข้อมูลทั้งสองช่วง รวมเป็น 151 features หลัง engineering.
5. **Fit/predict** — ใช้ NumPy Isolation Forest จำนวน 100 trees, subsample 256, random seed 342. ตั้ง contamination 20% เป็นค่าปัจจุบันสำหรับทดลองส่ง Kaggle; ยังไม่มีคะแนนยืนยันว่าดีกว่าค่าอื่น.
6. **ผลที่ได้ (20%)** — threshold 0.477563; ทำนาย anomaly 5,178 แถว และ normal 20,711 แถว. F3 วัดไม่ได้เพราะไม่มีเฉลย.
7. **Export** — อัปเดต `submissions/predictions/task5.csv` มีคอลัมน์ `id,task5` และครบ 25,889 แถว. Submission ล่าสุดอยู่ที่ `submissions/output/history/submission_20261116_061423_UTC.csv`.

## ทดลอง contamination

ทำชุดเปรียบเทียบโดยใช้ anomaly scores ชุดเดียวกัน เปลี่ยนเฉพาะ threshold และคง Task อื่นไว้เหมือน baseline:

| Contamination | Threshold | จำนวน anomaly |
|---:|---:|---:|
| 5% | 0.496317 | 1,295 |
| 10% | 0.486932 | 2,589 |
| 15% | 0.481481 | 3,884 |
| 20% | 0.477563 | 5,178 |

ไฟล์ submission สำหรับเทียบอยู่ใน `submissions/output/experiments/run_20261115_070456_UTC/`; prediction ราย Task อยู่ใน `submissions/predictions/experiments/run_20261115_070456_UTC/`. แต่ละ submission ต่างจากกันเฉพาะคอลัมน์ `task5`. ยังไม่มีคะแนน F3 ของแต่ละตัวเลือกจนกว่าจะส่งประเมินบน Kaggle.

## ข้อจำกัดการตีความ

ผู้ใช้ยืนยันว่าได้ถาม TA แล้ว และได้รับคำตอบให้ใช้ `test.csv` fit unsupervised model ได้สำหรับ Task 5. จึงเดินหน้าตามคำยืนยันเฉพาะงานนี้ แม้หน้า 13 ของ PDF จะมีกฎทั่วไปห้าม fit บน Test. ไม่มี label ให้คำนวณ F3 ในเครื่องหรือจูน threshold; คะแนน Kaggle ใช้ประเมิน prediction กับ label ที่ซ่อนไว้ได้.

ค่า contamination 10% เป็นตัวเลือกสำหรับทดลองส่ง ไม่ได้ optimize จาก F3. การแก้พิกัดและ count ติดลบก็ใช้เหตุผลเชิงโดเมนตาม datacard และควรตรวจสอบหาก TA/data owner มีหลักเกณฑ์อื่น.

## วิธีใช้งาน

เปิด Notebook แล้วรันทุก cell จาก repository root ด้วย Python ที่มี `pandas` และ `numpy`. Output summary อยู่ที่ `data/task5/outputs/eda_summary.json` และ prediction อยู่ที่ `submissions/predictions/task5.csv`.
