# CPE342 Player Intelligence System

โครงการนี้ประกอบด้วย Machine Learning 5 Tasks สำหรับการแข่งขัน Player Intelligence System — CPE342 คู่มือโจทย์ฉบับภาษาไทยอยู่ที่ [doc/PROJECT_GUIDE_TH.md](doc/PROJECT_GUIDE_TH.md) และคู่มือสร้าง/รวมไฟล์ส่ง Kaggle อยู่ที่ [submissions/README.md](submissions/README.md)

## เริ่มต้นใช้งาน

1. Clone repository และดาวน์โหลดข้อมูลจาก Competition หรือแหล่งที่ผู้สอนอนุญาต
2. วางไฟล์ตามโครงสร้างในตาราง **ข้อมูลที่ใช้** ด้านล่าง โดยเก็บข้อมูลดิบไว้ใน `data/<task>/data/raw/` และไม่ commit ข้อมูลดิบขึ้น Git
3. เปิด Notebook หลักของ Task ที่ต้องการจาก `notebooks/taskN/taskN.ipynb` แล้วรันทุก cell ตามลำดับ
4. ตรวจไฟล์ผลลัพธ์ราย Task ว่ามี `id` กับคอลัมน์ Task ถูกต้องและครบทุกแถว
5. เมื่อมีผลครบทั้ง 5 Tasks ให้รัน `python scripts/build_submission.py` จาก repository root เพื่อตรวจและสร้างไฟล์รวม
6. ตรวจ `submissions/output/submission.csv` แล้วอัปโหลดไฟล์นั้นไป Kaggle ด้วยตนเอง

แต่ละ Notebook อธิบายวิธีทำงานและสร้างกราฟประกอบการตรวจผล ไม่มี Notebook ใดส่งผลขึ้น Kaggle อัตโนมัติ

## สรุปวิธีใช้งานแต่ละ Task

| Task | โจทย์และวิธีหลัก | ข้อมูลที่ใช้ | Notebook และผลลัพธ์ |
|---|---|---|---|
| 1 | จำแนกบัญชีโกงแบบ binary โดยผสม LightGBM, XGBoost และ CatBoost; เลือก threshold จาก OOF ของ Train | `train.csv`, `test.csv` | [Notebook](notebooks/task1/task1.ipynb) สร้าง `submissions/predictions/task1.csv` (`id,task1`) ใช้ CPU |
| 2 | จำแนกประเภทผู้เล่น 4 คลาส สร้าง axis features และเลือก blend ของ LightGBM, XGBoost, CatBoost และ Logistic Regression ด้วย OOF Macro F1 | `train.csv`, `test.csv`, sample submission | [Notebook](notebooks/task2/task2.ipynb) สร้าง `submissions/predictions/task2.csv` (`id,task2`) ใช้ CPU |
| 3 | ทำนายยอดใช้จ่าย 30 วัน สร้าง feature จากพฤติกรรมและผสม Histogram, LightGBM Quantile และ CatBoost Quantile | `train.csv`, `test.csv`, sample submission | [Notebook](notebooks/task3/task3.ipynb) สร้าง `submissions/predictions/task3.csv` (`id,task3`) หน่วยเป็น THB; ใช้ CPU 4 threads |
| 4 | จำแนกชื่อเกมจากภาพ เปรียบเทียบ EfficientNet-B0 กับ ConvNeXt-Tiny ด้วย Stratified Group K-Fold แล้ว ensemble | Competition metadata และชุดภาพ Task 4 | [Notebook](notebooks/task4/task4.ipynb) สร้าง `/kaggle/working/task4.csv` (`id,task4`) แนะนำรันบน Kaggle พร้อม GPU |
| 5 | ตรวจจับบัญชีผิดปกติแบบ Unsupervised ด้วย Isolation Forest รวมและแยก 5 กลุ่มพฤติกรรม แล้วรวมอันดับคะแนน 70/30 | `test.csv` ของ Task 5 เท่านั้น; flag anomaly 20% | [Notebook](notebooks/task5/task5.ipynb) สร้าง `submissions/predictions/task5.csv` (`id,task5`) |

รายละเอียดคำอธิบายและขั้นตอนของแต่ละ Notebook: [ดัชนี Notebooks](notebooks/README.md) และ README ในโฟลเดอร์ของแต่ละ Task

## วางข้อมูลตรงไหน

สำหรับ Task 1–3 ให้ดาวน์โหลด `train.csv` และ `test.csv` แล้ววางดังนี้:

```text
data/task1/data/raw/train.csv
data/task1/data/raw/test.csv
data/task2/data/raw/train.csv
data/task2/data/raw/test.csv
data/task3/data/raw/train.csv
data/task3/data/raw/test.csv
```

Notebook Task 1–3 ใช้แม่แบบ `submissions/sample_submission.csv` เพื่อจัด ID ของผลลัพธ์ ส่วน Task 2 ค้นหาไฟล์ข้อมูลและแม่แบบให้อัตโนมัติในตำแหน่งมาตรฐาน หากเปิด Notebook จากที่อื่นหรือระบบหาไฟล์ไม่พบ ให้กำหนด `DATA_DIR` และ `SAMPLE_PATH` ใน cell ตั้งค่าต้น Notebook

**Task 4** ต้องแนบ Competition เพื่อใช้ `train.csv`, `test.csv` และ sample submission พร้อมแนบชุดภาพ Task 4 แยกต่างหากใน Kaggle หาก Notebook หา ZIP/โฟลเดอร์ภาพไม่พบ ให้ตั้ง `DATA_SOURCE_PATH` ใน cell Configuration ให้ชี้ไปยัง ZIP หรือโฟลเดอร์ภาพที่แตกแล้ว Notebook มีขั้นตอนตรวจสอบข้อมูลและจะหยุดหากไม่พบ input ที่ต้องใช้

**Task 5** ใช้ `test.csv` เท่านั้นตามวิธี Unsupervised ที่ผู้จัดยืนยันไว้ วางที่ `data/task5/data/raw/test.csv` ก่อนรัน Notebook กำหนดอัตรา anomaly ไว้ที่ 20% และสร้างผลครบ 25,889 IDs ตามข้อมูลของงานนี้

โฟลเดอร์ `data/taskN/data/raw/` มี `.gitkeep` เพื่อให้โครงสร้างอยู่ใน repository แต่ข้อมูลในโฟลเดอร์นี้ถูกละเว้นโดย Git ให้นำไฟล์ข้อมูลจากแหล่งที่ได้รับอนุญาตมาวางในเครื่องของผู้รัน

## ติดตั้งและเปิด Notebook (Task 1–3)

ใช้ environment แยกสำหรับแต่ละ Task โดยเฉพาะ Task 1 กับ Task 3 ซึ่งล็อกไลบรารีคนละเวอร์ชัน ตัวอย่างบน Windows สำหรับ Task 1:

```powershell
py -m venv .venv-task1
.\.venv-task1\Scripts\python.exe -m pip install -r notebooks/task1/requirements.txt
.\.venv-task1\Scripts\python.exe -m jupyter lab
```

เปลี่ยนชื่อ environment และ path ของ `requirements.txt` เป็น `task2` หรือ `task3` เมื่อต้องการรันงานนั้น จาก Jupyter เลือก kernel ของ environment ที่ตรงกับ Task แล้วเปิด Notebook หลัก

Task 4 ออกแบบให้รันบน Kaggle Notebook และตรวจ/ติดตั้ง dependencies ที่จำเป็นใน Notebook เอง ให้เลือก GPU Accelerator ก่อนเริ่มฝึก Task 5 ใช้ NumPy, pandas, scikit-learn และ Matplotlib ใน Python environment ที่รองรับแพ็กเกจเหล่านี้

## รวมผลและส่ง Kaggle

ไฟล์ผลราย Task ต้องมี ID ครบและชื่อคอลัมน์ตามตาราง `submissions/README.md` เมื่อครบทุกไฟล์แล้ว รันจาก repository root:

```powershell
python scripts/build_submission.py
```

สคริปต์จะตรวจ schema และ IDs ก่อนเขียนไฟล์รวมที่ `submissions/output/submission.csv` พร้อมเก็บสำเนาแยกเวอร์ชันไว้ใน `submissions/output/history/` หาก Task ยังขาด ไฟล์แบบปกติจะหยุดพร้อมแจ้งรายการที่ขาด; ใช้ `--fill-missing` ได้เฉพาะการสร้างไฟล์ทดลอง เพราะ Task ที่ขาดจะถูกเติมค่า baseline และไม่ใช่ผลโมเดลจริง

GitHub Actions สามารถตรวจและรวมผลเมื่อมีการ push/merge ตาม workflow แต่ไม่ได้ส่ง Kaggle ให้อัตโนมัติ ให้ดาวน์โหลด artifact ตรวจไฟล์ แล้วอัปโหลดด้วยบัญชีทีมเอง

## ไฟล์สำคัญ

- `doc/PROJECT_GUIDE_TH.md` — สรุปโจทย์และข้อกำหนดภาษาไทย
- `notebooks/taskN/taskN.ipynb` — Notebook หลักแยกตาม Task
- `data/taskN/data/raw/` — ตำแหน่งข้อมูลดิบในเครื่อง
- `submissions/predictions/taskN.csv` — ผลลัพธ์ราย Task สำหรับ workflow รวมไฟล์
- `submissions/output/submission.csv` — ไฟล์รวมล่าสุดที่สร้างในเครื่อง
- `submissions/output/history/` — ประวัติไฟล์รวมที่สร้างในเครื่อง
