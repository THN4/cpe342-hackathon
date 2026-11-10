# CPE342-Hackathon

## Task 4: Game Title Detection

### Kaggle API token

ใส่ token จาก **Generate New Token** ที่ https://www.kaggle.com/settings/api
ในไฟล์ `.env` ที่ repo root (ระดับเดียวกับ README.md):

```dotenv
KAGGLE_API_TOKEN=your_api_token_here
```

มี `.env.example` เป็น template และ `.env` ถูกยกเว้นใน Git แล้ว
เซลล์ authentication ใน notebook ใช้ `python-dotenv` โหลดไฟล์นี้อัตโนมัติ
ทั้งเมื่อเปิดจาก repo root และจากโฟลเดอร์ Kaggle โดยไม่แสดง token ใน output
หลังแก้ token หรือ Restart Kernel ให้รันเซลล์ authentication ใหม่

### รัน local บน Windows / NVIDIA GPU

รัน `./Kaggle/setup_task4.ps1` จาก PowerShell เพื่อติดตั้ง environment แยกที่
`.venv-task4` ด้วย PyTorch 2.7.1 / torchvision 0.22.1 (CUDA 12.6)
และตรวจ EfficientNet forward pass โดยไม่ใช้แพ็กเกจที่ปะปนใน user site-packages
สคริปต์นี้ดาวน์โหลด PyTorch CUDA ประมาณ 2.7 GB ในครั้งแรก

ใน VS Code Notebook เลือก **Select Kernel → Python Environments** แล้วเลือก
`.venv-task4/Scripts/python.exe` จาก repo นี้ จากนั้น **Restart Kernel → Run All**
หากยังเจอ traceback ที่ `AppData/Roaming/Python/Python312/site-packages/torch`
แสดงว่ายังใช้ kernel เก่า ให้เปลี่ยน kernel ก่อนรันต่อ

### รันบน Kaggle

Notebook: [Kaggle/task4_game_title_detection.ipynb](Kaggle/task4_game_title_detection.ipynb)

เปิดใน Kaggle Notebook เลือก GPU และแนบข้อมูลการแข่งขัน
`player-intelligence-system-cpe-342-ml` แล้ว Run All ตามลำดับ
เปิด Internet เพื่อดาวน์โหลด pretrained EfficientNet-B0 weights ครั้งแรก
หากไม่มีข้อมูลแนบ notebook จะดาวน์โหลดด้วย `kagglehub.competition_download()`
ซึ่งต้องใช้บัญชีที่ authenticate และยอมรับกติกาการแข่งขันแล้ว

ข้อมูลจริงใน Kaggle package ใช้ชื่อ `04_image_classification` และมีเพียง datacard
กับ README ที่ลิงก์ ZIP ภาพบน Google Drive ตัว notebook รองรับการดาวน์โหลด ZIP นี้ด้วย
`gdown` และแตกไฟล์ใน output directory หรือใช้ `Kaggle/data/task4_images.zip` ที่ดาวน์โหลดแล้ว
ZIP มี train 31,546 แถว และ test 25,889 แถว พร้อมภาพ JPEG

ใช้ `LABEL_MAPPING` ตาม `datacard.txt`: 0=7-11 Knights, 1=FiveN,
2=Free Fried, 3=PUBE, 4=Roblock
ข้อมูลจริงใช้ชื่อเกมแบบข้อความในคอลัมน์ `class`
และใช้ `id` เป็นชื่อภาพ ส่วน template ใช้ ID แบบ `ANS00001` จึงไม่สามารถ join ด้วย image ID ได้
ผู้ใช้ยืนยันให้จับคู่ตามลำดับแถวแล้ว จึงกำหนด `ALLOW_POSITIONAL_SUBMISSION=True`
โดยรักษาลำดับเดิมของ test.csv และ template และบันทึก `submission_id_mapping.csv`
สำหรับตรวจสอบคู่ image ID กับ ANS ID

Notebook ตรวจ datacard, schema, ไฟล์ภาพ และภาพซ้ำก่อนฝึก 3-fold ensemble
เลือก checkpoint ด้วย Macro F1 พร้อมบันทึกคะแนน OOF, confusion matrix และ probability
หากชื่อคอลัมน์ไม่ตรง ให้ตั้งค่า `IMAGE_COLUMN`, `LABEL_COLUMN` และ `ID_COLUMN`
หากมี session/player ID ให้ตั้ง `GROUP_COLUMN` เพื่อป้องกันกลุ่มเดียวกันข้าม fold

ผลลัพธ์อยู่ใน `/kaggle/working/task4_outputs/` บน Kaggle หรือ `task4_outputs/`
เมื่อรัน local:

- `task4_predictions.csv`: คอลัมน์ ID และคำตอบ Task 4 สำหรับรวมกับงานอื่น
- `submission_task4.csv`: แทนเฉพาะ Task 4 และใช้ delimiter ตาม template (ข้อมูลจริงใช้ comma)
- checkpoint แต่ละ fold, OOF/test probabilities, training history และ run metadata

ค่าของ Task อื่นใน submission ยังมาจาก sample template ต้องรวมคำตอบจริงก่อนส่ง
Notebook ยังไม่มีผลการฝึกจริงที่บันทึกไว้; ต้องรันกับข้อมูลการแข่งขันก่อนจึงจะได้คะแนนและไฟล์คำตอบ

เมื่อเปลี่ยน mapping คลาส ให้ Restart Kernel และรันใหม่ตั้งแต่ configuration จนถึง training/inference
เพื่อให้ checkpoint และ prediction ใช้ลำดับคลาสเดียวกัน

### เอกสารต้นฉบับ Task 4

คัดลอกจาก `04_image_classification` ในชุดข้อมูลการแข่งขัน:

- [README.md — ลิงก์ดาวน์โหลดภาพ](Kaggle/task4/README.md)
- [datacard.txt — รายละเอียดข้อมูลและเลขคลาส](Kaggle/task4/datacard.txt)
