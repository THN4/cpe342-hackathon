# Task 4 — จำแนกชื่อเกมจากภาพ

## ไฟล์หลักและผลลัพธ์

- Notebook: `task4.ipynb`
- ไฟล์คำตอบ: `/kaggle/working/task4.csv` มีคอลัมน์ `id,task4`
- รายงาน, checkpoint และผล validation: `/kaggle/working/task4/runs/<RUN_NAME>/`
- รหัสคลาส: `0=7-11 Knights`, `1=FiveN`, `2=Free Fried`, `3=PUBE`, `4=Roblock` ตาม [datacard](../../data/task4/datacard.txt)

## เตรียม Kaggle

1. เปิด Notebook บน Kaggle และแนบ Competition **Player Intelligence System - CPE342 ML** เพื่อให้ Notebook อ่าน `train.csv`, `test.csv` และ sample submission ได้
2. แนบชุดภาพ Task 4 ที่ได้รับอนุญาตจากผู้จัดเป็น Dataset/ZIP ด้วย ชุดภาพอาจแยกจาก Competition
3. เลือก GPU Accelerator ก่อน Run All เพราะ Notebook ฝึก EfficientNet-B0 และ ConvNeXt-Tiny
4. เปิด Notebook แล้วดู cell `Configuration` หากระบบค้นหาภาพไม่พบ ให้กำหนด `DATA_SOURCE_PATH` เป็น path ของ ZIP หรือโฟลเดอร์ที่แตกไฟล์แล้ว หากค้นหา Competition input ไม่พบ ให้กำหนด `COMPETITION_ROOT_OVERRIDE` ให้เป็นโฟลเดอร์ที่มี Competition CSV
5. รันทุก cell ตามลำดับจนเสร็จ แล้วดาวน์โหลด `task4.csv` จาก Output ของ Kaggle

Notebook พยายามค้นหาชุดภาพที่แนบไว้ก่อน หากไม่พบจะลองดาวน์โหลดจากแหล่งที่ผู้จัดระบุไว้ใน README ของข้อมูล การดาวน์โหลดนี้ต้องใช้อินเทอร์เน็ต หากมี ZIP แนบไว้แล้วให้ระบุ `DATA_SOURCE_PATH` เพื่อใช้ไฟล์นั้นโดยตรง

## วิธีทำงาน

Notebook ตรวจ metadata, label, ID และไฟล์ภาพก่อนฝึก จากนั้นแบ่ง Train แบบ Stratified Group K-Fold จำนวน 3 folds ฝึก EfficientNet-B0 และ ConvNeXt-Tiny สูงสุด 20 epochs พร้อม early stopping แล้วเปรียบเทียบผล OOF ก่อนสร้างคำทำนาย Test ด้วยโมเดล/ensemble ที่กำหนดไว้ใน Notebook

การตั้งค่าหลัก เช่น `EPOCHS`, `N_FOLDS`, `IMAGE_SIZE`, `ARCHITECTURES` และ `ENSEMBLE_WEIGHTS` อยู่ใน cell Configuration ค่าที่ใช้กับ Test เป็นค่าที่ได้จาก Train/validation เท่านั้น อย่าเลือกหรือปรับค่าจาก label ของ Test

## นำไปรวมกับ Task อื่น

ดาวน์โหลด `task4.csv` จาก Kaggle แล้วตรวจว่า ID และจำนวนแถวตรงกับ sample submission จากนั้นนำไฟล์ไปไว้ที่ `submissions/predictions/task4.csv` ใน repository เมื่อมีไฟล์ครบทุก Task ให้ทำตาม [คู่มือรวม submission](../../submissions/README.md) เพื่อสร้าง CSV รวมสำหรับส่ง Kaggle
