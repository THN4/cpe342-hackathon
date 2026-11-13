# Task 4: test.csv update — 12 November 2026

อัปเดตจาก ZIP ภาพที่ลิงก์ใน [README ข้อมูล](../data/task4/README.md) ระบุ
โดยดาวน์โหลดใหม่และเทียบกับชุด local ก่อนเปลี่ยนไฟล์

## สิ่งที่เปลี่ยน

- test.csv เดิมมี `id,class` โดย id เป็นชื่อภาพ
- test.csv ใหม่มี `id,file_name,label` โดย id เป็น ANS ID และ label ว่าง
- มี 25,889 แถวเท่าเดิม แต่ชื่อภาพที่จับคู่กับแต่ละแถวต่างจากเดิมครบทุกแถว
- ใช้ file_name โหลดภาพ และใช้ id จับคู่กับ submission template โดยตรง
- ปิด positional fallback ใน notebook เพื่อไม่ให้กลับไปใช้ลำดับของไฟล์เก่า

## การตรวจสอบและผล

- ตรวจภาพ 57,435 ไฟล์ด้วยขนาดไฟล์และ CRC เทียบกับ ZIP ล่าสุด: ไม่พบความต่าง
- CSV ฝึกใน ZIP ล่าสุดเปลี่ยน schema แต่ภาพและ label ฝึกเทียบแล้วตรงกันทั้งหมด
  จึงเก็บ train.csv local เดิมไว้ตามประกาศที่ให้แก้เฉพาะ test.csv
- ใช้ cached predictions และ probabilities จากรอบฝึกเดิมจับคู่ใหม่ด้วยชื่อภาพ
  ไม่ได้ฝึกโมเดลหรือทำ inference ซ้ำ
- ผลทำนายของแต่ละภาพคงเดิม แต่คำตอบตาม ANS ID เปลี่ยน 20,493 จาก 25,889 แถว
- อัปเดต [ไฟล์ส่งทีม](../submissions/predictions/task4.csv), probabilities, ID mapping และ preview
- ตรวจว่า notebook อ่าน train/test คนละ schema ได้ และตัวรวม submission รับ ANS IDs ครบทุกแถว
- ผ่าน unit tests 5 กรณี รวมถึงภาพเปลี่ยน, ID ซ้ำ, test labels ไม่ว่าง, probabilities ไม่ตรง
  และการจับคู่ตามชื่อภาพโดยไม่ขึ้นกับลำดับแถว

## แหล่งที่มาและ checksum

| ไฟล์ | SHA-256 |
| --- | --- |
| test.csv เดิม | `fb49059f46696a90232bc8de567c96910b30498eee589862cd46fcc088cf2635` |
| test.csv ใหม่ | `e04403485355a19e78c08422d7e25854fabf320538346038e18ec0d189595344` |
| train.csv local ซึ่งไม่ได้เปลี่ยน | `7b92da018f4d7ff3029b45eaa798b0692030d35f051cfecca7e175053acea893` |

ไฟล์เดิมสำรองไว้ใน data/task4/data/raw/releases และ data/task4/outputs/test_updates
รายละเอียดและพาธสำรองรอบนี้อยู่ใน data/task4/outputs/test_data_update.json
ใช้ `python scripts/update_task4_test.py --download` เพื่อทำขั้นตอนเดียวกันเมื่อมีประกาศอัปเดตครั้งต่อไป
