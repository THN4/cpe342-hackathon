# Notebooks ของโปรเจกต์

ใช้ Notebook หลักหนึ่งไฟล์ต่อ Task และติดตั้ง requirements ของ Task นั้นใน environment ที่เลือก

| Task | Notebook หลัก | วิธีและสถานะ |
|---|---|---|
| 1 | [task1/task1.ipynb](task1/task1.ipynb) | Ensemble เดิม; ยืนยันตรง #33 บน Linux |
| 2 | [task2/task2.ipynb](task2/task2.ipynb) | 4-class blend; ยังไม่ยืนยันการรันใหม่ตรง #33 |
| 3 | [task3/task3.ipynb](task3/task3.ipynb) | Joint quantile blend; ยืนยันตรง #33 บน Windows |
| 4 | [task4/task4.ipynb](task4/task4.ipynb) | จำแนกภาพเกม; คงไฟล์เดิมตามที่ผู้ใช้ระบุ |
| 5 | [task5/task5.ipynb](task5/task5.ipynb) | Grouped Isolation Forest 20%; คงไฟล์เดิมตามที่ผู้ใช้ระบุ |

README ใน Task 1–3 อธิบายวิธีรัน input/output กราฟ และข้อจำกัดการทำซ้ำ ส่วน Task 5 ใช้ README เดิม Task 4–5 ไม่ได้รับการแก้ไขในรอบจัดระเบียบนี้

Task 1–3 สร้าง CSV ราย Task ที่ `submissions/predictions/taskN.csv` ต้องนำไปประกอบเป็น submission รวมผ่านขั้นตอนของทีมก่อนส่ง Kaggle

Task 1 กับ Task 3 ใช้ไลบรารีคนละรุ่นในการตรวจยืนยัน ให้แยก environment เมื่อจำเป็นต้องทำซ้ำผลครบทุกแถว
