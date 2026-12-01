# Runner Identity Search System

Runner re-identification: finds a runner in event photos from face, body shape, clothing color, bib number (EasyOCR), glasses and watch. Built with YOLOv8, InsightFace, OSNet Re-ID and Flask.

> Note: Runner photos, input videos and generated databases are not included (size and personal data).

---

# Runner Attribute Recognition — Project 2

ระบบ **Runner Re-Identification** ที่ detect และระบุตัวตนนักวิ่งจากรูปภาพ
โดยใช้ visual features ได้แก่ หน้าตา, รูปร่าง, เสื้อผ้า, bib number, แว่นตา และนาฬิกา

---

## Pipeline

```
Input image
    │
    ▼
YOLO  ── detect persons → bounding box ต่อคน
    │
    ├─► InsightFace  ── face embedding
    ├─► Attribute    ── สีเสื้อ / สีกางเกง / bib region / แว่น / นาฬิกา
    ├─► OSNet Re-ID  ── body appearance embedding
    └─► EasyOCR     ── bib number (ถ้ามี bib)
            │
            ▼
    Feature vector  ── รวม embeddings ทั้งหมด
            │
            ▼
    Cosine similarity  ── เทียบกับ database.json
            │
            ▼
    Output: annotated image + CSV report
```

---

## โครงสร้างโปรเจกต์

```
Runner_Attribute_Recognition/
├── main.py               # pipeline หลัก
├── requirements.txt
├── README.md
├── database.json         # runner identity database (สร้างเองหรือเพิ่มทีหลัง)
├── input/                # รูปภาพ input (รองรับ subfolder)
│   └── video_XXXXXXXX/
│       ├── ID_1.jpg
│       └── ...
├── models/               # วาง custom model weights ที่นี่
└── reports/
    ├── reid_report_TIMESTAMP.csv
    └── images/
        └── video_XXXXXXXX_ID_1_reid.jpg
```

---

## ติดตั้ง

```bash
pip install -r requirements.txt
```

> **หมายเหตุ:** `torchreid` อาจต้องติดตั้งแยก ถ้า pip install ไม่ผ่านให้ใช้วิธีนี้:
> ```bash
> pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
> ```

---

## วิธีใช้งาน

### 1. เตรียม input
วางรูปภาพในโฟลเดอร์ `input/` (รองรับ subfolder อัตโนมัติ)

```
input/
└── video_20260308_061356/
    ├── ID_1.jpg
    ├── ID_2.jpg
    └── ...
```

### 2. รัน pipeline

```bash
python main.py
```

### 3. ดูผลลัพธ์

| Output | ที่อยู่ |
|--------|---------|
| รูป annotated | `reports/images/*_reid.jpg` |
| CSV summary | `reports/reid_report_TIMESTAMP.csv` |

---

## database.json (optional)

ถ้าต้องการให้ระบบระบุชื่อนักวิ่งได้ ให้สร้าง `database.json` ก่อน:

```json
[
  {
    "id": "runner_001",
    "name": "สมชาย ใจดี",
    "bib": "1234",
    "face_emb": null,
    "body_emb": null
  }
]
```

> embeddings จะถูกเพิ่มอัตโนมัติเมื่อระบบประมวลผลรูปของนักวิ่งคนนั้น

---

## Models ที่ใช้

| Component | Model | โหลดอัตโนมัติ |
|-----------|-------|---------------|
| Person detection | YOLOv8n | ✓ |
| Face embedding | InsightFace buffalo_l | ✓ |
| Body Re-ID | OSNet x0.25 (torchreid) | ✓ |
| Bib OCR | EasyOCR (en) | ✓ |

ถ้าพี่เลี้ยงเตรียม custom weights ไว้ใน `models/` ให้แก้ค่า `YOLO_MODEL` หรือ `REID_MODEL` ใน `main.py`

---

## Features ที่ detect

| Feature | วิธี detect |
|---------|-------------|
| หน้าตา | InsightFace face embedding |
| รูปร่าง / ท่าทาง | OSNet body Re-ID embedding |
| สีเสื้อ (ท่อนบน) | Color analysis (HSV) |
| สีกางเกง (ท่อนล่าง) | Color analysis (HSV) |
| Bib number | Brightness detection + EasyOCR |
| ผลการจับคู่ | Cosine similarity vs database |

---

## CSV Output columns

| Column | คำอธิบาย |
|--------|----------|
| `image` | ชื่อไฟล์รูป |
| `person_idx` | ลำดับคนในรูป (0-based) |
| `bbox` | bounding box (x1,y1,x2,y2) |
| `yolo_conf` | confidence ของ YOLO |
| `shirt_color` | สีเสื้อโดยประมาณ |
| `pants_color` | สีกางเกงโดยประมาณ |
| `has_bib` | พบ bib หรือไม่ |
| `bib_number` | หมายเลข bib (ถ้าอ่านได้) |
| `matched_id` | runner ID ที่ match |
| `matched_name` | ชื่อนักวิ่งที่ match |
| `similarity` | cosine similarity score (0–1) |
| `has_face_emb` | มี face embedding หรือไม่ |
| `has_body_emb` | มี body embedding หรือไม่ |

---

## Dependencies

- Python 3.10+
- ultralytics (YOLOv8)
- insightface
- torchreid
- easyocr
- opencv-python
- Pillow
- torch / torchvision


# sort insolve
# 1. สร้าง database ใหม่ (มี background removal)
python build_database.py

# 2. ทดสอบ search
python search.py input/video_20260201_065945/ID_2.jpg --top 10

# 3. รัน pipeline ทั้งหมด
python main.py

# วิธีkill localhost
kill -9 $(lsof -t -i:5001)