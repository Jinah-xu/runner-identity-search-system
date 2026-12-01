"""
Runner Re-Identification Pipeline
──────────────────────────────────
ขั้นตอน:
  1. YOLO Segment  — detect + ตัด background ออก เหลือแค่ตัวคน
  2. InsightFace   — face embedding
  3. Attribute     — สีเสื้อ / bib / แว่น / นาฬิกา
  4. Body Re-ID    — appearance embedding (OSNet)
  5. OCR           — อ่าน bib number
  6. Merge         — combine face + body embedding
  7. Search        — cosine similarity เทียบกับ database.csv
  8. Output        — รูป annotated + CSV report
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─── Config ───────────────────────────────────────────────────────────────────

INPUT_DIR    = Path("input")
REPORT_DIR   = Path("reports")
IMG_OUT_DIR  = REPORT_DIR / "images"
DB_CSV_PATH  = Path("database.csv")

SEG_MODEL       = "yolov8n-seg.pt"
REID_MODEL      = "osnet_x0_25"
CONF_THRESHOLD  = 0.35
SIMILARITY_TOP_K = 3

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# ─── Lazy imports ─────────────────────────────────────────────────────────────

def import_yolo():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError:
        print("[ERROR] pip install ultralytics")
        sys.exit(1)

def import_insightface():
    try:
        from insightface.app import FaceAnalysis
        return FaceAnalysis
    except ImportError:
        print("[WARN] ไม่มี insightface — ข้าม face embedding")
        return None

def import_torchreid():
    try:
        import torchreid
        return torchreid
    except ImportError:
        print("[WARN] ไม่มี torchreid — ข้าม body Re-ID embedding")
        return None

def import_easyocr():
    try:
        import easyocr
        return easyocr
    except ImportError:
        print("[WARN] ไม่มี easyocr — ข้าม bib OCR")
        return None

# ─── Background removal ───────────────────────────────────────────────────────

def remove_background(img_bgr: np.ndarray, seg_model) -> tuple:
    """ตัด background ออก คืน (crop_orig, crop_masked, bbox)"""
    results = seg_model(img_bgr, conf=CONF_THRESHOLD, classes=[0], verbose=False)
    res     = results[0]

    if res.masks is None or len(res.masks) == 0:
        h, w = img_bgr.shape[:2]
        return img_bgr, img_bgr, (0, 0, w, h)

    boxes = res.boxes
    areas = [(i, (b[2]-b[0])*(b[3]-b[1])) for i, b in enumerate(boxes.xyxy.tolist())]
    best  = max(areas, key=lambda x: x[1])[0]

    x1, y1, x2, y2 = map(int, boxes.xyxy[best].tolist())
    x1, y1 = max(0, x1), max(0, y1)

    mask_full = res.masks.data[best].cpu().numpy()
    mask_full = cv2.resize(mask_full,
                           (img_bgr.shape[1], img_bgr.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    mask_bin  = (mask_full > 0.5).astype(np.uint8)

    crop_orig = img_bgr[y1:y2, x1:x2]
    mask_crop = mask_bin[y1:y2, x1:x2]

    if crop_orig.size == 0:
        h, w = img_bgr.shape[:2]
        return img_bgr, img_bgr, (0, 0, w, h)

    bg          = np.full_like(crop_orig, 128)
    mask_3ch    = np.stack([mask_crop] * 3, axis=-1)
    crop_masked = np.where(mask_3ch, crop_orig, bg)

    return crop_orig, crop_masked, (x1, y1, x2, y2)

# ─── Attribute detection ──────────────────────────────────────────────────────

def bgr_to_color_name(bgr: np.ndarray) -> str:
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 75:              return "black"
    if v > 180 and s < 40: return "white"
    if s < 30:              return "gray"
    if h < 10 or h > 160:  return "red"
    if 10 <= h < 25:        return "orange"
    if 25 <= h < 35:        return "yellow"
    if 35 <= h < 85:        return "green"
    if 85 <= h < 130:       return "blue"
    if 130 <= h < 160:      return "purple"
    return "unknown"


def analyze_attributes(crop_bgr: np.ndarray, mask_crop: np.ndarray | None = None) -> dict:
    """
    วิเคราะห์ attribute จาก crop
    ใช้ mask กรอง background ออกก่อนคำนวณสี
    region % calibrated จาก debug: shirt=30-45%, pants=50-68%
    """
    h, w = crop_bgr.shape[:2]
    attrs = {
        "shirt_color": "",
        "pants_color": "",
        "has_bib":     False,
        "bib_region":  None,
        "bib_number":  None,
    }

    def masked_median_color(y0, y1, x0, x1):
        region = crop_bgr[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
        if region.size == 0:
            return ""
        if mask_crop is not None:
            m = mask_crop[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
            pixels = region[m > 0]
            if len(pixels) > 20:
                return bgr_to_color_name(np.median(pixels, axis=0))
        return bgr_to_color_name(np.median(region, axis=(0, 1)))

    # shirt: 30-45%
    attrs["shirt_color"] = masked_median_color(0.30, 0.45, 0.25, 0.75)
    # pants: 50-68%
    attrs["pants_color"] = masked_median_color(0.50, 0.68, 0.25, 0.75)

    # bib: หา bright rectangle ใน torso 28-55%
    torso = crop_bgr[int(h*.28):int(h*.55), int(w*.15):int(w*.85)]
    if torso.size > 0:
        if mask_crop is not None:
            m = mask_crop[int(h*.28):int(h*.55), int(w*.15):int(w*.85)]
            torso_m = torso.copy()
            torso_m[m == 0] = 0
        else:
            torso_m = torso
        gray = cv2.cvtColor(torso_m, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area   = cw * ch
            aspect = cw / (ch + 1e-6)
            if area > (torso.shape[0] * torso.shape[1] * 0.03) and 0.6 < aspect < 4.0:
                attrs["has_bib"]    = True
                attrs["bib_region"] = (x, y + int(h * 0.28), cw, ch)
                break
    return attrs

# ─── OCR ─────────────────────────────────────────────────────────────────────

def read_bib_number(crop_bgr, bib_region, ocr_reader) -> str | None:
    if ocr_reader is None or bib_region is None:
        return None
    x, y, w, h = bib_region
    pad = 8
    bib_crop = crop_bgr[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
    if bib_crop.size == 0:
        return None
    try:
        res     = ocr_reader.readtext(bib_crop, allowlist="0123456789")
        numbers = [r[1] for r in res if r[2] > 0.4 and r[1].isdigit()]
        return numbers[0] if numbers else None
    except Exception:
        return None

# ─── Embedding ────────────────────────────────────────────────────────────────

def cosine_sim(a, b) -> float:
    a, b  = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def search_database(query_emb: np.ndarray, db: list[dict],
                    emb_key: str, top_k: int = SIMILARITY_TOP_K) -> list[dict]:
    results = []
    for entry in db:
        emb = entry.get(emb_key)
        if emb is None:
            continue
        sim = cosine_sim(query_emb, emb)
        results.append({**entry, "similarity": sim})
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_k]

# ─── Database loader ──────────────────────────────────────────────────────────

def load_database(path: Path) -> list[dict]:
    if not path.exists():
        return []
    db = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = {
                "id":          row.get("runner_id", ""),
                "filepath":    row.get("filepath", ""),
                "folder":      row.get("folder", ""),
                "shirt_color": row.get("shirt_color", ""),
                "face_emb":    None,
                "body_emb":    None,
            }
            for key in ("face_emb", "body_emb"):
                s = row.get(key, "").strip()
                if s:
                    entry[key] = [float(x) for x in s.split(",")]
            db.append(entry)
    return db

# ─── Visual output ────────────────────────────────────────────────────────────

def get_font(size, bold=False):
    for p in ["/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


COLORS = {
    "identified": (80, 200, 120),
    "candidate":  (240, 180, 50),
    "unknown":    (180, 80, 80),
}


def draw_output(img_bgr: np.ndarray, detections: list[dict], out_path: Path):
    pil  = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_sm = get_font(13)
    f_md = get_font(15, bold=True)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        top = det["top_matches"][0] if det["top_matches"] else None

        if top and top["similarity"] > 0.75:
            status = "identified"
            label  = f"{top['id']}  {top['similarity']:.0%}"
        elif top and top["similarity"] > 0.55:
            status = "candidate"
            label  = f"? {top['id']}  {top['similarity']:.0%}"
        else:
            status = "unknown"
            label  = "Unknown"

        color = COLORS[status]
        for t in range(3):
            draw.rectangle([x1-t, y1-t, x2+t, y2+t], outline=color)

        bb   = draw.textbbox((0,0), label, font=f_md)
        tw   = bb[2] - bb[0] + 16
        th   = bb[3] - bb[1] + 8
        draw.rectangle([x1, y1-th-4, x1+tw, y1], fill=color)
        draw.text((x1+8, y1-th), label, font=f_md, fill=(0, 0, 0))

        attrs = det.get("attributes", {})
        lines = []
        if attrs.get("shirt_color"):  lines.append(f"shirt: {attrs['shirt_color']}")
        if attrs.get("pants_color"):  lines.append(f"pants: {attrs['pants_color']}")
        if attrs.get("has_bib"):
            bib_n = attrs.get("bib_number") or "detected"
            lines.append(f"bib: {bib_n}")
        for i, line in enumerate(lines):
            draw.text((x1+6, y2+4+i*16), line, font=f_sm, fill=color)

        if attrs.get("bib_region"):
            bx, by, bw, bh = attrs["bib_region"]
            draw.rectangle([x1+bx, y1+by, x1+bx+bw, y1+by+bh],
                           outline=(255, 220, 50), width=2)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    draw.text((8, pil.height-20),
              f"Runner Re-ID  •  {ts}", font=f_sm, fill=(120,120,120))
    pil.save(out_path, quality=92)

# ─── Process one image ────────────────────────────────────────────────────────

def process_image(img_path, seg_model, face_app, reid_model, ocr_reader, db):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise ValueError(f"Cannot read: {img_path}")

    # ── segment → ตัด background ─────────────────────────────────────────────
    results = seg_model(img_bgr, conf=CONF_THRESHOLD, classes=[0], verbose=False)
    res     = results[0]

    if res.masks is None or len(res.masks) == 0:
        return [], img_bgr

    detections = []
    for idx in range(len(res.masks)):
        box      = res.boxes[idx]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1  = max(0, x1), max(0, y1)

        # masked crop
        mask_full = res.masks.data[idx].cpu().numpy()
        mask_full = cv2.resize(mask_full,
                               (img_bgr.shape[1], img_bgr.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        mask_bin  = (mask_full > 0.5).astype(np.uint8)
        crop_orig = img_bgr[y1:y2, x1:x2]
        mask_crop = mask_bin[y1:y2, x1:x2]
        if crop_orig.size == 0:
            continue

        bg          = np.full_like(crop_orig, 128)
        mask_3ch    = np.stack([mask_crop] * 3, axis=-1)
        crop_masked = np.where(mask_3ch, crop_orig, bg)

        det = {
            "bbox":        (x1, y1, x2, y2),
            "yolo_conf":   round(float(box.conf[0]), 3),
            "face_emb":    None,
            "body_emb":    None,
            "attributes":  {},
            "top_matches": [],
        }

        # face emb (จาก crop เดิม)
        if face_app:
            try:
                faces = face_app.get(crop_orig)
                if faces:
                    best = max(faces, key=lambda f: f.det_score)
                    if best.det_score > 0.5:
                        det["face_emb"] = best.normed_embedding.tolist()
            except Exception:
                pass

        # attributes (ส่ง mask เพื่อกรอง background)
        det["attributes"] = analyze_attributes(crop_orig, mask_crop)

        # body emb (จาก masked crop)
        if reid_model:
            try:
                import torch
                import torchvision.transforms as T
                transform = T.Compose([
                    T.Resize((256, 128)),
                    T.ToTensor(),
                    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
                ])
                pil    = Image.fromarray(cv2.cvtColor(crop_masked, cv2.COLOR_BGR2RGB))
                tensor = transform(pil).unsqueeze(0)
                with torch.no_grad():
                    emb = reid_model(tensor)
                det["body_emb"] = emb[0].cpu().numpy().tolist()
            except Exception:
                pass

        # OCR bib
        if ocr_reader and det["attributes"].get("has_bib"):
            bib_num = read_bib_number(
                crop_orig, det["attributes"]["bib_region"], ocr_reader)
            det["attributes"]["bib_number"] = bib_num

        # search
        query_emb = det["face_emb"] or det["body_emb"]
        emb_key   = "face_emb" if det["face_emb"] else "body_emb"
        if query_emb and db:
            det["top_matches"] = search_database(
                np.array(query_emb), db, emb_key)

        detections.append(det)

    return detections, img_bgr


def flatten_for_csv(img_name, det_idx, det):
    attrs = det.get("attributes", {})
    top   = det["top_matches"][0] if det["top_matches"] else {}
    return {
        "image":        img_name,
        "person_idx":   det_idx,
        "bbox":         str(det["bbox"]),
        "yolo_conf":    det["yolo_conf"],
        "shirt_color":  attrs.get("shirt_color", ""),
        "pants_color":  attrs.get("pants_color", ""),
        "has_bib":      attrs.get("has_bib", False),
        "bib_number":   attrs.get("bib_number", ""),
        "matched_id":   top.get("id", "unknown"),
        "similarity":   round(top.get("similarity", 0), 4),
        "has_face_emb": det["face_emb"] is not None,
        "has_body_emb": det["body_emb"] is not None,
    }

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not INPUT_DIR.exists():
        print(f"[ERROR] ไม่พบ {INPUT_DIR.resolve()}")
        sys.exit(1)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted([
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
    ])

    if not images:
        print(f"[WARN] ไม่พบรูปภาพใน {INPUT_DIR}/")
        sys.exit(0)

    print(f"Found  : {len(images)} image(s)")
    print(f"Output : {REPORT_DIR}/\n")

    # โหลด models
    print("Loading models...")
    YOLO         = import_yolo()
    FaceAnalysis = import_insightface()
    torchreid    = import_torchreid()
    easyocr_lib  = import_easyocr()

    print(f"  [1/4] YOLO seg ({SEG_MODEL})")
    seg_model = YOLO(SEG_MODEL)

    face_app = None
    if FaceAnalysis:
        print("  [2/4] InsightFace")
        try:
            face_app = FaceAnalysis(name="buffalo_l",
                                    providers=["CPUExecutionProvider"])
            face_app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as e:
            print(f"        [WARN] {e}")

    reid_model = None
    if torchreid:
        print(f"  [3/4] OSNet ({REID_MODEL})")
        try:
            reid_model = torchreid.models.build_model(
                name=REID_MODEL, num_classes=1000, pretrained=True)
            reid_model.eval()
        except Exception as e:
            print(f"        [WARN] {e}")

    ocr_reader = None
    if easyocr_lib:
        print("  [4/4] EasyOCR")
        try:
            ocr_reader = easyocr_lib.Reader(["en"], gpu=False, verbose=False)
        except Exception as e:
            print(f"        [WARN] {e}")

    # โหลด database
    db = load_database(DB_CSV_PATH)
    has_face = sum(1 for r in db if r.get("face_emb"))
    has_body = sum(1 for r in db if r.get("body_emb"))
    print(f"\nDatabase: {len(db)} entries  (face={has_face}, body={has_body})")
    if len(db) == 0:
        print("          [WARN] รัน build_database.py ก่อน")
    print()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = REPORT_DIR / f"reid_report_{timestamp}.csv"

    all_rows      = []
    total_persons = 0

    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.parent.name}/{img_path.name}",
              end=" ... ", flush=True)
        t0 = time.time()
        try:
            detections, img_bgr = process_image(
                img_path, seg_model, face_app, reid_model, ocr_reader, db)

            out_img = IMG_OUT_DIR / f"{img_path.parent.name}_{img_path.stem}_reid.jpg"
            draw_output(img_bgr, detections, out_img)

            for j, det in enumerate(detections):
                all_rows.append(flatten_for_csv(img_path.name, j, det))

            total_persons += len(detections)
            elapsed = time.time() - t0
            print(f"→ {len(detections)} person(s)  ({elapsed:.1f}s)")
        except Exception as e:
            print(f"→ ERROR: {e}")

    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n✓ CSV    → {csv_path}")
        print(f"✓ Images → {IMG_OUT_DIR}/")

    identified = sum(1 for r in all_rows if r["similarity"] > 0.75)
    candidate  = sum(1 for r in all_rows if 0.55 < r["similarity"] <= 0.75)
    unknown    = sum(1 for r in all_rows if r["similarity"] <= 0.55)

    print(f"""
─────────────────────────────────
 Summary
─────────────────────────────────
 Total images   : {len(images)}
 Total persons  : {total_persons}
 → Identified   : {identified}
 → Candidate    : {candidate}
 → Unknown      : {unknown}
─────────────────────────────────""")


if __name__ == "__main__":
    main()