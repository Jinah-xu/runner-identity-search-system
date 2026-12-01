"""
pipeline.py
───────────
Step 1 (extract): อ่านวิดีโอ → detect/track → บันทึก full_shots (เฉพาะที่มีนักวิ่ง) + clean_person_crops
Step 2 (build):   อ่าน full_shots → detect ทุกคน → extract embeddings + อ่านเลข bib → บันทึก database.csv

output structure:
  output/
  ├── database.csv               ← database หลัก
  ├── build_stats.csv            ← สถิติ build (สรุปทุก frame)
  ├── master_processing_log.csv  ← สถิติ extract (สรุปทุกวิดีโอ)
  └── <video_name>/
      ├── full_shots/            ← รูปหมู่ (เฉพาะที่มีนักวิ่ง)
      └── clean_person_crops/    ← รูป crop แต่ละคน

วิธีใช้:
  python pipeline.py                          (รันทั้ง 2 ขั้นตอน)
  python pipeline.py --step extract           (แค่ step 1)
  python pipeline.py --step build             (แค่ step 2)
  python pipeline.py --step build --limit 50  (test แค่ 50 frames)
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ════════════════════════════════════════════════════════════════════
#  CONFIG — Extract step
# ════════════════════════════════════════════════════════════════════

INPUT_FOLDER            = "input"
BASE_OUTPUT_FOLDER      = "output"
VALID_EXTENSIONS        = (".mp4", ".mov", ".avi", ".mkv", ".MOV")

SHOT_INTERVAL           = 25
TRACK_INTERVAL          = 2
PERSON_CONFIDENCE       = 0.5
PADDING                 = 15
EDGE_TOLERANCE          = 20
OVERLAP_THRESHOLD       = 0.20
FORGET_PATIENCE         = 30
MIN_SHARPNESS_THRESHOLD = 100

# ════════════════════════════════════════════════════════════════════
#  CONFIG — Build step
# ════════════════════════════════════════════════════════════════════

OUTPUT_DIR    = Path(BASE_OUTPUT_FOLDER)
DB_CSV_PATH   = OUTPUT_DIR / "database.csv"      # ← อยู่ใน output/
STATS_CSV     = OUTPUT_DIR / "build_stats.csv"   # ← สถิติ build
SEG_MODEL     = "yolov8n.pt"
REID_MODEL    = "osnet_x0_25"
CONF_THRESH   = 0.25
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

# ════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ════════════════════════════════════════════════════════════════════

def calculate_iou(box1, box2):
    x1, y1, x2, y2     = box1
    ax1, ay1, ax2, ay2  = box2
    ix1, iy1 = max(x1, ax1), max(y1, ay1)
    ix2, iy2 = min(x2, ax2), min(y2, ay2)
    inter    = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1    = (x2 - x1) * (y2 - y1)
    return inter / area1 if area1 > 0 else 0


def get_sharpness(image):
    if image.size == 0:
        return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ════════════════════════════════════════════════════════════════════
#  STEP 1 — EXTRACT PEOPLE
# ════════════════════════════════════════════════════════════════════

def run_extract():
    os.makedirs(INPUT_FOLDER, exist_ok=True)
    os.makedirs(BASE_OUTPUT_FOLDER, exist_ok=True)

    video_files = [
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]
    if not video_files:
        print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{INPUT_FOLDER}/'")
        return

    print(f"🔍 พบวิดีโอทั้งหมด {len(video_files)} ไฟล์")

    from ultralytics import YOLO
    print("โหลดโมเดล YOLOv8 Tracker...")
    model = YOLO("yolov8n.pt")

    master_csv = os.path.join(BASE_OUTPUT_FOLDER, "master_processing_log.csv")
    with open(master_csv, mode="w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Video_Name", "Total_Frames", "Full_Shots_Saved",
            "Unique_Runners", "Time_Seconds", "Time_Minutes"
        ])

    for index, video_file in enumerate(video_files, start=1):
        video_path     = os.path.join(INPUT_FOLDER, video_file)
        video_basename = os.path.splitext(video_file)[0]
        output_dir     = os.path.join(BASE_OUTPUT_FOLDER, video_basename)
        frames_dir     = os.path.join(output_dir, "full_shots")
        persons_dir    = os.path.join(output_dir, "clean_person_crops")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(persons_dir, exist_ok=True)

        print(f"\n▶️  [{index}/{len(video_files)}] {video_file} ...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"⚠️  เปิดไม่ได้: {video_file}")
            continue

        frame_count       = 0
        saved_shot_count  = 0
        saved_track_ids   = set()
        best_crops_buffer = {}
        start_time        = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h_f, w_f = frame.shape[:2]
            persons_this_frame = []

            if frame_count % TRACK_INTERVAL == 0:
                results = model.track(
                    frame, persist=True, classes=[0],
                    conf=PERSON_CONFIDENCE, verbose=False, tracker="botsort.yaml"
                )
                boxes = results[0].boxes

                if len(boxes) > 0 and boxes.id is not None:
                    all_boxes = [list(map(int, b.xyxy[0])) for b in boxes]
                    track_ids = boxes.id.int().cpu().tolist()
                    persons_this_frame = track_ids

                    for i, (bcoords, tid) in enumerate(zip(all_boxes, track_ids)):
                        if tid in saved_track_ids:
                            continue
                        x1, y1, x2, y2 = bcoords

                        if (x1 < EDGE_TOLERANCE or y1 < EDGE_TOLERANCE or
                                x2 > w_f - EDGE_TOLERANCE or y2 > h_f - EDGE_TOLERANCE):
                            continue

                        overlap = any(
                            calculate_iou(bcoords, all_boxes[j]) > OVERLAP_THRESHOLD
                            for j in range(len(all_boxes)) if j != i
                        )
                        if overlap:
                            continue

                        crop = frame[
                            max(0, y1-PADDING):min(h_f, y2+PADDING),
                            max(0, x1-PADDING):min(w_f, x2+PADDING)
                        ]
                        if crop.size > 0:
                            sh = get_sharpness(crop)
                            if tid not in best_crops_buffer or sh > best_crops_buffer[tid]["sharpness"]:
                                best_crops_buffer[tid] = {
                                    "image": crop.copy(), "sharpness": sh, "last_seen": frame_count
                                }
                            else:
                                best_crops_buffer[tid]["last_seen"] = frame_count

            # ✅ บันทึก full shot เฉพาะ frame ที่มีนักวิ่ง
            if frame_count % SHOT_INTERVAL == 0 and len(persons_this_frame) > 0:
                cv2.imwrite(
                    os.path.join(frames_dir, f"shot_{saved_shot_count:04d}.jpg"),
                    frame
                )
                saved_shot_count += 1

            # flush buffer
            to_flush = [
                tid for tid, d in best_crops_buffer.items()
                if frame_count - d["last_seen"] > FORGET_PATIENCE
            ]
            for tid in to_flush:
                d = best_crops_buffer.pop(tid)
                if d["sharpness"] >= MIN_SHARPNESS_THRESHOLD:
                    cv2.imwrite(
                        os.path.join(persons_dir, f"runner_{tid:04d}.jpg"),
                        d["image"]
                    )
                    saved_track_ids.add(tid)

            frame_count += 1

        # flush ที่เหลือ
        for tid, d in best_crops_buffer.items():
            if d["sharpness"] >= MIN_SHARPNESS_THRESHOLD:
                cv2.imwrite(
                    os.path.join(persons_dir, f"runner_{tid:04d}.jpg"),
                    d["image"]
                )
                saved_track_ids.add(tid)

        cap.release()
        best_crops_buffer.clear()

        elapsed = time.time() - start_time
        with open(master_csv, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                video_basename, frame_count, saved_shot_count,
                len(saved_track_ids), f"{elapsed:.2f}", f"{elapsed/60:.2f}"
            ])
        print(f"✅ {video_file} | shots: {saved_shot_count} | นักวิ่ง: {len(saved_track_ids)} | {elapsed/60:.2f} นาที")

    print("-" * 50)
    print(f"🎉 เสร็จสิ้น {len(video_files)} ไฟล์")
    print(f"📊 {master_csv}")

# ════════════════════════════════════════════════════════════════════
#  STEP 2 — BUILD DATABASE helpers
# ════════════════════════════════════════════════════════════════════

def bgr_to_color_name(bgr: np.ndarray) -> str:
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 110:             return "black"
    if v > 180 and s < 20: return "white"
    if s < 20:              return "gray"
    if h < 10 or h > 160:  return "red"
    if 10 <= h < 25:        return "orange"
    if 25 <= h < 35:        return "yellow"
    if 35 <= h < 85:        return "green"
    if 85 <= h < 130:       return "blue"
    if 130 <= h < 160:      return "purple"
    return "unknown"


def analyze_attributes(crop_bgr: np.ndarray,
                        mask_crop: np.ndarray | None = None) -> dict:
    h, w = crop_bgr.shape[:2]
    attrs = {
        "shirt_color":   "",
        "pants_color":   "",
        "shoes_color":   "",
        "glasses_color": "",
        "watch_color":   "",
        "has_bib":       False,
    }

    def masked_pixels(y0, y1, x0, x1):
        r = crop_bgr[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
        if r.size == 0:
            return np.empty((0, 3), dtype=np.uint8)
        if mask_crop is not None:
            m = mask_crop[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
            return r[m > 0]
        return r.reshape(-1, 3)

    def filter_bright(px, v_max=160):
        if len(px) == 0:
            return px
        hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        return px[hsv[:, 2] < v_max]

    def best_color(y_start, y_end, x0=0.2, x1=0.8, min_px=10, fb=True):
        best_px, best_n = np.empty((0, 3), dtype=np.uint8), 0
        step = 0.1
        y = y_start
        while y + step <= y_end + 1e-6:
            px = masked_pixels(y, y + step, x0, x1)
            if fb:
                px = filter_bright(px)
            if len(px) >= 10 and len(px) > best_n:
                best_n, best_px = len(px), px
            y += step
        if len(best_px) >= min_px:
            col = bgr_to_color_name(np.median(best_px, axis=0))
            return "" if col == "unknown" else col
        return ""

    attrs["shirt_color"] = best_color(0.15, 0.55)
    attrs["pants_color"] = best_color(0.40, 0.70)

    px_sh = masked_pixels(0.82, 1.00, 0.10, 0.90)
    if len(px_sh) >= 30:
        attrs["shoes_color"] = bgr_to_color_name(np.median(px_sh, axis=0))

    px_gl = masked_pixels(0.05, 0.13, 0.15, 0.85)
    if len(px_gl) >= 20:
        hsv_g     = cv2.cvtColor(px_gl.reshape(-1,1,3), cv2.COLOR_BGR2HSV).reshape(-1,3)
        skin_mask = ((hsv_g[:,0]>=10)&(hsv_g[:,0]<=20)&(hsv_g[:,1]>40)&(hsv_g[:,2]>80))
        non_skin  = px_gl[~skin_mask]
        if len(non_skin) >= 50:
            col = bgr_to_color_name(np.median(non_skin, axis=0).astype(int))
            if col in ("black", "gray"):
                attrs["glasses_color"] = col

    for x0_w, x1_w in [(0.0, 0.25), (0.75, 1.0)]:
        px_w = masked_pixels(0.28, 0.55, x0_w, x1_w)
        px_w = filter_bright(px_w, v_max=200)
        if len(px_w) >= 40:
            col = bgr_to_color_name(np.median(px_w, axis=0).astype(int))
            if col in ("black", "gray", "white"):
                attrs["watch_color"] = col
                break

    torso = crop_bgr[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
    if torso.size > 0:
        torso_m = torso
        if mask_crop is not None:
            m = mask_crop[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
            torso_m = torso.copy(); torso_m[m==0] = 0
        gray = cv2.cvtColor(torso_m, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY)
        cnts, _   = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw*ch > torso.shape[0]*torso.shape[1]*0.025 and 0.5 < cw/(ch+1e-6) < 5.0:
                attrs["has_bib"] = True
                break

    return attrs


def read_bib_number(crop_bgr: np.ndarray) -> str:
    h, w = crop_bgr.shape[:2]
    torso = crop_bgr[int(h*.15):int(h*.60), int(w*.10):int(w*.90)]
    if torso.size == 0:
        return "-"
    try:
        import easyocr
        if not hasattr(read_bib_number, "_reader"):
            read_bib_number._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = read_bib_number._reader.readtext(torso, allowlist="0123456789", detail=0)
        nums    = [r.strip() for r in results if re.fullmatch(r"\d{1,6}", r.strip())]
        if nums:
            return max(nums, key=len)
    except ImportError:
        pass
    except Exception:
        pass
    try:
        import pytesseract
        gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (gray.shape[1]*2, gray.shape[0]*2))
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(
            thresh, config="--psm 7 -c tessedit_char_whitelist=0123456789"
        ).strip()
        nums = re.findall(r"\d{1,6}", text)
        if nums:
            return max(nums, key=len)
    except ImportError:
        pass
    except Exception:
        pass
    return "-"


def extract_face_emb(crop_orig, face_app):
    if face_app is None:
        return None
    try:
        faces = face_app.get(crop_orig)
        if faces:
            best = max(faces, key=lambda f: f.det_score)
            if best.det_score > 0.5:
                return best.normed_embedding.tolist()
    except Exception:
        pass
    return None


def extract_body_emb(crop_bgr, reid_model):
    if reid_model is None:
        return None
    try:
        import torch
        import torchvision.transforms as T
        from PIL import Image
        transform = T.Compose([
            T.Resize((256, 128)), T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        pil    = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        tensor = transform(pil).unsqueeze(0)
        with torch.no_grad():
            emb = reid_model(tensor)
        return emb[0].cpu().numpy().tolist()
    except Exception:
        return None

# ════════════════════════════════════════════════════════════════════
#  STEP 2 — BUILD DATABASE (main)
# ════════════════════════════════════════════════════════════════════

def run_build(limit=None, input_dir=None):
    OUTPUT_DIR.mkdir(exist_ok=True)

    search_roots = [Path(input_dir)] if input_dir else [Path("input"), Path("output")]
    frame_dirs   = []
    for base in search_roots:
        if base.exists():
            frame_dirs += sorted(base.rglob("full_shots"))

    if not frame_dirs:
        print("[ERROR] ไม่พบ full_shots folder")
        sys.exit(1)

    all_frames = []
    for fd in frame_dirs:
        frames = sorted([
            p for p in fd.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        ])
        all_frames.extend(frames)
        print(f"  {fd}: {len(frames)} frames")

    if limit:
        all_frames = all_frames[:limit]
        print(f"[TEST] Limiting to {limit} frames")

    print(f"\nTotal: {len(all_frames)} frames")
    print(f"Output DB   : {DB_CSV_PATH}")
    print(f"Output Stats: {STATS_CSV}\n")

    print("Loading models...")
    from ultralytics import YOLO
    seg_model = YOLO(SEG_MODEL)
    print(f"  YOLO ({SEG_MODEL}) OK")

    face_app = None
    try:
        from insightface.app import FaceAnalysis
        face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        face_app.prepare(ctx_id=0, det_size=(640, 640))
        print("  InsightFace OK")
    except Exception as e:
        print(f"  InsightFace WARN: {e}")

    reid_model = None
    try:
        import torchreid
        reid_model = torchreid.models.build_model(
            name=REID_MODEL, num_classes=1000, pretrained=True)
        reid_model.eval()
        print(f"  OSNet ({REID_MODEL}) OK")
    except Exception as e:
        print(f"  OSNet WARN: {e}")

    ocr_available = False
    try:
        import easyocr
        ocr_available = True
        print("  EasyOCR OK")
    except ImportError:
        try:
            import pytesseract
            ocr_available = True
            print("  Tesseract OK")
        except ImportError:
            print("  OCR: ไม่พบ — ติดตั้ง easyocr เพื่ออ่านเลข bib: pip install easyocr")

    print()

    db_fieldnames = [
        "frame_path", "folder", "frame_name", "person_idx",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "yolo_conf",
        "shirt_color", "pants_color", "shoes_color",
        "glasses_color", "watch_color", "has_bib", "bib_number",
        "face_emb", "body_emb",
    ]

    stats_fieldnames = [
        "frame_path", "folder", "frame_name",
        "persons_detected", "persons_written",
        "face_emb_count", "body_emb_count", "bib_detected",
        "shirt_colors", "pants_colors",
    ]

    written       = 0
    skipped       = 0
    total_face    = 0
    total_body    = 0
    total_bib     = 0
    total_persons = 0
    t_start       = time.time()

    with open(DB_CSV_PATH, "w", newline="", encoding="utf-8") as db_f, \
         open(STATS_CSV,   "w", newline="", encoding="utf-8") as st_f:

        db_writer = csv.DictWriter(db_f, fieldnames=db_fieldnames)
        st_writer = csv.DictWriter(st_f, fieldnames=stats_fieldnames)
        db_writer.writeheader()
        st_writer.writeheader()

        for i, frame_path in enumerate(all_frames, 1):
            folder     = frame_path.parent.name
            frame_name = frame_path.stem

            if i % 50 == 0 or i == 1:
                elapsed = time.time() - t_start
                eta     = (elapsed / i) * (len(all_frames) - i) if i > 0 else 0
                print(f"[{i:4}/{len(all_frames)}] {folder}/{frame_name}"
                      f"  persons={total_persons}  ETA={eta/60:.1f}min", flush=True)

            # อ่านรูป
            if frame_path.suffix.lower() in (".heic", ".heif"):
                try:
                    from PIL import Image as PILImage
                    import pillow_heif
                    pillow_heif.register_heif_opener()
                    img_bgr = cv2.cvtColor(
                        np.array(PILImage.open(frame_path).convert("RGB")),
                        cv2.COLOR_RGB2BGR
                    )
                except Exception:
                    skipped += 1
                    continue
            else:
                img_bgr = cv2.imread(str(frame_path))

            if img_bgr is None:
                skipped += 1
                continue

            # resize
            h_orig, w_orig = img_bgr.shape[:2]
            scale = 1.0
            if max(h_orig, w_orig) > 1280:
                scale   = 1280 / max(h_orig, w_orig)
                img_bgr = cv2.resize(img_bgr, (int(w_orig*scale), int(h_orig*scale)))

            results = seg_model(img_bgr, conf=CONF_THRESH, classes=[0],
                                imgsz=640, verbose=False)
            res     = results[0]

            if res.boxes is None or len(res.boxes) == 0:
                st_writer.writerow({
                    "frame_path": str(frame_path), "folder": folder,
                    "frame_name": frame_name, "persons_detected": 0,
                    "persons_written": 0, "face_emb_count": 0,
                    "body_emb_count": 0, "bib_detected": 0,
                    "shirt_colors": "", "pants_colors": "",
                })
                continue

            frame_face   = 0
            frame_body   = 0
            frame_bib    = 0
            frame_written= 0
            shirt_list   = []
            pants_list   = []

            for pidx, box in enumerate(res.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                conf   = round(float(box.conf[0]), 3)

                if (x2 - x1) < 20 or (y2 - y1) < 40:
                    continue

                crop_orig = img_bgr[y1:y2, x1:x2]
                if crop_orig.size == 0:
                    continue

                attrs    = analyze_attributes(crop_orig, None)
                face_emb = extract_face_emb(crop_orig, face_app) if (x2-x1) >= 60 and (y2-y1) >= 60 else None
                body_emb = extract_body_emb(crop_orig, reid_model)

                bib_number = "-"
                if attrs["has_bib"] and ocr_available:
                    bib_number = read_bib_number(crop_orig)

                if face_emb: frame_face += 1
                if body_emb: frame_body += 1
                if attrs["has_bib"]: frame_bib += 1
                if attrs["shirt_color"]: shirt_list.append(attrs["shirt_color"])
                if attrs["pants_color"]: pants_list.append(attrs["pants_color"])

                # scale bbox กลับ
                if scale != 1.0:
                    x1 = int(x1 / scale)
                    y1 = int(y1 / scale)
                    x2 = int(x2 / scale)
                    y2 = int(y2 / scale)

                db_writer.writerow({
                    "frame_path":    str(frame_path),
                    "folder":        folder,
                    "frame_name":    frame_name,
                    "person_idx":    pidx,
                    "bbox_x1":       x1,
                    "bbox_y1":       y1,
                    "bbox_x2":       x2,
                    "bbox_y2":       y2,
                    "yolo_conf":     conf,
                    "shirt_color":   attrs["shirt_color"],
                    "pants_color":   attrs["pants_color"],
                    "shoes_color":   attrs["shoes_color"],
                    "glasses_color": attrs["glasses_color"],
                    "watch_color":   attrs["watch_color"],
                    "has_bib":       attrs["has_bib"],
                    "bib_number":    bib_number,
                    "face_emb":      ",".join(f"{v:.6f}" for v in face_emb) if face_emb else "",
                    "body_emb":      ",".join(f"{v:.6f}" for v in body_emb) if body_emb else "",
                })
                written       += 1
                frame_written += 1
                total_persons += 1

            total_face += frame_face
            total_body += frame_body
            total_bib  += frame_bib

            st_writer.writerow({
                "frame_path":      str(frame_path),
                "folder":          folder,
                "frame_name":      frame_name,
                "persons_detected":len(res.boxes),
                "persons_written": frame_written,
                "face_emb_count":  frame_face,
                "body_emb_count":  frame_body,
                "bib_detected":    frame_bib,
                "shirt_colors":    "|".join(shirt_list),
                "pants_colors":    "|".join(pants_list),
            })

    elapsed = time.time() - t_start
    face_pct = total_face / max(written, 1) * 100
    body_pct = total_body / max(written, 1) * 100

    print(f"""
══════════════════════════════════════════
 Build Database — Summary
══════════════════════════════════════════
 Frames total     : {len(all_frames)}
 Frames skipped   : {skipped}
 Persons written  : {written:,}
 ├─ face_emb      : {total_face:,}  ({face_pct:.1f}%)
 ├─ body_emb      : {total_body:,}  ({body_pct:.1f}%)
 └─ has_bib       : {total_bib:,}
 Time             : {elapsed:.0f}s  ({elapsed/60:.1f} min)
──────────────────────────────────────────
 Database CSV     : {DB_CSV_PATH}
 Build Stats CSV  : {STATS_CSV}
══════════════════════════════════════════""")

# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["extract", "build", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None,
                        help="จำกัดจำนวน frames ตอน build (ทดสอบ)")
    parser.add_argument("--input-dir", type=str, default=None,
                        help="ระบุ folder ที่มี full_shots/")
    args = parser.parse_args()

    if args.step in ("extract", "all"):
        print("=" * 50)
        print("STEP 1: Extract people from video")
        print("=" * 50)
        run_extract()

    if args.step in ("build", "all"):
        print("\n" + "=" * 50)
        print("STEP 2: Build Re-ID database")
        print("=" * 50)
        run_build(limit=args.limit, input_dir=args.input_dir)


if __name__ == "__main__":
    main()