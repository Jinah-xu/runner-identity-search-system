"""
pipeline.py
───────────
รวม extract_people.py + build_database.py ไว้ในไฟล์เดียว
ทำงานต่อเนื่อง:
  1. อ่านวิดีโอจาก input/ → detect/track คน → บันทึก full_shots + clean_person_crops
  2. อ่าน full_shots → detect ทุกคน → extract embeddings → บันทึก database.csv

วิธีใช้:
  python pipeline.py                  (รันทั้ง 2 ขั้นตอน)
  python pipeline.py --step extract   (แค่ extract จากวิดีโอ)
  python pipeline.py --step build     (แค่ build database จาก full_shots)
  python pipeline.py --limit 100      (build database แค่ 100 frames)
"""

# ════════════════════════════════════════════════════════════════════
#  IMPORTS
# ════════════════════════════════════════════════════════════════════

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ════════════════════════════════════════════════════════════════════
#  PART 1 — CONFIG (extract_people)
# ════════════════════════════════════════════════════════════════════

INPUT_FOLDER        = 'input'
BASE_OUTPUT_FOLDER  = 'output'
VALID_EXTENSIONS    = ('.mp4', '.mov', '.avi', '.mkv', '.MOV')

SHOT_INTERVAL           = 25
TRACK_INTERVAL          = 2
PERSON_CONFIDENCE       = 0.5
PADDING                 = 15
EDGE_TOLERANCE          = 20
OVERLAP_THRESHOLD       = 0.20
FORGET_PATIENCE         = 30
MIN_SHARPNESS_THRESHOLD = 100

# ════════════════════════════════════════════════════════════════════
#  PART 2 — CONFIG (build_database)
# ════════════════════════════════════════════════════════════════════

DB_CSV_PATH  = Path("database.csv")
SEG_MODEL = "yolov8n.pt"   # detect version (ถ้าเป็น detect จริง)
REID_MODEL   = "osnet_x0_25"
CONF_THRESH  = 0.25
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

# ════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ════════════════════════════════════════════════════════════════════

def calculate_iou(box1, box2):
    x1, y1, x2, y2 = box1
    ax1, ay1, ax2, ay2 = box2
    inter_x1, inter_y1 = max(x1, ax1), max(y1, ay1)
    inter_x2, inter_y2 = min(x2, ax2), min(y2, ay2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    box1_area  = (x2 - x1) * (y2 - y1)
    if box1_area == 0:
        return 0
    return inter_area / box1_area


def get_sharpness(image):
    if image.size == 0:
        return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ════════════════════════════════════════════════════════════════════
#  PART 1 — EXTRACT PEOPLE (extract_people.py logic)
# ════════════════════════════════════════════════════════════════════

def run_extract():
    """อ่านวิดีโอ → detect/track → บันทึก full_shots + clean_person_crops"""

    os.makedirs(INPUT_FOLDER, exist_ok=True)
    os.makedirs(BASE_OUTPUT_FOLDER, exist_ok=True)

    video_files = [
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]

    if not video_files:
        print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{INPUT_FOLDER}/'")
        return

    print(f"🔍 พบวิดีโอทั้งหมด {len(video_files)} ไฟล์ เตรียมพร้อมประมวลผล...")

    from ultralytics import YOLO
    print("กำลังโหลดโมเดล YOLOv8 Tracker...")
    model = YOLO('yolov8n.pt')

    master_csv_path = os.path.join(BASE_OUTPUT_FOLDER, 'master_processing_log.csv')
    with open(master_csv_path, mode='w', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow([
            'Video_Name', 'Total_Frames', 'Full_Shots_Saved',
            'Unique_Runners', 'Time_Seconds', 'Time_Minutes'
        ])

    for index, video_file in enumerate(video_files, start=1):
        video_path     = os.path.join(INPUT_FOLDER, video_file)
        video_basename = os.path.splitext(video_file)[0]
        output_dir     = os.path.join(BASE_OUTPUT_FOLDER, video_basename)
        frames_dir     = os.path.join(output_dir, 'full_shots')
        persons_dir    = os.path.join(output_dir, 'clean_person_crops')
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(persons_dir, exist_ok=True)

        print(f"\n▶️ [{index}/{len(video_files)}] กำลังประมวลผล: {video_file} ...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"⚠️ ข้ามไฟล์ {video_file}: ไม่สามารถเปิดอ่านวิดีโอได้")
            continue

        frame_count      = 0
        saved_shot_count = 0
        saved_track_ids  = set()
        best_crops_buffer = {}
        start_time       = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # ก. เซฟรูปช็อตเต็ม
            if frame_count % SHOT_INTERVAL == 0:
                shot_filename = os.path.join(frames_dir, f'shot_{saved_shot_count:04d}.jpg')
                cv2.imwrite(shot_filename, frame)
                saved_shot_count += 1

            # ข. ติดตามคนและเลือกเฟรมที่ชัดที่สุด
            if frame_count % TRACK_INTERVAL == 0:
                h_frame, w_frame = frame.shape[:2]
                results  = model.track(
                    frame, persist=True, classes=[0],
                    conf=PERSON_CONFIDENCE, verbose=False, tracker="botsort.yaml"
                )
                boxes = results[0].boxes

                if len(boxes) > 0 and boxes.id is not None:
                    all_boxes_coords = [list(map(int, b.xyxy[0])) for b in boxes]
                    track_ids        = boxes.id.int().cpu().tolist()

                    for i, (box_coords, track_id) in enumerate(
                            zip(all_boxes_coords, track_ids)):

                        if track_id in saved_track_ids:
                            continue

                        x1, y1, x2, y2 = box_coords

                        is_near_edge = (
                            x1 < EDGE_TOLERANCE or y1 < EDGE_TOLERANCE or
                            x2 > w_frame - EDGE_TOLERANCE or
                            y2 > h_frame - EDGE_TOLERANCE
                        )
                        if is_near_edge:
                            continue

                        is_heavily_overlapped = False
                        for j, other in enumerate(all_boxes_coords):
                            if i == j:
                                continue
                            if calculate_iou(box_coords, other) > OVERLAP_THRESHOLD:
                                is_heavily_overlapped = True
                                break
                        if is_heavily_overlapped:
                            continue

                        cx1 = max(0, x1 - PADDING)
                        cy1 = max(0, y1 - PADDING)
                        cx2 = min(w_frame, x2 + PADDING)
                        cy2 = min(h_frame, y2 + PADDING)
                        cropped = frame[cy1:cy2, cx1:cx2]

                        if cropped.size > 0:
                            sharpness = get_sharpness(cropped)
                            if (track_id not in best_crops_buffer or
                                    sharpness > best_crops_buffer[track_id]['sharpness']):
                                best_crops_buffer[track_id] = {
                                    'image':     cropped.copy(),
                                    'sharpness': sharpness,
                                    'last_seen': frame_count,
                                }
                            else:
                                best_crops_buffer[track_id]['last_seen'] = frame_count

            # ค. ระบบเคลียร์ Buffer
            ids_to_save = []
            for track_id, data in best_crops_buffer.items():
                if frame_count - data['last_seen'] > FORGET_PATIENCE:
                    if data['sharpness'] >= MIN_SHARPNESS_THRESHOLD:
                        person_filename = os.path.join(
                            persons_dir, f'runner_{track_id:04d}.jpg')
                        cv2.imwrite(person_filename, data['image'])
                        saved_track_ids.add(track_id)
                    ids_to_save.append(track_id)
            for tid in ids_to_save:
                del best_crops_buffer[tid]

            frame_count += 1

        # ง. จัดการรูปที่ยังค้างใน Buffer หลังจบวิดีโอ
        for track_id, data in best_crops_buffer.items():
            if data['sharpness'] >= MIN_SHARPNESS_THRESHOLD:
                person_filename = os.path.join(
                    persons_dir, f'runner_{track_id:04d}.jpg')
                cv2.imwrite(person_filename, data['image'])
                saved_track_ids.add(track_id)

        cap.release()
        best_crops_buffer.clear()

        elapsed = time.time() - start_time
        with open(master_csv_path, mode='a', newline='', encoding='utf-8') as file:
            csv.writer(file).writerow([
                video_basename, frame_count, saved_shot_count,
                len(saved_track_ids), f"{elapsed:.2f}", f"{elapsed/60:.2f}"
            ])
        print(f"✅ เสร็จสิ้น {video_file} | นักวิ่ง: {len(saved_track_ids)} คน"
              f" | เวลา: {elapsed/60:.2f} นาที")

    print("-" * 50)
    print(f"🎉 ประมวลผลเสร็จสมบูรณ์ทั้ง {len(video_files)} ไฟล์!")
    print(f"📊 ดูรายงานสรุปได้ที่: {master_csv_path}")

# ════════════════════════════════════════════════════════════════════
#  PART 2 — BUILD DATABASE (build_database.py logic)
# ════════════════════════════════════════════════════════════════════

def import_yolo_seg():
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
        best_px = np.empty((0, 3), dtype=np.uint8)
        best_n = 0
        step = 0.1
        y = y_start

        while y + step <= y_end + 1e-6:
            px = masked_pixels(y, y + step, x0, x1)

            if fb:
                px = filter_bright(px)

            if len(px) < 10:
                continue   # ❗ ไม่ใช้ fallback มั่ว

            # ✅ อัปเดต best_px
            if len(px) > best_n:
                best_px = px
                best_n = len(px)

            y += step

        if len(best_px) >= min_px:
            color = bgr_to_color_name(np.median(best_px, axis=0))

            # ❗ กันสีแปลก
            if color in ["unknown"]:
                return ""

            return color

        return ""

    attrs["shirt_color"] = best_color(0.15, 0.55)
    attrs["pants_color"] = best_color(0.40, 0.70)

    px_sh = masked_pixels(0.82, 1.00, 0.10, 0.90)
    if len(px_sh) >= 30:
        attrs["shoes_color"] = bgr_to_color_name(np.median(px_sh, axis=0))

    px_gl = masked_pixels(0.05, 0.13, 0.15, 0.85)
    if len(px_gl) >= 20:
        hsv_g     = cv2.cvtColor(px_gl.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        skin_mask = ((hsv_g[:, 0] >= 10) & (hsv_g[:, 0] <= 20) &
                     (hsv_g[:, 1] > 40)  & (hsv_g[:, 2] > 80))
        non_skin  = px_gl[~skin_mask]
        if len(non_skin) >= 50:
            col = bgr_to_color_name(np.median(non_skin, axis=0).astype(int))
            if col in ["black", "gray"]:
                attrs["glasses_color"] = col
            
    for x0_w, x1_w in [(0.0, 0.25), (0.75, 1.0)]:
        px_w = masked_pixels(0.28, 0.55, x0_w, x1_w)
        px_w = filter_bright(px_w, v_max=200)
        if len(px_w) >= 40:
            col = bgr_to_color_name(np.median(px_w, axis=0).astype(int))
            if col in ["black", "gray", "white"]:
                attrs["watch_color"] = col
                break

    torso = crop_bgr[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
    if torso.size > 0:
        if mask_crop is not None:
            m       = mask_crop[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
            torso_m = torso.copy()
            torso_m[m == 0] = 0
        else:
            torso_m = torso
        gray = cv2.cvtColor(torso_m, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY)
        cnts, _   = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            asp  = cw / (ch + 1e-6)
            if area > torso.shape[0]*torso.shape[1]*0.025 and 0.5 < asp < 5.0:
                attrs["has_bib"] = True
                break

    return attrs


def remove_background_crop(img_bgr, x1, y1, x2, y2, seg_result, person_idx):
    if seg_result.masks is None or person_idx >= len(seg_result.masks):
        crop = img_bgr[y1:y2, x1:x2]
        return crop, crop, None

    mask_full = seg_result.masks.data[person_idx].cpu().numpy()
    mask_full = cv2.resize(mask_full, (img_bgr.shape[1], img_bgr.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    mask_bin  = (mask_full > 0.5).astype(np.uint8)
    crop_orig = img_bgr[y1:y2, x1:x2]
    mask_crop = mask_bin[y1:y2, x1:x2]

    if crop_orig.size == 0:
        return img_bgr, img_bgr, None

    bg          = np.full_like(crop_orig, 128)
    mask_3ch    = np.stack([mask_crop] * 3, axis=-1)
    crop_masked = np.where(mask_3ch, crop_orig, bg)
    return crop_orig, crop_masked, mask_crop


def extract_body_emb(crop_masked, reid_model):
    if reid_model is None:
        return None
    try:
        import torch
        import torchvision.transforms as T
        from PIL import Image
        transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        pil    = Image.fromarray(cv2.cvtColor(crop_masked, cv2.COLOR_BGR2RGB))
        tensor = transform(pil).unsqueeze(0)
        with torch.no_grad():
            emb = reid_model(tensor)
        return emb[0].cpu().numpy().tolist()
    except Exception:
        return None


def extract_face_emb(crop_orig, face_app):
    # if face_app is None:
    #     return None
    # try:
    #     faces = face_app.get(crop_orig)
    #     if faces:
    #         best = max(faces, key=lambda f: f.det_score)
    #         if best.det_score > 0.5:
    #             return best.normed_embedding.tolist()
    # except Exception:
    #     pass
    return None


def run_build(limit=None, input_dir=None):
    """อ่าน full_shots → extract embeddings → บันทึก database.csv"""

    search_roots = []
    if input_dir:
        search_roots = [Path(input_dir)]
    else:
        for base in [Path("input"), Path("output")]:
            if base.exists():
                search_roots.append(base)

    frame_dirs = []
    for base in search_roots:
        frame_dirs += sorted(base.rglob("full_shots"))

    if not frame_dirs:
        print(f"[ERROR] ไม่พบ full_shots folder")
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

    print(f"\nTotal: {len(all_frames)} frames to process")
    print(f"Output: {DB_CSV_PATH}\n")

    print("Loading models...")
    YOLO         = import_yolo_seg()
    # FaceAnalysis = import_insightface() # ปิดไว้ตามที่คุณทำ ถูกต้องแล้ว
    torchreid    = import_torchreid()

    print(f"  YOLO seg ({SEG_MODEL})")
    seg_model = YOLO(SEG_MODEL)

    reid_model = None
    if torchreid:
        print(f"  OSNet ({REID_MODEL})")
        try:
            reid_model = torchreid.models.build_model(
                name=REID_MODEL, num_classes=1000, pretrained=True)
            reid_model.eval()
        except Exception as e:
            print(f"  [WARN] ไม่สามารถโหลด OSNet ได้: {e}")

    fieldnames = [
        "frame_path", "folder", "frame_name", "person_idx",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "yolo_conf",
        "shirt_color", "pants_color", "shoes_color",
        "glasses_color", "watch_color", "has_bib",
        "face_emb", "body_emb",
    ]

    written       = 0
    skipped       = 0
    total_persons = 0
    t_start       = time.time()

    with open(DB_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, frame_path in enumerate(all_frames, 1):
            # แสดง Progress แบบ Real-time
            elapsed = time.time() - t_start
            avg_time = elapsed / i if i > 0 else 0
            eta = avg_time * (len(all_frames) - i)
            print(f"Processing frame {i}/{len(all_frames)} | Persons: {total_persons} | ETA: {eta:.1f}s    ", end='\r')

            # ประมวลผลทุกๆ 2 เฟรม (0, 2, 4...)
            if i % 2 == 1:
                continue

            img_bgr = cv2.imread(str(frame_path))
            if img_bgr is None:
                skipped += 1
                continue

            # Resize ให้เล็ก (640px) เพื่อให้ Mac M2 รันลื่นๆ
            MAX_SIZE = 800
            h, w = img_bgr.shape[:2]
            if max(h, w) > MAX_SIZE:
                scale = MAX_SIZE / max(h, w)
                img_bgr = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))

            # YOLO Detect
            try:
                results = seg_model(img_bgr, conf=0.15, classes=[0], imgsz=640, verbose=False)
                res = results[0]
            except Exception:
                continue

            if res.boxes is None or len(res.boxes) == 0:
                continue
            
            # จำกัดคนต่อเฟรมเพื่อความเร็ว
            boxes = res.boxes[:5] 

            for pidx, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                conf   = round(float(box.conf[0]), 3)

                if (x2 - x1) < 30 or (y2 - y1) < 60:
                    continue

                crop_orig = img_bgr[y1:y2, x1:x2]
                
                # วิเคราะห์คุณลักษณะ (เสื้อ, กางเกง, ฯลฯ)
                attrs = analyze_attributes(crop_orig, None)

                # ดึง Body Embedding (Re-ID)
                body_emb_str = ""
                # if reid_model:
                #     try:
                #         emb = extract_body_emb(crop_orig, reid_model)
                #         if emb:
                #             body_emb_str = ",".join(f"{v:.6f}" for v in emb)
                #     except:
                #         body_emb_str = ""

                row = {
                    "frame_path":    str(frame_path),
                    "folder":        frame_path.parent.name,
                    "frame_name":    frame_path.stem,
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
                    "face_emb":      "", 
                    "body_emb":      body_emb_str,
                }
                writer.writerow(row)
                written += 1
                total_persons += 1

    elapsed = time.time() - t_start
    print(f"\n\n─────────────────────────────────")
    print(f" Done: {DB_CSV_PATH}")
    print(f" Total Persons: {written}")
    print(f" Time: {elapsed/60:.1f} min")
    print(f"─────────────────────────────────")

# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline: extract people from video + build Re-ID database"
    )
    parser.add_argument(
        "--step", choices=["extract", "build", "all"], default="all",
        help="extract=แค่ extract จากวิดีโอ | build=แค่ build database | all=ทั้งคู่ (default)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="จำกัดจำนวน frames ตอน build (สำหรับทดสอบ)"
    )
    parser.add_argument(
        "--input-dir", type=str, default=None,
        help="ระบุ folder ที่มี full_shots/ สำหรับ build step"
    )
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