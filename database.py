"""
build_database.py
─────────────────
Pre-process video frames: detect ทุกคนในแต่ละ frame
แล้วบันทึก embedding + attributes ลง database.csv

structure ที่รองรับ:
  input/
  ├── frames1/
  │   ├── frame_0000.jpg
  │   └── ...
  └── frames2/
      └── ...

output CSV columns:
  frame_path, folder, frame_name, person_idx,
  bbox_x1, bbox_y1, bbox_x2, bbox_y2, yolo_conf,
  shirt_color, pants_color, shoes_color, glasses_color, watch_color, has_bib,
  face_emb, body_emb

วิธีใช้:
  python build_database.py
  python build_database.py --folders frames1          (เฉพาะ folder นั้น)
  python build_database.py --limit 100               (test แค่ 100 frames)
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ─── Config ───────────────────────────────────────────────────────────────────

INPUT_DIR    = Path("input")
DB_CSV_PATH  = Path("database.csv")
SEG_MODEL    = "yolov8n-seg.pt"
REID_MODEL   = "osnet_x0_25"
CONF_THRESH  = 0.35
SUPPORTED_EXT = {".jpg", ".jpeg", ".png"}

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

# ─── Color helpers ────────────────────────────────────────────────────────────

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
            m  = mask_crop[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
            return r[m > 0]
        return r.reshape(-1, 3)

    def filter_bright(px, v_max=160):
        if len(px) == 0:
            return px
        hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        return px[hsv[:, 2] < v_max]

    def best_color(y_start, y_end, x0=0.2, x1=0.8, min_px=30, fb=True):
        best_px, best_n = np.empty((0, 3), dtype=np.uint8), 0
        step = 0.05
        y = y_start
        while y + step <= y_end + 1e-6:
            px = masked_pixels(y, y + step, x0, x1)
            if fb:
                px = filter_bright(px)
            if len(px) > best_n and len(px) >= min_px:
                best_n, best_px = len(px), px
            y += step
        if len(best_px) >= min_px:
            return bgr_to_color_name(np.median(best_px, axis=0))
        return ""

    attrs["shirt_color"] = best_color(0.20, 0.48)
    attrs["pants_color"] = best_color(0.38, 0.50)

    # shoes (82-100%)
    px_sh = masked_pixels(0.82, 1.00, 0.10, 0.90)
    if len(px_sh) >= 30:
        attrs["shoes_color"] = bgr_to_color_name(np.median(px_sh, axis=0))

    # glasses (5-13%)
    px_gl = masked_pixels(0.05, 0.13, 0.15, 0.85)
    if len(px_gl) >= 20:
        hsv_g    = cv2.cvtColor(px_gl.reshape(-1,1,3), cv2.COLOR_BGR2HSV).reshape(-1,3)
        skin_mask = ((hsv_g[:,0] >= 10) & (hsv_g[:,0] <= 20) &
                     (hsv_g[:,1] > 40)  & (hsv_g[:,2] > 80))
        non_skin  = px_gl[~skin_mask]
        if len(non_skin) >= 15:
            attrs["glasses_color"] = bgr_to_color_name(
                np.median(non_skin, axis=0).astype(int))

    # watch (28-55% ด้านข้าง)
    for x0_w, x1_w in [(0.0, 0.25), (0.75, 1.0)]:
        px_w = masked_pixels(0.28, 0.55, x0_w, x1_w)
        px_w = filter_bright(px_w, v_max=200)
        if len(px_w) >= 15:
            col = bgr_to_color_name(np.median(px_w, axis=0).astype(int))
            if col in ("black", "gray", "white", "blue", "orange", "red"):
                attrs["watch_color"] = col
                break

    # bib (22-55%)
    torso = crop_bgr[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
    if torso.size > 0:
        if mask_crop is not None:
            m = mask_crop[int(h*.22):int(h*.55), int(w*.12):int(w*.88)]
            torso_m = torso.copy(); torso_m[m == 0] = 0
        else:
            torso_m = torso
        gray = cv2.cvtColor(torso_m, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            asp  = cw / (ch + 1e-6)
            if area > torso.shape[0]*torso.shape[1]*0.025 and 0.5 < asp < 5.0:
                attrs["has_bib"] = True
                break

    return attrs

# ─── Background removal ───────────────────────────────────────────────────────

def remove_background_crop(img_bgr, x1, y1, x2, y2, seg_result, person_idx):
    """Extract masked crop สำหรับ person_idx จาก seg result"""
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

# ─── Embedding extractors ─────────────────────────────────────────────────────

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
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        pil    = Image.fromarray(cv2.cvtColor(crop_masked, cv2.COLOR_BGR2RGB))
        tensor = transform(pil).unsqueeze(0)
        with torch.no_grad():
            emb = reid_model(tensor)
        return emb[0].cpu().numpy().tolist()
    except Exception:
        return None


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

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folders", nargs="+", default=None,
                        help="ระบุ folder ที่จะ process เช่น frames1 frames2")
    parser.add_argument("--limit", type=int, default=None,
                        help="จำกัดจำนวน frames (สำหรับทดสอบ)")
    args = parser.parse_args()

    # หา frame folders
    if args.folders:
        frame_dirs = [INPUT_DIR / f for f in args.folders]
    else:
        frame_dirs = sorted([
            p for p in INPUT_DIR.iterdir()
            if p.is_dir() and p.name.startswith("frame")
        ])

    if not frame_dirs:
        print(f"[ERROR] ไม่พบ frame folders ใน {INPUT_DIR}/")
        sys.exit(1)

    # รวม images ทุก folder
    all_frames = []
    for fd in frame_dirs:
        frames = sorted([
            p for p in fd.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        ])
        all_frames.extend(frames)
        print(f"  {fd.name}: {len(frames)} frames")

    if args.limit:
        all_frames = all_frames[:args.limit]
        print(f"[TEST] Limiting to {args.limit} frames")

    print(f"\nTotal: {len(all_frames)} frames to process")
    print(f"Output: {DB_CSV_PATH}\n")

    # โหลด models
    print("Loading models...")
    YOLO         = import_yolo()
    FaceAnalysis = import_insightface()
    torchreid    = import_torchreid()

    print(f"  YOLO seg ({SEG_MODEL})")
    seg_model = YOLO(SEG_MODEL)

    face_app = None
    if FaceAnalysis:
        print("  InsightFace")
        try:
            face_app = FaceAnalysis(name="buffalo_l",
                                    providers=["CPUExecutionProvider"])
            # ใน build_database.py ส่วน InsightFace
            face_app.prepare(ctx_id=0, det_size=(1280, 1280)) # ปรับจาก 640 เป็น 1280
        except Exception as e:
            print(f"  [WARN] {e}")

    reid_model = None
    if torchreid:
        print(f"  OSNet ({REID_MODEL})")
        try:
            reid_model = torchreid.models.build_model(
                name=REID_MODEL, num_classes=1000, pretrained=True)
            reid_model.eval()
        except Exception as e:
            print(f"  [WARN] {e}")

    print()

    fieldnames = [
        "frame_path", "folder", "frame_name", "person_idx",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "yolo_conf",
        "shirt_color", "pants_color", "shoes_color",
        "glasses_color", "watch_color", "has_bib",
        "face_emb", "body_emb",
    ]

    written      = 0
    skipped      = 0
    total_persons = 0
    t_start      = time.time()

    with open(DB_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, frame_path in enumerate(all_frames, 1):
            folder     = frame_path.parent.name
            frame_name = frame_path.stem

            # progress ทุก 50 frames
            if i % 50 == 0 or i == 1:
                elapsed  = time.time() - t_start
                eta      = elapsed / i * (len(all_frames) - i)
                print(f"[{i:4}/{len(all_frames)}] {folder}/{frame_name}"
                      f"  persons={total_persons}  ETA={eta/60:.1f}min",
                      flush=True)

            img_bgr = cv2.imread(str(frame_path))
            if img_bgr is None:
                skipped += 1
                continue

            # YOLO segment — detect ทุกคนในรูป
            results  = seg_model(img_bgr, conf=CONF_THRESH,
                                 classes=[0], verbose=False)
            res      = results[0]

            if res.boxes is None or len(res.boxes) == 0:
                continue

            for pidx, box in enumerate(res.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                conf   = round(float(box.conf[0]), 3)

                # ข้าม crop เล็กเกิน (น่าจะเป็น background detection)
                if (x2 - x1) < 30 or (y2 - y1) < 60:
                    continue

                crop_orig, crop_masked, mask_crop = remove_background_crop(
                    img_bgr, x1, y1, x2, y2, res, pidx)

                attrs    = analyze_attributes(crop_orig, mask_crop)
                face_emb = extract_face_emb(crop_orig, face_app)
                body_emb = extract_body_emb(crop_masked, reid_model)

                row = {
                    "frame_path":   str(frame_path),
                    "folder":       folder,
                    "frame_name":   frame_name,
                    "person_idx":   pidx,
                    "bbox_x1":      x1,
                    "bbox_y1":      y1,
                    "bbox_x2":      x2,
                    "bbox_y2":      y2,
                    "yolo_conf":    conf,
                    "shirt_color":  attrs["shirt_color"],
                    "pants_color":  attrs["pants_color"],
                    "shoes_color":  attrs["shoes_color"],
                    "glasses_color":attrs["glasses_color"],
                    "watch_color":  attrs["watch_color"],
                    "has_bib":      attrs["has_bib"],
                    "face_emb":     ",".join(f"{v:.6f}" for v in face_emb) if face_emb else "",
                    "body_emb":     ",".join(f"{v:.6f}" for v in body_emb) if body_emb else "",
                }
                writer.writerow(row)
                written      += 1
                total_persons += 1

    elapsed = time.time() - t_start
    print(f"""
─────────────────────────────────
 Done
─────────────────────────────────
 Frames processed : {len(all_frames)}
 Persons written  : {written}
 Skipped frames   : {skipped}
 Time             : {elapsed:.0f}s ({elapsed/60:.1f} min)
 Output           : {DB_CSV_PATH}
─────────────────────────────────""")


if __name__ == "__main__":
    main()