
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from color_utils import analyze_person_colors
except ImportError:
    def _p2c(bgr):
        b,g,r=int(bgr[0]),int(bgr[1]),int(bgr[2])
        hsv=cv2.cvtColor(np.uint8([[[b,g,r]]]),cv2.COLOR_BGR2HSV)[0][0]
        h,s,v=int(hsv[0]),int(hsv[1]),int(hsv[2])
        if v<55: return "black"
        if v<90 and s>50: return "black"
        if s<55 and v<100: return "black"
        if v>150 and s<120: return "white"
        if v>200 and s<150: return "white"
        if s<55: return "gray"
        if h<10 or h>170: return "red"
        if 10<=h<22: return "orange"
        if 22<=h<38: return "yellow"
        if 38<=h<85: return "green"
        if 85<=h<135: return "blue"
        if 135<=h<170: return "purple"
        return "unknown"
    def _gc(crop,y0,y1,x0=0.15,x1=0.85,mp=20):
        h,w=crop.shape[:2]
        r=crop[int(h*y0):int(h*y1),int(w*x0):int(w*x1)]
        if r.size==0: return ""
        px=r.reshape(-1,3).astype(np.float32)
        hsv=cv2.cvtColor(px.astype(np.uint8).reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3).astype(np.float32)
        mask=(hsv[:,2]>10)&(hsv[:,2]<252); v=px[mask]; v=v if len(v)>=mp else px
        if len(v)==0: return ""
        m=np.median(v,axis=0).astype(np.uint8); c=_p2c(m)
        return "" if c=="unknown" else c
    def analyze_person_colors(crop):
        return {"shirt":_gc(crop,0.18,0.48),"pants":_gc(crop,0.52,0.80),"shoes":_gc(crop,0.88,1.00,mp=10)}

# ════════════════════════════════════════════════════════════════════
#  CONFIG — Extract step
# ════════════════════════════════════════════════════════════════════

INPUT_FOLDER            = "input"
BASE_OUTPUT_FOLDER      = "output"
VALID_EXTENSIONS        = (".mp4",".mov",".avi",".mkv",".MOV")

SHOT_INTERVAL           = 25       # บันทึก full shot ทุก N frames
TRACK_INTERVAL          = 2        # track คนทุก N frames
PERSON_CONFIDENCE       = 0.40
PADDING                 = 15
EDGE_TOLERANCE          = 15       # ขอบ (px) — ไม่เข้มมาก
OVERLAP_THRESHOLD       = 0.30
FORGET_PATIENCE         = 30
MIN_SHARPNESS_EXTRACT   = 80       # sharpness สำหรับ clean_person_crops

# ════════════════════════════════════════════════════════════════════
#  CONFIG — Build step
# ════════════════════════════════════════════════════════════════════

OUTPUT_DIR          = Path(BASE_OUTPUT_FOLDER)
DB_CSV_PATH         = OUTPUT_DIR / "database.csv"
STATS_CSV           = OUTPUT_DIR / "build_stats.csv"
SEG_MODEL           = "yolov8n.pt"
REID_MODEL          = "osnet_x0_25"
CONF_THRESH         = 0.25
SUPPORTED_EXT       = {".jpg",".jpeg",".png",".heic",".heif"}
HEAD_CROP_RATIO     = 0.18

# ── Crop quality thresholds ──────────────────────────────────────────
# ต้องการเห็น "เต็มตัว" → aspect ratio height/width ต้องสูงพอ
# คนเต็มตัวสูงประมาณ 2-4 เท่าของกว้าง
MIN_CROP_WIDTH      = 50           # px
MIN_CROP_HEIGHT     = 120          # px — ต้องสูงพอเพื่อให้เห็น shirt+pants
MIN_ASPECT_RATIO    = 1.5          # height/width ต้องมากกว่านี้ (คนตั้งตรง)
BBOX_EDGE_MARGIN    = 20           # px จากขอบภาพ
MIN_SHARPNESS_BUILD = 60           # ความชัดขั้นต่ำ

# ════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════

def calculate_iou(box1, box2):
    x1,y1,x2,y2=box1; ax1,ay1,ax2,ay2=box2
    ix1,iy1=max(x1,ax1),max(y1,ay1); ix2,iy2=min(x2,ax2),min(y2,ay2)
    inter=max(0,ix2-ix1)*max(0,iy2-iy1); area1=(x2-x1)*(y2-y1)
    return inter/area1 if area1>0 else 0


def get_sharpness(image):
    if image.size==0: return 0
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray,cv2.CV_64F).var()


def is_valid_crop(x1, y1, x2, y2, img_w, img_h):
    """
    ตรวจว่า crop นี้ valid สำหรับ build step
    ต้องการ:
      1. ขนาดพอ (กว้าง+สูง)
      2. Aspect ratio สูง (เห็นคนเต็มตัว ไม่ใช่แค่แขน)
      3. ไม่ชิดขอบ
    """
    cw = x2 - x1
    ch = y2 - y1

    # ขนาดพอ
    if cw < MIN_CROP_WIDTH or ch < MIN_CROP_HEIGHT:
        return False, f"too_small({cw}x{ch})"

    # Aspect ratio: คนเต็มตัวต้องสูงกว่ากว้าง
    # ถ้า aspect < 1.5 แสดงว่าเห็นแค่บางส่วน (แขน/ลำตัวบน)
    if cw > 0 and ch/cw < MIN_ASPECT_RATIO:
        return False, f"bad_aspect({ch/cw:.1f}<{MIN_ASPECT_RATIO})"

    # ไม่ชิดขอบ
    if (x1 < BBOX_EDGE_MARGIN or y1 < BBOX_EDGE_MARGIN or
            x2 > img_w - BBOX_EDGE_MARGIN or y2 > img_h - BBOX_EDGE_MARGIN):
        return False, "edge"

    return True, "ok"


def crop_body_only(img_bgr):
    h = img_bgr.shape[0]
    cut = int(h * HEAD_CROP_RATIO)
    body = img_bgr[cut:, :]
    return body if body.size > 0 else img_bgr


def extract_body_emb(crop_bgr, reid_model):
    if reid_model is None: return None
    try:
        import torch, torchvision.transforms as T
        from PIL import Image
        transform = T.Compose([T.Resize((256,128)), T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        body = crop_body_only(crop_bgr)
        if body.shape[0] < 20 or body.shape[1] < 10: return None
        pil = Image.fromarray(cv2.cvtColor(body, cv2.COLOR_BGR2RGB))
        tensor = transform(pil).unsqueeze(0)
        with torch.no_grad(): emb = reid_model(tensor)
        return emb[0].cpu().numpy().tolist()
    except Exception: return None


def detect_bib(crop_bgr):
    h, w = crop_bgr.shape[:2]
    if h < 60 or w < 30: return False
    torso = crop_bgr[int(h*0.20):int(h*0.55), int(w*0.10):int(w*0.90)]
    if torso.size == 0: return False
    gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area_ratio = cw*ch / (torso.shape[0]*torso.shape[1]+1e-6)
        aspect = cw / (ch+1e-6)
        if area_ratio > 0.02 and 0.4 < aspect < 6.0: return True
    return False


def read_bib_number(crop_bgr):
    h, w = crop_bgr.shape[:2]
    if h < 60: return "-"
    torso = crop_bgr[int(h*0.15):int(h*0.60), int(w*0.10):int(w*0.90)]
    if torso.size == 0: return "-"
    try:
        import easyocr
        if not hasattr(read_bib_number, "_reader"):
            read_bib_number._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = read_bib_number._reader.readtext(torso, allowlist="0123456789", detail=0)
        nums = [r.strip() for r in results if re.fullmatch(r"\d{1,6}", r.strip())]
        if nums: return max(nums, key=len)
    except Exception: pass
    return "-"

# ════════════════════════════════════════════════════════════════════
#  STEP 1 — EXTRACT
# ════════════════════════════════════════════════════════════════════

def run_extract():
    os.makedirs(INPUT_FOLDER, exist_ok=True)
    os.makedirs(BASE_OUTPUT_FOLDER, exist_ok=True)
    video_files = [f for f in os.listdir(INPUT_FOLDER)
                   if f.lower().endswith(VALID_EXTENSIONS)]
    if not video_files:
        print(f"❌ ไม่พบวิดีโอใน '{INPUT_FOLDER}/'"); return

    print(f"🔍 พบวิดีโอ {len(video_files)} ไฟล์")
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    master_csv = os.path.join(BASE_OUTPUT_FOLDER, "master_processing_log.csv")
    with open(master_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Video_Name","Total_Frames","Full_Shots_Saved",
                                  "Unique_Runners","Time_Seconds","Time_Minutes"])

    for index, video_file in enumerate(video_files, start=1):
        video_path = os.path.join(INPUT_FOLDER, video_file)
        video_basename = os.path.splitext(video_file)[0]
        output_dir = os.path.join(BASE_OUTPUT_FOLDER, video_basename)
        frames_dir = os.path.join(output_dir, "full_shots")
        persons_dir = os.path.join(output_dir, "clean_person_crops")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(persons_dir, exist_ok=True)
        print(f"\n▶️  [{index}/{len(video_files)}] {video_file} ...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): print(f"⚠️  เปิดไม่ได้: {video_file}"); continue

        frame_count = 0; saved_shot_count = 0
        saved_track_ids = set(); best_crops_buffer = {}
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            h_f, w_f = frame.shape[:2]
            persons_this_frame = []

            if frame_count % TRACK_INTERVAL == 0:
                results = model.track(frame, persist=True, classes=[0],
                                      conf=PERSON_CONFIDENCE, verbose=False,
                                      tracker="botsort.yaml")
                boxes = results[0].boxes
                if len(boxes) > 0 and boxes.id is not None:
                    all_boxes = [list(map(int, b.xyxy[0])) for b in boxes]
                    track_ids = boxes.id.int().cpu().tolist()
                    persons_this_frame = track_ids

                    for i, (bcoords, tid) in enumerate(zip(all_boxes, track_ids)):
                        if tid in saved_track_ids: continue
                        x1, y1, x2, y2 = bcoords
                        cw, ch = x2-x1, y2-y1

                        # ✅ ขนาดพอ
                        if cw < MIN_CROP_WIDTH or ch < MIN_CROP_HEIGHT: continue

                        # ✅ aspect ratio — เห็นเต็มตัว
                        if cw > 0 and ch/cw < MIN_ASPECT_RATIO: continue

                        # ✅ ไม่ชิดขอบ
                        if (x1 < EDGE_TOLERANCE or y1 < EDGE_TOLERANCE or
                                x2 > w_f-EDGE_TOLERANCE or y2 > h_f-EDGE_TOLERANCE):
                            continue

                        overlap = any(
                            calculate_iou(bcoords, all_boxes[j]) > OVERLAP_THRESHOLD
                            for j in range(len(all_boxes)) if j != i
                        )
                        if overlap: continue

                        cx1,cy1 = max(0,x1-PADDING), max(0,y1-PADDING)
                        cx2,cy2 = min(w_f,x2+PADDING), min(h_f,y2+PADDING)
                        crop = frame[cy1:cy2, cx1:cx2]
                        if crop.size == 0: continue

                        sh = get_sharpness(crop)
                        if tid not in best_crops_buffer or sh > best_crops_buffer[tid]["sharpness"]:
                            best_crops_buffer[tid] = {"image":crop.copy(),"sharpness":sh,"last_seen":frame_count}
                        else:
                            best_crops_buffer[tid]["last_seen"] = frame_count

            # บันทึก full shot เฉพาะ frame ที่มีนักวิ่ง
            if frame_count % SHOT_INTERVAL == 0 and len(persons_this_frame) > 0:
                cv2.imwrite(os.path.join(frames_dir, f"shot_{saved_shot_count:04d}.jpg"), frame)
                saved_shot_count += 1

            # flush buffer
            to_flush = [tid for tid,d in best_crops_buffer.items()
                        if frame_count-d["last_seen"] > FORGET_PATIENCE]
            for tid in to_flush:
                d = best_crops_buffer.pop(tid)
                if d["sharpness"] >= MIN_SHARPNESS_EXTRACT:
                    cv2.imwrite(os.path.join(persons_dir, f"runner_{tid:04d}.jpg"), d["image"])
                    saved_track_ids.add(tid)
            frame_count += 1

        for tid, d in best_crops_buffer.items():
            if d["sharpness"] >= MIN_SHARPNESS_EXTRACT:
                cv2.imwrite(os.path.join(persons_dir, f"runner_{tid:04d}.jpg"), d["image"])
                saved_track_ids.add(tid)
        cap.release(); best_crops_buffer.clear()

        elapsed = time.time() - start_time
        with open(master_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([video_basename, frame_count, saved_shot_count,
                                     len(saved_track_ids), f"{elapsed:.2f}", f"{elapsed/60:.2f}"])
        print(f"✅ {video_file} | shots:{saved_shot_count} | นักวิ่ง:{len(saved_track_ids)} | {elapsed/60:.2f}นาที")
    print(f"🎉 เสร็จสิ้น | {master_csv}")

# ════════════════════════════════════════════════════════════════════
#  STEP 2 — BUILD
# ════════════════════════════════════════════════════════════════════

def run_build(limit=None, input_dir=None):
    OUTPUT_DIR.mkdir(exist_ok=True)
    search_roots = [Path(input_dir)] if input_dir else [Path("input"), Path("output")]
    frame_dirs = []
    for base in search_roots:
        if base.exists(): frame_dirs += sorted(base.rglob("full_shots"))
    if not frame_dirs: print("[ERROR] ไม่พบ full_shots folder"); sys.exit(1)

    all_frames = []
    for fd in frame_dirs:
        frames = sorted([p for p in fd.iterdir()
                         if p.is_file() and p.suffix.lower() in SUPPORTED_EXT])
        all_frames.extend(frames)
        print(f"  {fd}: {len(frames)} frames")
    if limit: all_frames = all_frames[:limit]; print(f"[TEST] Limiting to {limit} frames")
    print(f"\nTotal: {len(all_frames)} frames")

    print("Loading models...")
    from ultralytics import YOLO
    seg_model = YOLO(SEG_MODEL); print(f"  YOLO ({SEG_MODEL}) OK")
    reid_model = None
    try:
        import torchreid
        reid_model = torchreid.models.build_model(name=REID_MODEL, num_classes=1000, pretrained=True)
        reid_model.eval(); print(f"  OSNet ({REID_MODEL}) OK")
    except Exception as e: print(f"  OSNet WARN: {e}")
    ocr_available = False
    try: import easyocr; ocr_available = True; print("  EasyOCR OK")
    except ImportError: print("  OCR: pip install easyocr")
    print()

    db_fieldnames = ["frame_path","folder","frame_name","person_idx",
                     "bbox_x1","bbox_y1","bbox_x2","bbox_y2","yolo_conf",
                     "shirt_color","pants_color","shoes_color","has_bib","bib_number","body_emb"]
    stats_fieldnames = ["frame_path","folder","frame_name","persons_detected",
                        "persons_written","persons_skipped","skip_reason",
                        "body_emb_count","bib_detected","shirt_colors","pants_colors"]

    written=0; skipped_frame=0; skipped_crop=0
    total_body=0; total_bib=0; total_persons=0; t_start=time.time()

    with open(DB_CSV_PATH, "w", newline="", encoding="utf-8") as db_f, \
         open(STATS_CSV,   "w", newline="", encoding="utf-8") as st_f:
        db_writer = csv.DictWriter(db_f, fieldnames=db_fieldnames)
        st_writer = csv.DictWriter(st_f, fieldnames=stats_fieldnames)
        db_writer.writeheader(); st_writer.writeheader()

        for i, frame_path in enumerate(all_frames, 1):
            folder = frame_path.parent.name; frame_name = frame_path.stem
            if i%50==0 or i==1:
                elapsed = time.time()-t_start
                eta = (elapsed/i)*(len(all_frames)-i) if i>0 else 0
                print(f"[{i:4}/{len(all_frames)}] {folder}/{frame_name}"
                      f"  persons={total_persons}  ETA={eta/60:.1f}min", flush=True)

            if frame_path.suffix.lower() in (".heic",".heif"):
                try:
                    from PIL import Image as PILImage
                    import pillow_heif; pillow_heif.register_heif_opener()
                    img_bgr = cv2.cvtColor(
                        np.array(PILImage.open(frame_path).convert("RGB")),
                        cv2.COLOR_RGB2BGR)
                except Exception: skipped_frame+=1; continue
            else:
                img_bgr = cv2.imread(str(frame_path))
            if img_bgr is None: skipped_frame+=1; continue

            h_orig,w_orig = img_bgr.shape[:2]; scale=1.0
            if max(h_orig,w_orig) > 1280:
                scale = 1280/max(h_orig,w_orig)
                img_bgr = cv2.resize(img_bgr, (int(w_orig*scale), int(h_orig*scale)))
            h_img,w_img = img_bgr.shape[:2]

            results = seg_model(img_bgr, conf=CONF_THRESH, classes=[0], imgsz=640, verbose=False)
            res = results[0]
            if res.boxes is None or len(res.boxes)==0:
                st_writer.writerow({"frame_path":str(frame_path),"folder":folder,
                    "frame_name":frame_name,"persons_detected":0,"persons_written":0,
                    "persons_skipped":0,"skip_reason":"","body_emb_count":0,
                    "bib_detected":0,"shirt_colors":"","pants_colors":""}); continue

            frame_body=0; frame_bib=0; frame_written=0; frame_skipped=0
            shirt_list=[]; pants_list=[]; skip_reasons=[]

            for pidx, box in enumerate(res.boxes):
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                x1,y1 = max(0,x1), max(0,y1)
                x2,y2 = min(w_img,x2), min(h_img,y2)
                conf = round(float(box.conf[0]),3)

                # ✅ Quality check: ขนาด + aspect ratio + ขอบ
                valid, reason = is_valid_crop(x1,y1,x2,y2,w_img,h_img)
                if not valid:
                    frame_skipped+=1; skipped_crop+=1
                    skip_reasons.append(reason); continue

                crop_full = img_bgr[y1:y2, x1:x2]
                if crop_full.size == 0:
                    frame_skipped+=1; skipped_crop+=1
                    skip_reasons.append("empty"); continue

                # ✅ Sharpness check
                sh = get_sharpness(crop_full)
                if sh < MIN_SHARPNESS_BUILD:
                    frame_skipped+=1; skipped_crop+=1
                    skip_reasons.append(f"blur({sh:.0f})"); continue

                colors = analyze_person_colors(crop_full)
                has_bib = detect_bib(crop_full)
                body_emb = extract_body_emb(crop_full, reid_model)

                bib_number = "-"
                if has_bib and ocr_available: bib_number = read_bib_number(crop_full)
                if body_emb: frame_body+=1
                if has_bib: frame_bib+=1
                if colors["shirt"]: shirt_list.append(colors["shirt"])
                if colors["pants"]: pants_list.append(colors["pants"])

                if scale!=1.0:
                    x1,y1,x2,y2 = int(x1/scale),int(y1/scale),int(x2/scale),int(y2/scale)

                db_writer.writerow({
                    "frame_path":str(frame_path),"folder":folder,"frame_name":frame_name,
                    "person_idx":pidx,"bbox_x1":x1,"bbox_y1":y1,"bbox_x2":x2,"bbox_y2":y2,
                    "yolo_conf":conf,"shirt_color":colors["shirt"],"pants_color":colors["pants"],
                    "shoes_color":colors["shoes"],"has_bib":has_bib,"bib_number":bib_number,
                    "body_emb":(",".join(f"{v:.6f}" for v in body_emb) if body_emb else ""),
                })
                written+=1; frame_written+=1; total_persons+=1

            total_body+=frame_body; total_bib+=frame_bib
            st_writer.writerow({
                "frame_path":str(frame_path),"folder":folder,"frame_name":frame_name,
                "persons_detected":len(res.boxes),"persons_written":frame_written,
                "persons_skipped":frame_skipped,"skip_reason":"|".join(skip_reasons),
                "body_emb_count":frame_body,"bib_detected":frame_bib,
                "shirt_colors":"|".join(shirt_list),"pants_colors":"|".join(pants_list),
            })

    elapsed = time.time()-t_start; body_pct=total_body/max(written,1)*100
    print(f"""
══════════════════════════════════════════
 Build Database — Summary
══════════════════════════════════════════
 Frames total     : {len(all_frames)}
 Frames skipped   : {skipped_frame}
 Persons written  : {written:,}
 Persons skipped  : {skipped_crop:,}  (แขน/ชิดขอบ/เบลอ)
 ├─ body_emb      : {total_body:,}  ({body_pct:.1f}%)
 └─ has_bib       : {total_bib:,}
 CONF threshold   : {CONF_THRESH}
 Min crop         : {MIN_CROP_WIDTH}×{MIN_CROP_HEIGHT}px
 Min aspect ratio : {MIN_ASPECT_RATIO} (h/w)
 Edge margin      : {BBOX_EDGE_MARGIN}px
 Min sharpness    : {MIN_SHARPNESS_BUILD}
 Time             : {elapsed:.0f}s  ({elapsed/60:.1f} min)
──────────────────────────────────────────
 Database         : {DB_CSV_PATH}
══════════════════════════════════════════""")

# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["extract","build","all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--input-dir", type=str, default=None)
    args = parser.parse_args()
    if args.step in ("extract","all"):
        print("="*50); print("STEP 1: Extract"); print("="*50)
        run_extract()
    if args.step in ("build","all"):
        print("\n"+"="*50); print("STEP 2: Build database"); print("="*50)
        run_build(limit=args.limit, input_dir=args.input_dir)

if __name__ == "__main__":
    main()