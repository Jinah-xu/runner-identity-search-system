"""
search.py
─────────────────
รับรูป query จาก thumbnails/ → หาคนเดียวกันใน folder อื่น
output ชื่อไฟล์: search_video_20260201_065945_runner_id_001.jpg

วิธีใช้:
  python search.py <query_image> [--threshold 0.45]

ตัวอย่าง:
  python search.py input/video_20260201_065945/thumbnails/runner_id_001.jpg
  python search.py input/video_20260201_065945/thumbnails/runner_id_001.jpg --threshold 0.55
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─── Config ───────────────────────────────────────────────────────────────────

DB_CSV_PATH  = Path("database.csv")
RESULT_DIR   = Path("reports/search_results")
SEG_MODEL    = "yolov8n-seg.pt"
REID_MODEL   = "osnet_x0_25"
THUMBNAIL_W  = 180
THUMBNAIL_H  = 240

# ─── Font ─────────────────────────────────────────────────────────────────────

def get_font(size: int, bold: bool = False):
    for p in ["/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
              else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()

# ─── Cosine similarity ────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))

# ─── Database loader ──────────────────────────────────────────────────────────

def load_database(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            face_str = row.get("face_emb", "").strip()
            body_str = row.get("body_emb", "").strip()
            row["_face_emb"] = np.array([float(x) for x in face_str.split(",")]) if face_str else None
            row["_body_emb"] = np.array([float(x) for x in body_str.split(",")]) if body_str else None
            rows.append(row)
    return rows

# ─── Background removal ───────────────────────────────────────────────────────

def remove_background(img_bgr: np.ndarray, seg_model):
    results = seg_model(img_bgr, conf=0.35, classes=[0], verbose=False)
    res     = results[0]

    if res.masks is None or len(res.masks) == 0:
        return img_bgr, img_bgr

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
        return img_bgr, img_bgr

    bg          = np.full_like(crop_orig, 128)
    mask_3ch    = np.stack([mask_crop] * 3, axis=-1)
    crop_masked = np.where(mask_3ch, crop_orig, bg)

    return crop_orig, crop_masked

# ─── Extract query embedding ──────────────────────────────────────────────────

def extract_query_emb(img_path: Path, seg_model, reid_model, face_app):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"[ERROR] อ่านรูปไม่ได้: {img_path}")
        sys.exit(1)

    print("  Removing background...", end=" ", flush=True)
    crop_orig, crop_masked = remove_background(img_bgr, seg_model)
    print("done")

    face_emb = None
    if face_app:
        try:
            faces = face_app.get(crop_orig)
            if faces:
                best = max(faces, key=lambda f: f.det_score)
                if best.det_score > 0.5:
                    face_emb = best.normed_embedding
                    print(f"  Face detected (score={best.det_score:.2f})")
        except Exception:
            pass

    body_emb = None
    if reid_model:
        try:
            import torch
            import torchvision.transforms as T
            transform = T.Compose([
                T.Resize((256, 128)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            pil    = Image.fromarray(cv2.cvtColor(crop_masked, cv2.COLOR_BGR2RGB))
            tensor = transform(pil).unsqueeze(0)
            with torch.no_grad():
                body_emb = reid_model(tensor)[0].cpu().numpy()
            print(f"  Body embedding extracted (dim={body_emb.shape[0]})")
        except Exception as e:
            print(f"  [WARN] body_emb: {e}")

    return face_emb, body_emb

# ─── Combined similarity ──────────────────────────────────────────────────────

def compute_similarity(face_q, body_q, row: dict) -> float:
    """
    รวม face + body similarity
    ถ้ามีทั้งคู่ → weighted average (face 60%, body 40%)
    ถ้ามีแค่อย่างเดียว → ใช้อย่างนั้น
    """
    sims = []
    weights = []

    if face_q is not None and row["_face_emb"] is not None:
        sims.append(cosine_sim(face_q, row["_face_emb"]))
        weights.append(0.6)

    if body_q is not None and row["_body_emb"] is not None:
        sims.append(cosine_sim(body_q, row["_body_emb"]))
        weights.append(0.4)

    if not sims:
        return 0.0

    total_w = sum(weights)
    return sum(s * w for s, w in zip(sims, weights)) / total_w

# ─── Result image builder ─────────────────────────────────────────────────────

def build_result_image(query_path: Path, matches: list[dict], out_path: Path):
    COLS    = 5
    PAD     = 12
    LABEL_H = 52
    TOP_H   = THUMBNAIL_H + LABEL_H

    n       = len(matches)
    rows_m  = max(1, (n + COLS - 1) // COLS)

    # header section: query image + title
    HEADER_H    = 30
    QUERY_SEC_H = THUMBNAIL_H + LABEL_H + PAD

    canvas_w = (THUMBNAIL_W + PAD) * COLS + PAD
    canvas_h = PAD + HEADER_H + QUERY_SEC_H + PAD + HEADER_H + rows_m * (TOP_H + PAD) + PAD

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 28))
    draw   = ImageDraw.Draw(canvas)
    f_sm   = get_font(12)
    f_md   = get_font(14, bold=True)
    f_lg   = get_font(16, bold=True)

    cy = PAD

    # ── query section ─────────────────────────────────────────────────────────
    draw.text((PAD, cy), "Query", font=f_lg, fill=(200, 200, 210))
    cy += HEADER_H

    q_img = Image.open(query_path).convert("RGB")
    q_img.thumbnail((THUMBNAIL_W, THUMBNAIL_H))
    canvas.paste(q_img, (PAD, cy))

    ly = cy + THUMBNAIL_H + 3
    folder    = query_path.parent.parent.name
    runner_id = query_path.stem
    draw.text((PAD, ly),      runner_id,        font=f_md, fill=(200, 200, 210))
    draw.text((PAD, ly + 18), folder[:28],       font=f_sm, fill=(120, 120, 140))

    cy += QUERY_SEC_H + PAD

    # ── matches section ───────────────────────────────────────────────────────
    draw.text((PAD, cy),
              f"Matches ({n} found)", font=f_lg, fill=(200, 200, 210))
    cy += HEADER_H

    for idx, m in enumerate(matches):
        col = idx % COLS
        row = idx // COLS
        x   = PAD + col * (THUMBNAIL_W + PAD)
        y   = cy + row * (TOP_H + PAD)
        sim = m["similarity"]

        border = (80, 200, 120) if sim >= 0.75 else \
                 (240, 180, 50) if sim >= 0.55 else \
                 (160, 80,  80)

        try:
            m_img = Image.open(m["filepath"]).convert("RGB")
            m_img.thumbnail((THUMBNAIL_W - 4, THUMBNAIL_H - 4))
            thumb = Image.new("RGB", (THUMBNAIL_W, THUMBNAIL_H), border)
            off   = ((THUMBNAIL_W - m_img.width) // 2,
                     (THUMBNAIL_H - m_img.height) // 2)
            thumb.paste(m_img, off)
            canvas.paste(thumb, (x, y))
        except Exception:
            draw.rectangle([x, y, x + THUMBNAIL_W, y + THUMBNAIL_H],
                           fill=(40, 40, 55))

        ly = y + THUMBNAIL_H + 3
        draw.text((x, ly),      f"{sim:.0%}  {m['runner_id']}",
                  font=f_md, fill=border)
        draw.text((x, ly + 18), m["folder"][:24],
                  font=f_sm, fill=(110, 110, 130))
        draw.text((x, ly + 32), f"shirt:{m.get('shirt_color','')}",
                  font=f_sm, fill=(90, 90, 110))

    canvas.save(out_path, quality=92)

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Search runner across folders")
    parser.add_argument("query", type=str, help="path to query thumbnail")
    parser.add_argument("--threshold", type=float, default=0.45,
                        help="minimum similarity (default 0.45)")
    args = parser.parse_args()

    query_path = Path(args.query)
    if not query_path.exists():
        print(f"[ERROR] ไม่พบรูป: {query_path}")
        sys.exit(1)

    if not DB_CSV_PATH.exists():
        print(f"[ERROR] ไม่พบ {DB_CSV_PATH} — รัน build_database.py ก่อน")
        sys.exit(1)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ── โหลด models ──────────────────────────────────────────────────────────
    print("Loading models...")
    from ultralytics import YOLO
    seg_model = YOLO(SEG_MODEL)

    face_app = None
    try:
        from insightface.app import FaceAnalysis
        face_app = FaceAnalysis(name="buffalo_l",
                                providers=["CPUExecutionProvider"])
        face_app.prepare(ctx_id=0, det_size=(640, 640))
    except Exception:
        pass

    reid_model = None
    try:
        import torchreid
        reid_model = torchreid.models.build_model(
            name=REID_MODEL, num_classes=1000, pretrained=True)
        reid_model.eval()
    except Exception as e:
        print(f"[WARN] Re-ID: {e}")

    # ── extract query ─────────────────────────────────────────────────────────
    query_folder = query_path.parent.parent.name   # video_20260201_065945
    runner_id    = query_path.stem                  # runner_id_001

    print(f"\nQuery  : {query_folder}/{runner_id}")
    face_q, body_q = extract_query_emb(query_path, seg_model, reid_model, face_app)

    if face_q is None and body_q is None:
        print("[ERROR] ไม่สามารถ extract embedding ได้")
        sys.exit(1)

    # ── โหลด database ────────────────────────────────────────────────────────
    print(f"\nLoading database ({DB_CSV_PATH}) ...")
    db = load_database(DB_CSV_PATH)

    # กรองเฉพาะ folder อื่น (ไม่เอา folder เดียวกับ query)
    db_other = [r for r in db if r["folder"] != query_folder]
    print(f"Database: {len(db)} total, {len(db_other)} from other folders\n")

    # ── compute similarity ────────────────────────────────────────────────────
    for row in db_other:
        row["similarity"] = compute_similarity(face_q, body_q, row)

    # sort + filter threshold
    results = sorted(db_other, key=lambda x: x["similarity"], reverse=True)
    results = [r for r in results if r["similarity"] >= args.threshold]

    print(f"Found {len(results)} match(es) with similarity >= {args.threshold}\n")

    # ── terminal output ───────────────────────────────────────────────────────
    print(f"{'Rank':<5} {'Sim':>6}  {'Runner ID':<16} {'Shirt':<8} {'Folder'}")
    print("─" * 72)
    for i, m in enumerate(results, 1):
        print(f"{i:<5} {m['similarity']:>6.4f}  {m['runner_id']:<16} "
              f"{m.get('shirt_color',''):<8} {m['folder']}")

    if not results:
        print("(ไม่พบ match ที่เกิน threshold — ลองลด --threshold)")
        return

    # ── output image ──────────────────────────────────────────────────────────
    # ชื่อไฟล์: search_video_20260201_065945_runner_id_001.jpg
    out_name = f"search_{query_folder}_{runner_id}.jpg"
    out_path = RESULT_DIR / out_name

    build_result_image(query_path, results, out_path)
    print(f"\n✓ Result → {out_path}")
    print(f"  open '{out_path}'")


if __name__ == "__main__":
    main()