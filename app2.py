"""
app.py — Runner Search
──────────────────────
Upload รูปคนเดียวจากที่ไหนก็ได้ → ค้นหาใน database → แสดงรูปหมู่ขนาดเล็กพร้อม highlight

วิธีใช้:
  pip install flask pillow-heif
  python app.py  →  http://localhost:5000
"""

import base64
import csv
import io
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from PIL import Image, ImageDraw, ImageFont

# ─── Config ───────────────────────────────────────────────────────────────────

OUTPUT_DIR   = Path("output")
DB_CSV_PATH  = OUTPUT_DIR / "database.csv"   # ← อยู่ใน output/
REID_MODEL   = "osnet_x0_25"

# Absolute minimum similarity ก่อนเข้า z-score filter
# ลด threshold เพื่อไม่ให้ตัดคนที่ match ออกก่อน z-score จะคำนวณ
MIN_FACE_SIM = 0.15
MIN_BODY_SIM = 0.55

app     = Flask(__name__)
_models = {}

# ─── Model loader ─────────────────────────────────────────────────────────────

def get_models():
    if _models:
        return _models
    print("Loading models...", flush=True)
    try:
        from insightface.app import FaceAnalysis
        fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=0, det_size=(640, 640))
        _models["face"] = fa
        print("  InsightFace OK")
    except Exception as e:
        print(f"  InsightFace WARN: {e}")
    try:
        import torchreid
        rm = torchreid.models.build_model(
            name=REID_MODEL, num_classes=1000, pretrained=True)
        rm.eval()
        _models["reid"] = rm
        print("  OSNet OK")
    except Exception as e:
        print(f"  OSNet WARN: {e}")
    print("Models ready.", flush=True)
    return _models

# ─── Image decode ─────────────────────────────────────────────────────────────

def decode_image(file_bytes: bytes, filename: str = "", content_type: str = "") -> np.ndarray | None:
    ext      = Path(filename).suffix.lower()
    is_heic  = ext in (".heic", ".heif") or "heic" in content_type.lower()

    if is_heic:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[WARN] HEIC decode: {e}")

    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img

    try:
        pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None

# ─── Database ─────────────────────────────────────────────────────────────────

def load_database():
    # ลอง output/database.csv ก่อน แล้วค่อย database.csv
    paths = [DB_CSV_PATH, Path("database.csv")]
    db_path = next((p for p in paths if p.exists()), None)
    if db_path is None:
        return []
    rows = []
    with open(db_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fs = row.get("face_emb", "").strip()
            bs = row.get("body_emb", "").strip()
            row["_face"] = np.array([float(x) for x in fs.split(",")]) if fs else None
            row["_body"] = np.array([float(x) for x in bs.split(",")]) if bs else None
            rows.append(row)
    return rows

# ─── Similarity ───────────────────────────────────────────────────────────────

def bgr_to_color(bgr) -> str:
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
    return ""


def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


def compute_similarity(face_q, body_q, row, shirt_q=""):
    """
    Adaptive combine:
    - มี face ทั้งคู่ → face 70% + body 30%
    - มีแค่ face → face อย่างเดียว
    - มีแค่ body → body อย่างเดียว
    + shirt color bonus/penalty
    """
    has_fq = face_q is not None
    has_fd = row["_face"] is not None
    has_bq = body_q is not None
    has_bd = row["_body"] is not None

    if has_fq and has_fd and has_bq and has_bd:
        f_sim = cosine_sim(face_q, row["_face"])
        b_sim = cosine_sim(body_q, row["_body"])
        sim   = 0.7 * f_sim + 0.3 * b_sim
        mode  = "combined"
    elif has_fq and has_fd:
        sim  = cosine_sim(face_q, row["_face"])
        mode = "face"
    elif has_bq and has_bd:
        sim  = cosine_sim(body_q, row["_body"])
        mode = "body"
    else:
        return 0.0, "none"

    # shirt bonus/penalty
    if shirt_q and row.get("shirt_color"):
        sim = sim * 1.15 if shirt_q == row["shirt_color"] else sim * 0.80

    return min(sim, 1.0), mode

# ─── Extract embedding จาก query ─────────────────────────────────────────────

def analyze_shirt_color(img_bgr: np.ndarray) -> str:
    h, w = img_bgr.shape[:2]
    best_px, best_n = np.empty((0, 3), dtype=np.uint8), 0
    step = 0.05
    y = 0.20
    while y + step <= 0.48 + 1e-6:
        r  = img_bgr[int(h*y):int(h*(y+step)), int(w*0.2):int(w*0.8)]
        px = r.reshape(-1, 3)
        if len(px) > 0:
            hsv = cv2.cvtColor(px.reshape(-1,1,3), cv2.COLOR_BGR2HSV).reshape(-1,3)
            px  = px[hsv[:,2] < 160]
        if len(px) > best_n and len(px) >= 30:
            best_n, best_px = len(px), px
        y += step
    return bgr_to_color(np.median(best_px, axis=0)) if len(best_px) >= 30 else ""


def extract_embeddings(img_bgr, models):
    face_emb = None
    if "face" in models:
        try:
            faces = models["face"].get(img_bgr)
            if faces:
                best = max(faces, key=lambda f: f.det_score)
                if best.det_score > 0.4:
                    face_emb = best.normed_embedding
        except Exception:
            pass

    body_emb = None
    if "reid" in models:
        try:
            import torch
            import torchvision.transforms as T
            from PIL import Image as PILImage
            transform = T.Compose([
                T.Resize((256, 128)), T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
            pil    = PILImage.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            tensor = transform(pil).unsqueeze(0)
            with torch.no_grad():
                body_emb = models["reid"](tensor)[0].cpu().numpy()
        except Exception:
            pass

    return face_emb, body_emb

# ─── Draw highlight (thumbnail size) ─────────────────────────────────────────

def get_font(size=14):
    for p in ["/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def draw_highlight(frame_path: str, persons: list, thumb_w: int = 480) -> str:
    """
    วาด bounding box บน full_shot แล้ว resize เป็น thumbnail เล็กๆ
    thumb_w: ความกว้าง thumbnail (px) — เล็กลงเพื่อแสดงได้ครบในหน้าจอ
    """
    img_bgr = cv2.imread(frame_path)
    if img_bgr is None:
        fname = Path(frame_path).name
        found = list(OUTPUT_DIR.rglob(f"full_shots/{fname}"))
        if found:
            img_bgr = cv2.imread(str(found[0]))
    if img_bgr is None:
        return ""

    orig_h, orig_w = img_bgr.shape[:2]
    pil  = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    # scale เพื่อวาดกรอบ — วาดบน original size ก่อน แล้วค่อย resize
    draw = ImageDraw.Draw(pil)
    font = get_font(max(14, orig_w // 60))

    for p in persons:
        sim = p["similarity"]
        try:
            x1 = min(int(p.get("bbox_x1", 0)), orig_w - 1)
            y1 = min(int(p.get("bbox_y1", 0)), orig_h - 1)
            x2 = min(int(p.get("bbox_x2", 0)), orig_w)
            y2 = min(int(p.get("bbox_y2", 0)), orig_h)
        except (ValueError, TypeError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue

        color = (62,207,110) if sim >= 0.7 else (245,166,35) if sim >= 0.4 else (224,82,82)
        lw = max(3, orig_w // 200)
        for t in range(lw):
            draw.rectangle([x1-t, y1-t, x2+t, y2+t], outline=color)

        label = f"{sim:.0%}"
        shirt = p.get("shirt_color", "")
        bib   = p.get("bib_number", "")
        if shirt:              label += f" {shirt}"
        if bib and bib != "-": label += f" #{bib}"

        bb     = draw.textbbox((0,0), label, font=font)
        tw, th = bb[2]-bb[0]+8, bb[3]-bb[1]+4
        draw.rectangle([x1, max(0, y1-th-2), x1+tw, y1], fill=color)
        draw.text((x1+4, max(0, y1-th)), label, font=font, fill=(0,0,0))

    # resize เป็น thumbnail
    ratio = thumb_w / pil.width
    pil   = pil.resize((thumb_w, int(pil.height * ratio)), Image.LANCZOS)

    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()

# ─── HTML ─────────────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Runner Search</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0d0f14;--surface:#161921;--card:#1e2130;--border:#2a2f3f;
  --accent:#4f8ef7;--green:#3ecf6e;--amber:#f5a623;--red:#e05252;
  --text:#e8eaf0;--muted:#7b82a0;--radius:12px;
}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",sans-serif;min-height:100vh}
header{padding:16px 24px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:12px}
.logo{width:30px;height:30px;background:var(--accent);border-radius:8px;display:flex;align-items:center;justify-content:center}
header h1{font-size:16px;font-weight:600}
header span{font-size:12px;color:var(--muted);margin-left:4px}
.layout{display:grid;grid-template-columns:280px 1fr;min-height:calc(100vh - 57px)}
.sidebar{border-right:1px solid var(--border);padding:16px;display:flex;flex-direction:column;gap:12px;overflow-y:auto}
.drop-zone{border:2px dashed var(--border);border-radius:var(--radius);padding:20px 12px;text-align:center;cursor:pointer;transition:all .2s;position:relative}
.drop-zone:hover,.drop-zone.drag-over{border-color:var(--accent);background:rgba(79,142,247,.05)}
.drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer}
.drop-zone .icon{font-size:26px;margin-bottom:5px;opacity:.5}
.drop-zone p{font-size:11px;color:var(--muted);line-height:1.6}
#preview-wrap{display:none;border-radius:var(--radius);overflow:hidden;border:1px solid var(--border);position:relative;min-height:50px;background:var(--surface)}
#preview-img{width:100%;display:block;max-height:200px;object-fit:contain}
.preview-ph{padding:12px;text-align:center;font-size:11px;color:var(--muted)}
.clear-btn{position:absolute;top:5px;right:5px;background:rgba(0,0,0,.7);border:none;color:#fff;cursor:pointer;border-radius:50%;width:22px;height:22px;font-size:12px;display:flex;align-items:center;justify-content:center;z-index:1}
.z-row{display:flex;align-items:center;gap:8px}
.z-row label{font-size:11px;color:var(--muted);flex-shrink:0;min-width:85px}
.z-row input[type=range]{flex:1;accent-color:var(--accent)}
.z-row span{font-size:12px;font-weight:600;min-width:26px;text-align:right}
.z-hint{font-size:10px;color:var(--muted);margin-top:-6px}
.filter-box{background:var(--surface);border-radius:var(--radius);padding:10px 12px}
.filter-title{font-size:10px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:7px}
.filter-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px}
.fi label{display:block;font-size:10px;color:var(--muted);margin-bottom:2px}
.fi select{width:100%;background:var(--card);border:1px solid var(--border);color:var(--text);border-radius:5px;padding:3px 6px;font-size:10px;cursor:pointer}
.search-btn{width:100%;padding:9px;background:var(--accent);border:none;border-radius:var(--radius);color:#fff;font-size:13px;font-weight:600;cursor:pointer;transition:opacity .2s,transform .1s}
.search-btn:hover{opacity:.9}
.search-btn:active{transform:scale(.98)}
.search-btn:disabled{opacity:.4;cursor:not-allowed}
.stats-box{background:var(--surface);border-radius:var(--radius);padding:10px 12px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px;font-size:10px}
.stat-label{color:var(--muted);margin-bottom:1px}
.stat-val{font-size:14px;font-weight:700}
.info-box{font-size:10px;color:var(--muted);background:var(--surface);border-radius:8px;padding:7px 10px;line-height:1.8;display:none}
.main{padding:16px;overflow-y:auto}
.results-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.results-header h2{font-size:14px;font-weight:600}
.badge{background:var(--accent);color:#fff;font-size:10px;padding:2px 8px;border-radius:99px;font-weight:600}

/* ── Grid layout สำหรับแสดงรูปเล็กๆ ── */
.results-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.frame-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden;transition:border-color .2s,transform .15s;cursor:pointer}
.frame-card:hover{border-color:var(--accent);transform:translateY(-2px)}
.frame-card.high{border-color:var(--green)}
.frame-card.mid{border-color:var(--amber)}
.frame-img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover}
.frame-info{padding:8px 10px}
.frame-sim{font-size:16px;font-weight:700;line-height:1}
.frame-card.high .frame-sim{color:var(--green)}
.frame-card.mid  .frame-sim{color:var(--amber)}
.frame-card.low  .frame-sim{color:var(--muted)}
.frame-name{font-size:11px;color:var(--muted);margin-top:2px}
.persons-detail{padding:0 10px 8px;display:flex;flex-direction:column;gap:4px}
.person-row{background:var(--surface);border-radius:6px;padding:5px 8px;display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.person-sim{font-size:12px;font-weight:700;min-width:38px}
.person-sim.high{color:var(--green)}
.person-sim.mid{color:var(--amber)}
.person-sim.low{color:var(--muted)}
.pills{display:flex;flex-wrap:wrap;gap:3px}
.pill{font-size:9px;padding:1px 6px;border-radius:99px;background:var(--card);color:var(--muted)}

.empty-state{text-align:center;padding:50px 20px;color:var(--muted)}
.empty-state .icon{font-size:40px;margin-bottom:10px;opacity:.3}
.empty-state p{font-size:13px;line-height:1.7}
.spinner{display:inline-block;width:13px;height:13px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:5px}
@keyframes spin{to{transform:rotate(360deg)}}
.err{background:rgba(224,82,82,.1);border:1px solid var(--red);color:var(--red);border-radius:var(--radius);padding:10px 12px;font-size:12px}

/* ── Modal zoom ── */
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:100;align-items:center;justify-content:center;padding:20px}
#modal.open{display:flex}
#modal img{max-width:96vw;max-height:92vh;object-fit:contain;border-radius:8px}
#modal .close{position:absolute;top:14px;right:18px;background:none;border:none;color:#fff;font-size:24px;cursor:pointer;opacity:.7}
#modal .close:hover{opacity:1}
</style>
</head>
<body>
<header>
  <div class="logo">🏃</div>
  <h1>Runner Search</h1>
  <span>find person in race shots</span>
</header>
<div class="layout">
  <div class="sidebar">
    <div id="drop-zone" class="drop-zone"
         ondragover="event.preventDefault();this.classList.add('drag-over')"
         ondragleave="this.classList.remove('drag-over')"
         ondrop="handleDrop(event)">
      <input type="file" id="file-input" accept="image/*,.heic,.heif" onchange="handleFile(this.files[0])">
      <div class="icon">📷</div>
      <p><strong>Drop query image here</strong><br>jpg · png · heic — รูปจากที่ไหนก็ได้</p>
    </div>
    <div id="preview-wrap">
      <button class="clear-btn" onclick="clearImage()">✕</button>
      <img id="preview-img" src="" alt="" style="display:none">
      <div id="preview-ph" class="preview-ph" style="display:none"></div>
    </div>

    <div class="z-row">
      <label>Sensitivity (z)</label>
      <input type="range" id="z-thresh" min="0.5" max="4.0" step="0.5" value="2.0"
             oninput="document.getElementById('z-val').textContent=parseFloat(this.value).toFixed(1)">
      <span id="z-val">2.0</span>
    </div>
    <div class="z-hint">ต่ำ = ได้เยอะ · สูง = เข้มงวด</div>

    <div class="filter-box">
      <div class="filter-title">Attribute filters</div>
      <div class="filter-grid">
        <div class="fi"><label>Shirt</label>
          <select id="f-shirt"><option value="">Any</option><option>black</option><option>white</option><option>gray</option><option>red</option><option>blue</option><option>green</option><option>yellow</option><option>orange</option></select></div>
        <div class="fi"><label>Pants</label>
          <select id="f-pants"><option value="">Any</option><option>black</option><option>white</option><option>gray</option><option>red</option><option>blue</option><option>green</option></select></div>
        <div class="fi"><label>Shoes</label>
          <select id="f-shoes"><option value="">Any</option><option>black</option><option>white</option><option>gray</option><option>red</option><option>blue</option><option>orange</option></select></div>
        <div class="fi"><label>Bib</label>
          <select id="f-bib"><option value="">Any</option><option value="yes">Yes</option><option value="no">No</option></select></div>
      </div>
    </div>

    <button class="search-btn" id="search-btn" onclick="doSearch()" disabled>Search</button>

    <div class="stats-box" id="stats" style="display:none">
      <div><div class="stat-label">DB size</div><div class="stat-val" id="s-db">—</div></div>
      <div><div class="stat-label">Shots found</div><div class="stat-val" id="s-found">—</div></div>
      <div><div class="stat-label">Time</div><div class="stat-val" id="s-time">—</div></div>
    </div>
    <div class="info-box" id="info-box"></div>
  </div>

  <div class="main">
    <div class="results-header">
      <h2>Matched shots</h2>
      <span class="badge" id="count-badge" style="display:none"></span>
    </div>
    <div class="results-grid" id="results-grid">
      <div class="empty-state" style="grid-column:1/-1">
        <div class="icon">🔍</div>
        <p>Upload a photo of a person<br>to search across all race shots<br><small style="opacity:.5">jpg · png · heic — any photo works</small></p>
      </div>
    </div>
  </div>
</div>

<div id="modal" onclick="closeModal()">
  <button class="close" onclick="closeModal()">✕</button>
  <img id="modal-img" src="" alt="">
</div>

<script>
let currentFile=null;

function handleDrop(e){
  e.preventDefault();e.currentTarget.classList.remove('drag-over');
  const f=e.dataTransfer.files[0];if(f)handleFile(f);
}

function handleFile(file){
  if(!file)return;
  currentFile=file;
  document.getElementById('drop-zone').style.display='none';
  document.getElementById('preview-wrap').style.display='block';
  document.getElementById('search-btn').disabled=false;
  const img=document.getElementById('preview-img');
  const ph=document.getElementById('preview-ph');
  const reader=new FileReader();
  reader.onload=ev=>{
    const test=new window.Image();
    test.onload=()=>{img.src=ev.target.result;img.style.display='block';ph.style.display='none'};
    test.onerror=()=>{img.style.display='none';ph.style.display='block';ph.textContent='📎 '+file.name};
    test.src=ev.target.result;
  };
  reader.readAsDataURL(file);
}

function clearImage(){
  currentFile=null;
  document.getElementById('drop-zone').style.display='block';
  document.getElementById('preview-wrap').style.display='none';
  document.getElementById('preview-img').src='';
  document.getElementById('search-btn').disabled=true;
  document.getElementById('results-grid').innerHTML='<div class="empty-state" style="grid-column:1/-1"><div class="icon">🔍</div><p>Upload a photo of a person</p></div>';
  document.getElementById('count-badge').style.display='none';
  document.getElementById('stats').style.display='none';
  document.getElementById('info-box').style.display='none';
}

async function doSearch(){
  if(!currentFile)return;
  const btn=document.getElementById('search-btn');
  btn.disabled=true;btn.innerHTML='<span class="spinner"></span>Searching...';
  const fd=new FormData();
  fd.append('image',currentFile);
  fd.append('filename',currentFile.name);
  fd.append('z_thresh',document.getElementById('z-thresh').value);
  fd.append('filter_shirt',document.getElementById('f-shirt').value);
  fd.append('filter_pants',document.getElementById('f-pants').value);
  fd.append('filter_shoes',document.getElementById('f-shoes').value);
  fd.append('filter_bib',document.getElementById('f-bib').value);
  try{
    const res=await fetch('/search',{method:'POST',body:fd});
    const data=await res.json();
    if(data.error){
      document.getElementById('results-grid').innerHTML=`<div class="err" style="grid-column:1/-1">⚠ ${data.error}</div>`;
      return;
    }
    renderResults(data);
    document.getElementById('s-db').textContent=data.db_size.toLocaleString();
    document.getElementById('s-found').textContent=data.results.length;
    document.getElementById('s-time').textContent=data.elapsed+'s';
    document.getElementById('stats').style.display='grid';
    const ib=document.getElementById('info-box');
    ib.style.display='block';
    ib.innerHTML=`Mode: ${data.mode} · cutoff: ${(data.cutoff*100).toFixed(1)}% (z=${document.getElementById('z-thresh').value})<br>mean: ${(data.score_mean*100).toFixed(1)}% · std: ${(data.score_std*100).toFixed(1)}%`;
  }catch(err){
    document.getElementById('results-grid').innerHTML=`<div class="err" style="grid-column:1/-1">⚠ ${err.message}</div>`;
  }finally{btn.disabled=false;btn.innerHTML='Search again'}
}

function renderResults(data){
  const grid=document.getElementById('results-grid');
  const badge=document.getElementById('count-badge');
  if(!data.results||data.results.length===0){
    grid.innerHTML='<div class="empty-state" style="grid-column:1/-1"><div class="icon">😕</div><p>No shots matched<br>Try lowering z-score or changing filters</p></div>';
    badge.style.display='none';return;
  }
  badge.textContent=data.results.length+' shots';badge.style.display='inline-block';

  grid.innerHTML=data.results.map(r=>{
    const sim=(r.best_sim*100).toFixed(1);
    const cls=r.best_sim>=(data.cutoff+data.score_std)?'high':r.best_sim>=data.cutoff?'mid':'low';
    const imgSrc=r.b64?`data:image/jpeg;base64,${r.b64}`:'';

    // แสดงข้อมูลของแต่ละคนที่ match — ตรงกับกรอบในรูป
    const personsHtml=r.persons.map(p=>{
      const ps=(p.similarity*100).toFixed(1);
      const pc=p.similarity>=0.7?'high':p.similarity>=0.4?'mid':'low';
      const pills=[
        p.shirt_color?`👕 ${p.shirt_color}`:'',
        p.pants_color?`🩳 ${p.pants_color}`:'',
        p.shoes_color?`👟 ${p.shoes_color}`:'',
        (p.bib_number&&p.bib_number!=='-')?`🔢 #${p.bib_number}`:(p.has_bib==='True'?'🔢 bib':''),
      ].filter(Boolean);
      return `<div class="person-row">
        <span class="person-sim ${pc}">${ps}%</span>
        <div class="pills">${pills.map(x=>`<span class="pill">${x}</span>`).join('')}</div>
      </div>`;
    }).join('');

    return `<div class="frame-card ${cls}">
      ${imgSrc?`<img class="frame-img" src="${imgSrc}" onclick="openModal('${imgSrc}')" alt="${r.frame_name}">`:''}
      <div class="frame-info">
        <div class="frame-sim">${sim}%</div>
        <div class="frame-name">${r.frame_name} · ${r.folder} · ${r.n_persons} matched</div>
      </div>
      <div class="persons-detail">${personsHtml}</div>
    </div>`;
  }).join('');
}

function openModal(src){document.getElementById('modal-img').src=src;document.getElementById('modal').classList.add('open')}
function closeModal(){document.getElementById('modal').classList.remove('open')}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeModal()})
</script>
</body>
</html>"""

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/search", methods=["POST"])
def search():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file         = request.files["image"]
    filename     = request.form.get("filename", file.filename or "")
    content_type = file.content_type or ""
    z_thresh     = float(request.form.get("z_thresh", 2.0))
    filter_shirt = request.form.get("filter_shirt", "").strip().lower()
    filter_pants = request.form.get("filter_pants", "").strip().lower()
    filter_shoes = request.form.get("filter_shoes", "").strip().lower()
    filter_bib   = request.form.get("filter_bib",   "").strip().lower()

    img_bytes = file.read()
    img_bgr   = decode_image(img_bytes, filename, content_type)
    if img_bgr is None:
        return jsonify({"error": "ไม่สามารถอ่านรูปได้ — ลองแปลงเป็น JPG ก่อน"}), 400

    db_path = DB_CSV_PATH if DB_CSV_PATH.exists() else Path("database.csv")
    if not db_path.exists():
        return jsonify({"error": "database.csv not found — run pipeline.py --step build ก่อน"}), 400

    models = get_models()
    t0     = time.time()

    face_q, body_q = extract_embeddings(img_bgr, models)
    shirt_q        = analyze_shirt_color(img_bgr)

    if face_q is None and body_q is None:
        return jsonify({"error": "ไม่พบคนในรูป — กรุณาใช้รูปที่เห็นตัวคนชัดเจน"}), 400

    db = load_database()
    if not db:
        return jsonify({"error": "database ว่างเปล่า — run pipeline.py --step build ก่อน"}), 400

    # compute similarity ทุก row
    face_sims, body_sims = [], []
    for row in db:
        sim, mode = compute_similarity(face_q, body_q, row, shirt_q=shirt_q)
        row["similarity"] = sim
        row["sim_mode"]   = mode
        if mode in ("face", "combined"):
            face_sims.append(sim)
        elif mode == "body":
            body_sims.append(sim)

    def z_cut(sims, z):
        if not sims: return 9999.0
        arr = np.array(sims)
        return float(arr.mean() + z * arr.std())

    face_cut = z_cut(face_sims, z_thresh)
    body_cut = z_cut(body_sims, z_thresh)

    mode_used   = "face+body" if (face_q is not None and body_q is not None) else ("face" if face_q is not None else "body")
    active_sims = face_sims if face_q is not None else body_sims
    score_mean  = float(np.mean(active_sims)) if active_sims else 0
    score_std   = float(np.std(active_sims))  if active_sims else 0
    cutoff      = face_cut if face_q is not None else body_cut

    print(f"[Search] mode={mode_used} z={z_thresh} cutoff={cutoff:.4f} "
          f"mean={score_mean:.4f} std={score_std:.4f} "
          f"face_rows={len(face_sims)} body_rows={len(body_sims)}")

    def attr_match(val, flt):
        if not flt or flt == "any": return True
        return val.lower() == flt

    # filter: z-score + attribute filters
    # ไม่ใช้ MIN_FACE_SIM/MIN_BODY_SIM pre-filter แล้ว เพราะทำให้ตัดคนที่ควร match ออก
    filtered = [r for r in db if
        r["sim_mode"] not in ("none",) and
        (
            (r["sim_mode"] in ("face","combined") and r["similarity"] >= face_cut) or
            (r["sim_mode"] == "body" and r["similarity"] >= body_cut)
        ) and
        attr_match(r.get("shirt_color",""), filter_shirt) and
        attr_match(r.get("pants_color",""), filter_pants) and
        attr_match(r.get("shoes_color",""), filter_shoes) and
        (not filter_bib or (filter_bib=="yes")==(r.get("has_bib","False")=="True"))
    ]

    print(f"[Search] filtered={len(filtered)} from {len(db)} rows")

    # group by frame_path
    frame_groups = defaultdict(list)
    for r in filtered:
        frame_groups[r["frame_path"]].append(r)

    sorted_frames = sorted(
        frame_groups.items(),
        key=lambda x: max(r["similarity"] for r in x[1]),
        reverse=True
    )

    elapsed = round(time.time() - t0, 2)

    out = []
    for frame_path, persons in sorted_frames:
        best_sim = max(r["similarity"] for r in persons)
        best_p   = max(persons, key=lambda r: r["similarity"])

        # thumbnail ขนาด 480px กว้าง — แสดงได้หลายรูปในหน้าจอ
        b64 = draw_highlight(frame_path, persons, thumb_w=480)

        persons_info = sorted([{
            "person_idx":  r.get("person_idx", ""),
            "similarity":  round(r["similarity"], 4),
            "shirt_color": r.get("shirt_color", ""),
            "pants_color": r.get("pants_color", ""),
            "shoes_color": r.get("shoes_color", ""),
            "has_bib":     r.get("has_bib", ""),
            "bib_number":  r.get("bib_number", "-"),
        } for r in persons], key=lambda x: x["similarity"], reverse=True)

        out.append({
            "frame_path":  frame_path,
            "frame_name":  best_p.get("frame_name", Path(frame_path).stem),
            "folder":      best_p.get("folder", ""),
            "best_sim":    round(best_sim, 4),
            "n_persons":   len(persons),
            "persons":     persons_info,
            "b64":         b64,
        })

    return jsonify({
        "results":    out,
        "db_size":    len(db),
        "elapsed":    elapsed,
        "mode":       mode_used,
        "cutoff":     round(cutoff, 4),
        "score_mean": round(score_mean, 4),
        "score_std":  round(score_std, 4),
    })


if __name__ == "__main__":
    print("Runner Search")
    print("=" * 40)
    db_path = DB_CSV_PATH if DB_CSV_PATH.exists() else Path("database.csv")
    if db_path.exists():
        with open(db_path) as f:
            n = sum(1 for _ in csv.DictReader(f))
        print(f"Database : {n:,} persons  ({db_path})")
    else:
        print(f"[WARN] database.csv not found — run pipeline.py --step build")
    print("URL      : http://localhost:5001")
    print("=" * 40)
    get_models()
    app.run(host="0.0.0.0", port=5001, debug=False)