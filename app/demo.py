"""Clean Modern Single-Canvas Before/After XAI Scanner UI (Updated).

Run:
  python app\demo.py
  python app\demo.py --ckpt runs\convnext_tiny\best.pt --port 7860
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance

from medplant.inference import explain_pil, load_for_inference, predict_pil
from medplant.pipeline import TwoStagePipeline, draw_detections
from medplant.utils import load_species_file
from medplant.xai import CAM_METHODS

try:
    from medplant.data.transforms import build_transforms
except Exception:
    build_transforms = None

# ── CLI Args & Model Selection ────────────────────────────────────────
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--ckpt", default=None)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
parser.add_argument("--share", action="store_true")
ARGS, _ = parser.parse_known_args()

CANDIDATE_CKPTS = [
    ARGS.ckpt,
    os.environ.get("MEDPLANT_CKPT"),
    "runs/deit_small/best.pt",
    "runs/convnext_tiny/best.pt",
    "runs/swin_tiny/best.pt",
    "runs/resnet50/best.pt",
    "runs/vim_lite_tiny/best.pt",
    "runs/mambavision_t/best.pt",
]
CKPT = next((p for p in CANDIDATE_CKPTS if p and os.path.exists(p)), "runs/deit_small/best.pt")

model, class_names, cfg = load_for_inference(CKPT)
SIZE = cfg["data"]["img_size"]
species, _ = load_species_file(cfg["data"]["species_file"])
INFO = {s["name"]: s for s in species}

NOTE = (
    "Identification aid only — not medical advice. "
    "Several Himalayan medicinal species are threatened: do not harvest wild plants."
)

sample_paths = []
img_root = Path("data/images")
if img_root.exists():
    for p in sorted(img_root.rglob("*.jpg"))[:4]:
        sample_paths.append(str(p))
EXAMPLES = [[p] for p in sample_paths] if sample_paths else None

# ── Lazy Ensemble Loader (4-Model) ────────────────────────────────────
ENSEMBLE_CKPTS = {
    "resnet50": "runs/resnet50/best.pt",
    "convnext_tiny": "runs/convnext_tiny/best.pt",
    "swin_tiny": "runs/swin_tiny/best.pt",
    "deit_small": "runs/deit_small/best.pt",
}
_ENSEMBLE_MODELS = None


def get_ensemble_models():
    global _ENSEMBLE_MODELS
    if _ENSEMBLE_MODELS is not None:
        return _ENSEMBLE_MODELS
    loaded = []
    for name, path in ENSEMBLE_CKPTS.items():
        if os.path.exists(path):
            m, cn, _ = load_for_inference(path)
            m.eval()
            loaded.append((name, m))
    _ENSEMBLE_MODELS = loaded if loaded else [("single", model)]
    return _ENSEMBLE_MODELS


def ensemble_predict_and_explain(img, method):
    models_list = get_ensemble_models()
    dev = next(models_list[0][1].parameters()).device

    # 1. Averaged softmax across models
    if build_transforms is not None:
        tf = build_transforms(SIZE, train=False)
        x = tf(img).unsqueeze(0).to(dev)
        probs_list = []
        with torch.no_grad():
            for _, m in models_list:
                probs_list.append(F.softmax(m(x), dim=1)[0].cpu().numpy())
        avg_probs = np.mean(probs_list, axis=0)
        top_idx = np.argsort(avg_probs)[::-1][:5]
        preds = [(class_names[int(i)], float(avg_probs[i])) for i in top_idx]
        cls = int(top_idx[0])
    else:
        preds = predict_pil(models_list[0][1], class_names, img, SIZE)
        cls = class_names.index(preds[0][0])

    # 2. Averaged CAM across models
    cams, rgb = [], None
    for _, m in models_list:
        r, cam, _ = explain_pil(m, img, SIZE, method)
        if rgb is None:
            rgb = r
        c = np.asarray(cam, dtype=np.float32)
        if c.ndim == 3:
            c = c.mean(0)
        c = (c - c.min()) / (c.max() - c.min() + 1e-8)
        cams.append(c)

    avg_cam = np.mean(cams, axis=0)
    return preds, rgb, avg_cam, cls


# ── Helpers ───────────────────────────────────────────────────────────
def _to_b64(img: Image.Image, fmt="JPEG", quality=90, max_side=640) -> str:
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _prepare_pair(rgb: np.ndarray, cam: np.ndarray, method: str):
    h, w = rgb.shape[:2]
    c = np.asarray(cam, dtype=np.float32)
    if c.ndim == 3:
        c = c.mean(0)
    c = (c - c.min()) / (c.max() - c.min() + 1e-8)

    py, px = np.unravel_index(np.argmax(c), c.shape)
    peak_x = int(px / max(1, c.shape[1] - 1) * w)
    peak_y = int(py / max(1, c.shape[0] - 1) * h)

    # ── BEFORE IMAGE ──
    base = Image.fromarray(rgb).convert("RGB")
    base = ImageEnhance.Contrast(base).enhance(1.05)
    before = base.convert("RGBA")
    ov_b = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    db = ImageDraw.Draw(ov_b)

    step = max(26, w // 13)
    for x in range(0, w, step):
        db.line([(x, 0), (x, h)], fill=(148, 163, 184, 32), width=1)
    for y in range(0, h, step):
        db.line([(0, y), (w, y)], fill=(148, 163, 184, 32), width=1)

    L = int(min(w, h) * 0.10)
    col = (148, 163, 184, 200)
    db.line([(10, 10 + L), (10, 10), (10 + L, 10)], fill=col, width=2)
    db.line([(w - 10 - L, 10), (w - 10, 10), (w - 10, 10 + L)], fill=col, width=2)
    db.line([(10, h - 10 - L), (10, h - 10), (10 + L, h - 10)], fill=col, width=2)
    db.line([(w - 10 - L, h - 10), (w - 10, h - 10), (w - 10, h - 10 - L)], fill=col, width=2)

    before_img = Image.alpha_composite(before, ov_b).convert("RGB")

    # ── AFTER IMAGE (Heatmap + Grid + Contours + Reticle) ──
    cmap = plt.get_cmap("turbo")
    c_img = Image.fromarray((c * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    c_hi = np.asarray(c_img, dtype=np.float32) / 255.0
    colored = (cmap(c_hi)[..., :3] * 255).astype(np.uint8)

    dark_base = (rgb.astype(np.float32) * 0.32).astype(np.uint8)
    alpha = np.clip(c_hi * 1.12, 0, 1)[..., None]
    heat_np = (dark_base * (1 - alpha) + colored * alpha).astype(np.uint8)

    after = Image.fromarray(heat_np).convert("RGBA")
    ov_a = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    da = ImageDraw.Draw(ov_a)

    for x in range(0, w, step):
        da.line([(x, 0), (x, h)], fill=(255, 255, 255, 26), width=1)
    for y in range(0, h, step):
        da.line([(0, y), (w, y)], fill=(255, 255, 255, 26), width=1)

    try:
        cs = plt.contour(c_hi, levels=[0.45, 0.70])
        if hasattr(cs, "allsegs") and cs.allsegs:
            for segs in cs.allsegs:
                for seg in segs:
                    if len(seg) > 2:
                        poly = [(float(vx), float(vy)) for vx, vy in seg]
                        da.line(poly + [poly[0]], fill=(255, 255, 255, 165), width=2)
        elif hasattr(cs, "collections"):
            for coll in cs.collections:
                for path in coll.get_paths():
                    verts = path.vertices
                    if len(verts) > 2:
                        poly = [(float(vx), float(vy)) for vx, vy in verts]
                        da.line(poly + [poly[0]], fill=(255, 255, 255, 165), width=2)
        plt.close()
    except Exception:
        try:
            plt.close()
        except Exception:
            pass

    r = 22
    da.ellipse([(peak_x - r, peak_y - r), (peak_x + r, peak_y + r)], outline=(255, 255, 255, 240), width=2)
    da.line([(peak_x - r - 10, peak_y), (peak_x - 8, peak_y)], fill=(255, 255, 255, 240), width=2)
    da.line([(peak_x + 8, peak_y), (peak_x + r + 10, peak_y)], fill=(255, 255, 255, 240), width=2)
    da.line([(peak_x, peak_y - r - 10), (peak_x, peak_y - 8)], fill=(255, 255, 255, 240), width=2)
    da.line([(peak_x, peak_y + 8), (peak_x, peak_y + r + 10)], fill=(255, 255, 255, 240), width=2)

    after_img = Image.alpha_composite(after, ov_a).convert("RGB")

    hot_pct = float((c_hi > 0.65).mean() * 100.0)
    flat = np.sort(c_hi.flatten())[::-1]
    top20_energy = float(flat[: max(1, len(flat) // 5)].sum() / (flat.sum() + 1e-8) * 100.0)

    return before_img, after_img, {
        "peak_x": peak_x / max(1, w) * 100.0,
        "peak_y": peak_y / max(1, h) * 100.0,
        "hot_pct": hot_pct,
        "top20_energy": top20_energy,
    }


def _build_legend_strip(cam: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(6, 0.55), dpi=140)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, aspect="auto", cmap="turbo")
    ax.set_xticks([0, 64, 128, 192, 255])
    ax.set_xticklabels(["LOW", "25%", "50%", "75%", "HIGH"], color="#94a3b8", fontsize=7)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.patch.set_facecolor("#0b1120")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return _to_b64(Image.open(buf).convert("RGB"), fmt="PNG", max_side=500)


def render_idle() -> str:
    return """
    <div class="idle-wrap">
      <div class="idle-ring"></div>
      <h2>AI VISION STANDBY</h2>
      <p>Upload a plant image above — it auto-scans and transforms into an interactive <b>Before / After XAI Grid Heatmap</b>.</p>
      <div class="idle-pills">
        <span>DRAG BEFORE / AFTER SLIDER</span>
        <span>CONTOUR HEATMAP + GRID</span>
        <span>23 HIMALAYAN SPECIES</span>
      </div>
    </div>
    """


# ── Main Scan Callback ────────────────────────────────────────────────
def scan_plant(img, method, model_mode="single"):
    if img is None:
        return render_idle()

    if model_mode == "ensemble":
        preds, rgb, cam, cls = ensemble_predict_and_explain(img, method)
        engine_tag = f"{method.upper()} · ENSEMBLE"
    else:
        preds = predict_pil(model, class_names, img, SIZE)
        rgb, cam, cls = explain_pil(model, img, SIZE, method)
        engine_tag = f"{method.upper()} · SINGLE"

    rgb_np = np.asarray(rgb)
    cam_np = np.asarray(cam, dtype=np.float32)
    before_img, after_img, diag = _prepare_pair(rgb_np, cam_np, method)

    b64_before = _to_b64(before_img, max_side=640)
    b64_after = _to_b64(after_img, max_side=640)
    b64_legend = _build_legend_strip(cam_np)

    top_name, top_prob = preds[0]
    top = INFO.get(top_name, {"id": cls, "name": top_name, "common": top_name})
    esc = lambda s: html.escape(str(s if s is not None else "—"))

    uses = esc(top.get("uses") or "Ethnomedicinal herb of the Western Himalayas.")
    found = esc(top.get("found") or "Himalayan region (Kashmir, Himachal Pradesh, Uttarakhand).")
    family = esc(top.get("family") or "—")
    part_used = esc(top.get("part_used") or "—")
    compounds = esc(top.get("compounds") or "—")
    note = esc(top.get("note") or "Field verification recommended before any use.")
    common_name = esc(top.get("common", "—"))
    top_display = esc(top.get("name", top_name))
    top_id = esc(top.get("id", cls))

    cols = ["#38bdf8", "#818cf8", "#c084fc", "#f472b6", "#fbbf24"]
    bars_html = []
    for i, (n, p) in enumerate(preds[:5]):
        pct = float(p) * 100.0
        col = cols[i % len(cols)]
        bars_html.append(f"""
        <div class="c-row">
          <div class="c-top"><span>{i+1}. {esc(n)}</span><b style="color:{col};">{pct:.2f}%</b></div>
          <div class="c-track"><div class="c-fill" style="width:{pct:.2f}%; background:linear-gradient(90deg,{col},#e2e8f0);"></div></div>
        </div>
        """)

    inner_html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    color: #e2e8f0;
    background: #070b14;
    padding: 8px 6px 20px;
    overflow-x: hidden;
  }}
  .bg-glow {{
    position: fixed; inset: -20%; z-index: -1; pointer-events: none;
    background:
      radial-gradient(circle at 18% 20%, rgba(56,189,248,0.12), transparent 44%),
      radial-gradient(circle at 82% 25%, rgba(129,140,248,0.10), transparent 42%),
      radial-gradient(circle at 50% 85%, rgba(251,191,36,0.06), transparent 46%);
    animation: glowFloat 14s ease-in-out infinite alternate;
  }}
  @keyframes glowFloat {{
    0% {{ transform: translate3d(0,0,0) scale(1); }}
    100% {{ transform: translate3d(2%, -2%, 0) scale(1.05); }}
  }}

  .hud-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 16px; border-radius: 12px;
    background: rgba(15,23,42,0.85);
    border: 1px solid rgba(148,163,184,0.18);
    margin-bottom: 14px;
  }}
  .hud-left {{ display: flex; align-items: center; gap: 9px; font-family: monospace; font-size: 11.5px; color: #cbd5e1; font-weight: 600; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: #38bdf8; box-shadow: 0 0 10px #38bdf8; animation: pulse 1.6s infinite; }}
  @keyframes pulse {{ 0%,100%{{opacity:1;}} 50%{{opacity:.35;}} }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .chip {{
    font-family: monospace; font-size: 11px; padding: 4px 10px; border-radius: 8px;
    background: rgba(2,6,23,0.8); border: 1px solid rgba(148,163,184,0.22); color: #cbd5e1;
  }}

  /* Unified Before/After Stage */
  .stage-wrap {{
    position: relative; width: 100%; max-width: 680px; margin: 0 auto 14px auto;
    border-radius: 18px; overflow: hidden;
    border: 1px solid rgba(148,163,184,0.22);
    box-shadow: 0 18px 46px rgba(0,0,0,0.65);
    background: #020617;
    aspect-ratio: 4 / 3.3;
    user-select: none;
  }}
  .stage-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }}
  .after-layer {{ clip-path: inset(0 0 0 50%); transition: clip-path 0.06s linear; }}
  .laser {{
    position: absolute; left: 0; right: 0; height: 2.5px;
    background: linear-gradient(90deg, transparent, #38bdf8, #e0f2fe, #38bdf8, transparent);
    box-shadow: 0 0 16px 3px rgba(56,189,248,0.75);
    animation: laserMove 3.4s ease-in-out infinite;
    z-index: 4; pointer-events: none;
  }}
  @keyframes laserMove {{ 0%{{top:3%;}} 50%{{top:96%;}} 100%{{top:3%;}} }}

  .divider {{
    position: absolute; top: 0; bottom: 0; left: 50%; width: 2px;
    background: #e2e8f0; box-shadow: 0 0 10px rgba(255,255,255,0.6);
    z-index: 6; pointer-events: none;
  }}
  .handle {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 40px; height: 40px; border-radius: 50%;
    background: rgba(15,23,42,0.92);
    border: 2px solid #e2e8f0;
    box-shadow: 0 0 18px rgba(56,189,248,0.45);
    display: flex; align-items: center; justify-content: center;
    color: #f8fafc; font-weight: 700; font-size: 12px;
    z-index: 7; pointer-events: none;
  }}
  .overlay-range, .range-overlay {{
    position: absolute; inset: 0; width: 100%; height: 100%;
    opacity: 0; cursor: ew-resize; z-index: 9; margin: 0;
  }}
  .tag-left, .tag-right {{
    position: absolute; top: 12px; z-index: 8;
    font-family: monospace; font-size: 10.5px; font-weight: 700;
    padding: 5px 10px; border-radius: 7px;
    background: rgba(2,6,23,0.82);
    border: 1px solid rgba(148,163,184,0.28);
    color: #e2e8f0; pointer-events: none;
  }}
  .tag-left {{ left: 12px; }}
  .tag-right {{ right: 12px; color: #7dd3fc; border-color: rgba(56,189,248,0.38); }}
  .stage-hint {{
    position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
    z-index: 8; font-family: monospace; font-size: 10px; color: #cbd5e1;
    background: rgba(2,6,23,0.82); padding: 4px 12px; border-radius: 999px;
    border: 1px solid rgba(148,163,184,0.25); pointer-events: none;
  }}

  /* Legend */
  .legend-box {{
    max-width: 680px; margin: 0 auto 18px auto;
    background: rgba(15,23,42,0.85);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 12px; padding: 8px 12px;
    display: flex; align-items: center; gap: 12px;
  }}
  .legend-lbl {{ font-family: monospace; font-size: 10.5px; color: #94a3b8; white-space: nowrap; font-weight: 700; }}
  .legend-img {{ width: 100%; height: 24px; object-fit: fill; border-radius: 5px; }}

  /* Species Header */
  .species-hero {{
    background: linear-gradient(145deg, rgba(15,23,42,0.95), rgba(30,41,59,0.85));
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 16px; padding: 18px 22px; margin-bottom: 14px;
  }}
  .pred-tag {{
    display: inline-block; font-family: monospace; font-size: 10.5px; font-weight: 700;
    color: #0b1120; background: linear-gradient(90deg, #7dd3fc, #e2e8f0);
    padding: 4px 11px; border-radius: 999px; margin-bottom: 8px;
  }}
  .species-name {{ font-size: 26px; font-weight: 800; color: #f8fafc; margin-bottom: 6px; }}
  .species-meta {{ color: #94a3b8; font-size: 13px; display: flex; flex-wrap: wrap; gap: 8px; }}
  .species-meta b {{ color: #e2e8f0; }}

  /* 2x2 Info Panels */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 700px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: rgba(15,23,42,0.88);
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 14px; padding: 15px 17px;
  }}
  .panel h3 {{
    font-size: 12px; font-family: monospace; color: #7dd3fc;
    margin-bottom: 7px; letter-spacing: .04em; text-transform: uppercase;
  }}
  .panel p {{ font-size: 13px; color: #cbd5e1; line-height: 1.6; }}
  .panel-warn {{ border-color: rgba(245,158,11,0.35); background: rgba(120,53,15,0.16); }}
  .panel-warn h3 {{ color: #fbbf24; }}

  /* Confidence */
  .conf-box {{
    background: rgba(15,23,42,0.9);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 14px; padding: 16px 18px; margin-bottom: 14px;
  }}
  .conf-box h3 {{ font-size: 12px; font-family: monospace; color: #94a3b8; margin-bottom: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .c-row {{ margin-bottom: 9px; }}
  .c-top {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; color: #e2e8f0; }}
  .c-track {{ height: 8px; background: rgba(30,41,59,0.95); border-radius: 999px; overflow: hidden; }}
  .c-fill {{ height: 100%; border-radius: 999px; animation: growBar 1.1s cubic-bezier(.22,1,.36,1) forwards; }}
  @keyframes growBar {{ from {{ max-width: 0%; }} to {{ max-width: 100%; }} }}

  .ethics {{
    background: rgba(245,158,11,0.10); border-left: 3px solid #f59e0b;
    color: #fde68a; padding: 12px 14px; border-radius: 8px; font-size: 12px;
  }}
</style>
</head>
<body>
  <div class="bg-glow"></div>

  <div class="hud-bar">
    <div class="hud-left"><span class="dot"></span> SCAN COMPLETE · {html.escape(engine_tag)} ENGINE</div>
    <div class="chips">
      <span class="chip">HOT AREA: {diag['hot_pct']:.1f}%</span>
      <span class="chip">ENERGY CONC: {diag['top20_energy']:.1f}%</span>
      <span class="chip">PEAK: ({diag['peak_x']:.0f}%, {diag['peak_y']:.0f}%)</span>
    </div>
  </div>

  <div class="stage-wrap" id="stage">
    <img src="{b64_before}" class="stage-img" alt="before"/>
    <img src="{b64_after}" class="stage-img after-layer" id="afterImg" alt="after"/>
    <div class="laser"></div>
    <div class="divider" id="divider"></div>
    <div class="handle" id="handle">◀▶</div>
    <div class="tag-left">ORIGINAL</div>
    <div class="tag-right">XAI HEATMAP GRID</div>
    <div class="stage-hint">Drag slider · Left = Original · Right = Heatmap</div>
    <input type="range" min="0" max="100" value="50" class="overlay-range" id="slider"/>
  </div>

  <div class="legend-box">
    <span class="legend-lbl">ATTENTION SCALE</span>
    <img src="{b64_legend}" class="legend-img" alt="legend"/>
  </div>

  <div class="species-hero">
    <div class="pred-tag">PREDICTED SPECIES · {top_prob*100:.2f}% CONFIDENCE</div>
    <div class="species-name">{top_display}</div>
    <div class="species-meta">
      <span>Local Name: <b>{common_name}</b></span>
      <span>·</span>
      <span>Family: <b>{family}</b></span>
      <span>·</span>
      <span>Class ID: <b>#{top_id}</b></span>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>Medicinal Benefits &amp; Uses</h3>
      <p>{uses}</p>
    </div>
    <div class="panel">
      <h3>Himalayan Distribution &amp; Altitude</h3>
      <p>{found}</p>
    </div>
    <div class="panel">
      <h3>Part Used &amp; Active Compounds</h3>
      <p><b>Part Used:</b> {part_used}<br/><b>Key Compounds:</b> {compounds}</p>
    </div>
    <div class="panel panel-warn">
      <h3>Conservation &amp; Safety Note</h3>
      <p>{note}</p>
    </div>
  </div>

  <div class="conf-box">
    <h3>Top-5 Neural Confidence Matrix</h3>
    {''.join(bars_html)}
  </div>

  <div class="ethics">
    <b>Responsible Use:</b> {html.escape(NOTE)}
  </div>

<script>
  const slider = document.getElementById('slider');
  const afterImg = document.getElementById('afterImg');
  const divider = document.getElementById('divider');
  const handle = document.getElementById('handle');

  function setSplit(val) {{
    const v = Math.max(0, Math.min(100, Number(val)));
    afterImg.style.clipPath = `inset(0 0 0 ${{v}}%)`;
    divider.style.left = `${{v}}%`;
    handle.style.left = `${{v}}%`;
  }}

  slider.addEventListener('input', (e) => setSplit(e.target.value));

  let start = null;
  const duration = 1600;
  function animateSweep(ts) {{
    if (!start) start = ts;
    const p = Math.min(1, (ts - start) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    const val = 100 - eased * 55;
    slider.value = val;
    setSplit(val);
    if (p < 1) requestAnimationFrame(animateSweep);
  }}
  setSplit(100);
  requestAnimationFrame(animateSweep);
</script>
</body>
</html>
"""
    iframe_html = f"""
    <iframe
      srcdoc="{html.escape(inner_html, quote=True)}"
      sandbox="allow-scripts allow-same-origin"
      style="width:100%; height:1160px; border:none; border-radius:18px; overflow:hidden; background:#070b14;"
      scrolling="yes">
    </iframe>
    """
    return iframe_html


def drone(img, tile, conf):
    if img is None:
        return None
    pipe = TwoStagePipeline(model, class_names, SIZE, tile=int(tile), cls_conf=float(conf))
    return draw_detections(img, pipe.run(img))


# ── Clean Outer Gradio CSS ────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    background: #070b14 !important;
    font-family: 'Inter', sans-serif !important;
    color: #e2e8f0 !important;
}
.gradio-container .block, .gradio-container .form {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 14px !important;
}
.hero-wrap {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 18px;
    padding: 18px 24px;
    margin-bottom: 12px;
}
.hero-title {
    font-size: 22px; font-weight: 800; margin: 0 0 4px 0;
    color: #f8fafc;
}
.hero-sub { color: #94a3b8; font-size: 13px; max-width: 880px; line-height: 1.5; margin: 0; }
.idle-wrap {
    text-align: center; padding: 42px 20px; border-radius: 16px;
    border: 1px dashed rgba(148,163,184,0.25);
    background: rgba(15,23,42,0.55);
}
.idle-ring {
    width: 44px; height: 44px; margin: 0 auto 12px;
    border-radius: 50%; border: 2px solid rgba(148,163,184,0.25);
    border-top-color: #38bdf8; animation: spin 1.8s linear infinite;
}
@keyframes spin { 100% { transform: rotate(360deg); } }
.idle-wrap h2 { color: #f8fafc; font-size: 15px; letter-spacing: .06em; margin: 4px 0; }
.idle-wrap p { color: #94a3b8; font-size: 12.5px; max-width: 480px; margin: 0 auto 10px; }
.idle-pills span {
    display: inline-block; margin: 4px; padding: 4px 10px; border-radius: 999px;
    background: rgba(30,41,59,0.9); border: 1px solid rgba(148,163,184,0.2);
    color: #cbd5e1; font-size: 10.5px; font-family: 'JetBrains Mono', monospace;
}
"""

HERO_HTML = """
<div class="hero-wrap">
  <div class="hero-title">Himalayan Medicinal Plant AI · XAI Scanner</div>
  <p class="hero-sub">
    Upload a plant image above — it automatically hides the upload box and opens a unified
    <b>Before / After Heatmap Grid Scanner</b> with full botanical details in one scroll.
  </p>
</div>
"""

# ── Gradio UI ─────────────────────────────────────────────────────────
with gr.Blocks(title="Himalayan Plant AI Scanner", theme=gr.themes.Base(), css=CSS) as app:
    gr.HTML(HERO_HTML)

    with gr.Row():
        inp = gr.Image(type="pil", label="Upload Plant (compact)", height=120, scale=1, min_width=160)
        with gr.Column(scale=2):
            with gr.Row():
                method = gr.Dropdown(
                    list(CAM_METHODS),
                    value="gradcam++",
                    label="XAI Engine",
                    scale=2,
                )
                model_mode = gr.Dropdown(
                    ["single", "ensemble"],
                    value="single",
                    label="Model Mode",
                    scale=1,
                )
                scan_btn = gr.Button("Scan", variant="primary", scale=1)
            if EXAMPLES:
                with gr.Accordion("Sample Plants (click to load)", open=False):
                    gr.Examples(examples=EXAMPLES, inputs=[inp])

    with gr.Tabs():
        with gr.Tab("Live Before/After Scanner"):
            scanner_html = gr.HTML(render_idle())
        with gr.Tab("Drone Tiling Pipeline"):
            with gr.Row():
                frame = gr.Image(type="pil", label="Drone Frame", height=280)
                with gr.Column():
                    tile = gr.Slider(128, 1280, value=640, step=32, label="Tile Size (px)")
                    conf = gr.Slider(0.3, 0.95, value=0.6, step=0.05, label="Min Confidence")
                    run_drone_btn = gr.Button("Run Tiled Detection", variant="primary")
            out_drone = gr.Image(label="Annotated Drone Output")

    inp.change(scan_plant, inputs=[inp, method, model_mode], outputs=scanner_html)
    scan_btn.click(scan_plant, inputs=[inp, method, model_mode], outputs=scanner_html)
    method.change(scan_plant, inputs=[inp, method, model_mode], outputs=scanner_html)
    model_mode.change(scan_plant, inputs=[inp, method, model_mode], outputs=scanner_html)
    run_drone_btn.click(drone, inputs=[frame, tile, conf], outputs=out_drone)

if __name__ == "__main__":
    app.launch(server_name=ARGS.host, server_port=ARGS.port, share=ARGS.share)