r"""Clean Modern XAI Scanner UI with Model-Wise Breakdown."""
from __future__ import annotations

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
from medplant.data.transforms import build_transforms

# ── Config ────────────────────────────────────────────────────────────
CKPTS = {
    "resnet50": "runs/resnet50/best.pt",
    "convnext_tiny": "runs/convnext_tiny/best.pt",
    "swin_tiny": "runs/swin_tiny/best.pt",
    "deit_small": "runs/deit_small/best.pt",
}

DEFAULT_CKPT = next((p for p in CKPTS.values() if os.path.exists(p)), "runs/deit_small/best.pt")
model, class_names, cfg = load_for_inference(DEFAULT_CKPT)
SIZE = cfg["data"]["img_size"]
species, _ = load_species_file(cfg["data"]["species_file"])
INFO = {s["name"]: s for s in species}

NOTE = (
    "Identification aid only — not medical advice. "
    "Several Himalayan medicinal species are threatened: do not harvest wild plants."
)

# ── Load all 4 models ─────────────────────────────────────────────────
MODELS = {}
for name, path in CKPTS.items():
    if os.path.exists(path):
        m, cn, _ = load_for_inference(path)
        m.eval()
        MODELS[name] = m

MODEL_COLORS = {
    "resnet50": "#38bdf8",
    "convnext_tiny": "#818cf8",
    "swin_tiny": "#c084fc",
    "deit_small": "#f472b6",
    "ensemble": "#fbbf24",
}
MODEL_LABELS = {
    "resnet50": "ResNet50",
    "convnext_tiny": "ConvNeXt-T",
    "swin_tiny": "Swin-T",
    "deit_small": "DeiT-S",
    "ensemble": "Ensemble (avg)",
}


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

    # BEFORE
    base = ImageEnhance.Contrast(Image.fromarray(rgb).convert("RGB")).enhance(1.05)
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
    for pts in [[(10, 10 + L), (10, 10), (10 + L, 10)],
                [(w - 10 - L, 10), (w - 10, 10), (w - 10, 10 + L)],
                [(10, h - 10 - L), (10, h - 10), (10 + L, h - 10)],
                [(w - 10 - L, h - 10), (w - 10, h - 10), (w - 10, h - 10 - L)]]:
        db.line(pts, fill=col, width=2)

    before_img = Image.alpha_composite(before, ov_b).convert("RGB")

    # AFTER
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
        plt.close()
    except Exception:
        pass

    r = 22
    da.ellipse([(peak_x - r, peak_y - r), (peak_x + r, peak_y + r)], outline=(255, 255, 255, 240), width=2)
    for pts in [[(peak_x - r - 10, peak_y), (peak_x - 8, peak_y)],
                [(peak_x + 8, peak_y), (peak_x + r + 10, peak_y)],
                [(peak_x, peak_y - r - 10), (peak_x, peak_y - 8)],
                [(peak_x, peak_y + 8), (peak_x, peak_y + r + 10)]]:
        da.line(pts, fill=(255, 255, 255, 240), width=2)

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


def _build_legend_strip() -> str:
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


# ── Per-model Prediction ──────────────────────────────────────────────
def run_all_models(img):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = build_transforms(SIZE, train=False)
    x = tf(img).unsqueeze(0).to(dev)

    results = {}
    all_probs = []
    for name, m in MODELS.items():
        m.eval()
        with torch.no_grad():
            p = F.softmax(m(x), dim=1)[0].cpu().numpy()
        all_probs.append(p)
        top_idx = np.argsort(p)[::-1][:5]
        results[name] = [(class_names[int(i)], float(p[i])) for i in top_idx]

    avg_probs = np.mean(all_probs, axis=0)
    top_idx = np.argsort(avg_probs)[::-1][:5]
    results["ensemble"] = [(class_names[int(i)], float(avg_probs[i])) for i in top_idx]
    return results


def render_idle() -> str:
    return """
    <div class="idle-wrap">
      <div class="idle-ring"></div>
      <h2>AI VISION STANDBY</h2>
      <p>Upload a plant image above — scan to see each model's prediction + ensemble + XAI heatmap.</p>
    </div>
    """


# ── Scan Callback ─────────────────────────────────────────────────────
def scan_plant(img, method, view_model):
    if img is None:
        return render_idle()

    results = run_all_models(img)

    # Choose model for XAI heatmap
    if view_model == "ensemble":
        # average CAM across all 4
        cams, rgb = [], None
        for name, m in MODELS.items():
            r, cam, _ = explain_pil(m, img, SIZE, method)
            if rgb is None:
                rgb = r
            c = np.asarray(cam, dtype=np.float32)
            if c.ndim == 3:
                c = c.mean(0)
            c = (c - c.min()) / (c.max() - c.min() + 1e-8)
            cams.append(c)
        cam_np = np.mean(cams, axis=0)
        rgb_np = np.asarray(rgb)
    else:
        m = MODELS.get(view_model, model)
        rgb, cam, _ = explain_pil(m, img, SIZE, method)
        rgb_np = np.asarray(rgb)
        cam_np = np.asarray(cam, dtype=np.float32)

    before_img, after_img, diag = _prepare_pair(rgb_np, cam_np, method)
    b64_before = _to_b64(before_img, max_side=640)
    b64_after = _to_b64(after_img, max_side=640)
    b64_legend = _build_legend_strip()

    # Ensemble info
    ens_preds = results["ensemble"]
    top_name, top_prob = ens_preds[0]
    top = INFO.get(top_name, {"id": 0, "name": top_name, "common": top_name})
    esc = lambda s: html.escape(str(s if s is not None else "—"))

    # Model cards
    cards = []
    for name in MODELS:
        preds = results[name]
        p1, c1 = preds[0]
        col = MODEL_COLORS.get(name, "#38bdf8")
        status = "STRONG" if c1 > 0.75 else ("MIXED" if c1 > 0.4 else "CONFUSED")
        s_col = {"STRONG": "#22c55e", "MIXED": "#fbbf24", "CONFUSED": "#ef4444"}[status]

        top3_html = []
        for cls_name, p in preds[:3]:
            top3_html.append(
                f'<div class="mini-row"><span>{esc(cls_name)}</span><b>{p*100:.1f}%</b></div>'
            )

        cards.append(f"""
        <div class="model-card" style="border-left: 4px solid {col};">
          <div class="mc-head">
            <span class="mc-name" style="color:{col};">{MODEL_LABELS.get(name, name)}</span>
            <span class="mc-badge" style="background:{s_col}22; color:{s_col}; border:1px solid {s_col}55;">{status}</span>
          </div>
          <div class="mc-top">{esc(p1)} <b>{c1*100:.2f}%</b></div>
          <div class="mc-top3">{''.join(top3_html)}</div>
        </div>
        """)

    cols = ["#38bdf8", "#818cf8", "#c084fc", "#f472b6", "#fbbf24"]
    bars_html = []
    for i, (n, p) in enumerate(ens_preds[:5]):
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
  body {{ font-family: 'Inter', system-ui, sans-serif; color: #e2e8f0; background: #070b14; padding: 8px 6px 20px; overflow-x: hidden; }}
  .hud-bar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 16px; border-radius: 12px; background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.18); margin-bottom: 14px; }}
  .hud-left {{ display: flex; align-items: center; gap: 9px; font-family: monospace; font-size: 11.5px; color: #cbd5e1; font-weight: 600; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: #38bdf8; box-shadow: 0 0 10px #38bdf8; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .chip {{ font-family: monospace; font-size: 11px; padding: 4px 10px; border-radius: 8px; background: rgba(2,6,23,0.8); border: 1px solid rgba(148,163,184,0.22); color: #cbd5e1; }}

  .stage-wrap {{ position: relative; width: 100%; max-width: 680px; margin: 0 auto 14px auto; border-radius: 18px; overflow: hidden; border: 1px solid rgba(148,163,184,0.22); box-shadow: 0 18px 46px rgba(0,0,0,0.65); background: #020617; aspect-ratio: 4 / 3.3; user-select: none; }}
  .stage-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }}
  .after-layer {{ clip-path: inset(0 0 0 50%); }}
  .laser {{ position: absolute; left: 0; right: 0; height: 2.5px; background: linear-gradient(90deg, transparent, #38bdf8, #e0f2fe, #38bdf8, transparent); box-shadow: 0 0 16px 3px rgba(56,189,248,0.75); animation: laserMove 3.4s ease-in-out infinite; z-index: 4; pointer-events: none; }}
  @keyframes laserMove {{ 0%{{top:3%;}} 50%{{top:96%;}} 100%{{top:3%;}} }}
  .divider {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: #e2e8f0; z-index: 6; pointer-events: none; }}
  .handle {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 40px; height: 40px; border-radius: 50%; background: rgba(15,23,42,0.92); border: 2px solid #e2e8f0; display: flex; align-items: center; justify-content: center; color: #f8fafc; font-weight: 700; font-size: 12px; z-index: 7; pointer-events: none; }}
  .overlay-range {{ position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: ew-resize; z-index: 9; }}
  .tag-left, .tag-right {{ position: absolute; top: 12px; z-index: 8; font-family: monospace; font-size: 10.5px; font-weight: 700; padding: 5px 10px; border-radius: 7px; background: rgba(2,6,23,0.82); border: 1px solid rgba(148,163,184,0.28); color: #e2e8f0; }}
  .tag-left {{ left: 12px; }} .tag-right {{ right: 12px; color: #7dd3fc; }}

  .legend-box {{ max-width: 680px; margin: 0 auto 18px auto; background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 8px 12px; display: flex; align-items: center; gap: 12px; }}
  .legend-lbl {{ font-family: monospace; font-size: 10.5px; color: #94a3b8; font-weight: 700; }}
  .legend-img {{ width: 100%; height: 24px; object-fit: fill; border-radius: 5px; }}

  /* Model Breakdown */
  .model-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 14px; }}
  @media (max-width: 700px) {{ .model-grid {{ grid-template-columns: 1fr; }} }}
  .model-card {{ background: rgba(15,23,42,0.9); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 12px 14px; }}
  .mc-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .mc-name {{ font-weight: 700; font-size: 13px; font-family: monospace; }}
  .mc-badge {{ font-size: 10px; font-family: monospace; padding: 2px 8px; border-radius: 999px; font-weight: 700; }}
  .mc-top {{ font-size: 13px; color: #cbd5e1; margin-bottom: 8px; }}
  .mc-top3 {{ display: flex; flex-direction: column; gap: 4px; }}
  .mini-row {{ display: flex; justify-content: space-between; font-size: 11px; color: #94a3b8; }}
  .mini-row b {{ color: #e2e8f0; }}

  .species-hero {{ background: linear-gradient(145deg, rgba(15,23,42,0.95), rgba(30,41,59,0.85)); border: 1px solid rgba(148,163,184,0.22); border-radius: 16px; padding: 18px 22px; margin-bottom: 14px; }}
  .pred-tag {{ display: inline-block; font-family: monospace; font-size: 10.5px; font-weight: 700; color: #0b1120; background: linear-gradient(90deg, #7dd3fc, #e2e8f0); padding: 4px 11px; border-radius: 999px; margin-bottom: 8px; }}
  .species-name {{ font-size: 26px; font-weight: 800; color: #f8fafc; margin-bottom: 6px; }}
  .species-meta {{ color: #94a3b8; font-size: 13px; display: flex; flex-wrap: wrap; gap: 8px; }}

  .conf-box {{ background: rgba(15,23,42,0.9); border: 1px solid rgba(148,163,184,0.18); border-radius: 14px; padding: 16px 18px; margin-bottom: 14px; }}
  .c-row {{ margin-bottom: 9px; }}
  .c-top {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; color: #e2e8f0; }}
  .c-track {{ height: 8px; background: rgba(30,41,59,0.95); border-radius: 999px; overflow: hidden; }}
  .c-fill {{ height: 100%; border-radius: 999px; }}
  .ethics {{ background: rgba(245,158,11,0.10); border-left: 3px solid #f59e0b; color: #fde68a; padding: 12px 14px; border-radius: 8px; font-size: 12px; }}
</style>
</head>
<body>
  <div class="hud-bar">
    <div class="hud-left"><span class="dot"></span> SCAN COMPLETE · {html.escape(method.upper())} · VIEW: {MODEL_LABELS.get(view_model, view_model)}</div>
    <div class="chips">
      <span class="chip">HOT AREA: {diag['hot_pct']:.1f}%</span>
      <span class="chip">ENERGY CONC: {diag['top20_energy']:.1f}%</span>
    </div>
  </div>

  <div class="stage-wrap">
    <img src="{b64_before}" class="stage-img" alt="before"/>
    <img src="{b64_after}" class="stage-img after-layer" id="afterImg" alt="after"/>
    <div class="laser"></div>
    <div class="divider" id="divider"></div>
    <div class="handle" id="handle">◀▶</div>
    <div class="tag-left">ORIGINAL</div>
    <div class="tag-right">XAI HEATMAP · {MODEL_LABELS.get(view_model, view_model)}</div>
    <input type="range" min="0" max="100" value="50" class="overlay-range" id="slider"/>
  </div>

  <div class="legend-box">
    <span class="legend-lbl">ATTENTION SCALE</span>
    <img src="{b64_legend}" class="legend-img" alt="legend"/>
  </div>

  <div class="species-hero">
    <div class="pred-tag">ENSEMBLE PREDICTION · {top_prob*100:.2f}% CONFIDENCE</div>
    <div class="species-name">{esc(top.get('name', top_name))}</div>
    <div class="species-meta">
      <span>Local Name: <b>{esc(top.get('common', '—'))}</b></span> ·
      <span>Family: <b>{esc(top.get('family', '—'))}</b></span>
    </div>
  </div>

  <div class="conf-box">
    <h3 style="font-size:12px; font-family:monospace; color:#94a3b8; margin-bottom:12px; text-transform:uppercase;">Model-Wise Breakdown</h3>
    <div class="model-grid">{''.join(cards)}</div>
  </div>

  <div class="conf-box">
    <h3 style="font-size:12px; font-family:monospace; color:#94a3b8; margin-bottom:12px; text-transform:uppercase;">Ensemble Top-5 Confidence Matrix</h3>
    {''.join(bars_html)}
  </div>

  <div class="ethics">
    <b>Responsible Use:</b> {html.escape(NOTE)}
  </div>

<script>
  const slider=document.getElementById('slider'), afterImg=document.getElementById('afterImg'), divider=document.getElementById('divider'), handle=document.getElementById('handle');
  function setSplit(v){{v=Math.max(0,Math.min(100,Number(v))); afterImg.style.clipPath=`inset(0 0 0 ${{v}}%)`; divider.style.left=`${{v}}%`; handle.style.left=`${{v}}%`;}}
  slider.addEventListener('input',e=>setSplit(e.target.value));
  setSplit(50);
</script>
</body>
</html>
"""
    return f'<iframe srcdoc="{html.escape(inner_html, quote=True)}" sandbox="allow-scripts allow-same-origin" style="width:100%; height:1300px; border:none; border-radius:18px; background:#070b14;" scrolling="yes"></iframe>'


def drone(img, tile, conf):
    if img is None:
        return None
    pipe = TwoStagePipeline(model, class_names, SIZE, tile=int(tile), cls_conf=float(conf))
    return draw_detections(img, pipe.run(img))


# ── Outer CSS ─────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; background: #070b14 !important; font-family: 'Inter', sans-serif !important; color: #e2e8f0 !important; }
.gradio-container .block, .gradio-container .form { background: rgba(15, 23, 42, 0.85) !important; border: 1px solid rgba(148, 163, 184, 0.18) !important; border-radius: 14px !important; }
.hero-wrap { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); border: 1px solid rgba(148,163,184,0.22); border-radius: 18px; padding: 18px 24px; margin-bottom: 12px; }
.hero-title { font-size: 22px; font-weight: 800; margin: 0 0 4px 0; color: #f8fafc; }
.hero-sub { color: #94a3b8; font-size: 13px; max-width: 880px; line-height: 1.5; margin: 0; }
.idle-wrap { text-align: center; padding: 42px 20px; border-radius: 16px; border: 1px dashed rgba(148,163,184,0.25); background: rgba(15,23,42,0.55); }
.idle-ring { width: 44px; height: 44px; margin: 0 auto 12px; border-radius: 50%; border: 2px solid rgba(148,163,184,0.25); border-top-color: #38bdf8; animation: spin 1.8s linear infinite; }
@keyframes spin { 100% { transform: rotate(360deg); } }
.idle-wrap h2 { color: #f8fafc; font-size: 15px; letter-spacing: .06em; margin: 4px 0; }
.idle-wrap p { color: #94a3b8; font-size: 12.5px; max-width: 480px; margin: 0 auto 10px; }
"""

HERO_HTML = """
<div class="hero-wrap">
  <div class="hero-title">Himalayan Medicinal Plant AI · XAI Scanner</div>
  <p class="hero-sub">Upload a plant image — each model's prediction, ensemble score, and XAI heatmap are shown separately.</p>
</div>
"""

sample_paths = []
img_root = Path("data/images")
if img_root.exists():
    for p in sorted(img_root.rglob("*.jpg"))[:4]:
        sample_paths.append(str(p))
EXAMPLES = [[p] for p in sample_paths] if sample_paths else None

with gr.Blocks(title="Himalayan Plant AI Scanner") as app:
    gr.HTML(HERO_HTML)

    with gr.Row():
        inp = gr.Image(type="pil", label="Upload Plant", height=120, scale=1, min_width=160)
        with gr.Column(scale=2):
            with gr.Row():
                method = gr.Dropdown(list(CAM_METHODS), value="gradcam++", label="XAI Engine", scale=2)
                view_model = gr.Dropdown(
                    list(MODELS.keys()) + ["ensemble"],
                    value="ensemble",
                    label="Heatmap from Model",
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

    inp.change(scan_plant, inputs=[inp, method, view_model], outputs=scanner_html)
    scan_btn.click(scan_plant, inputs=[inp, method, view_model], outputs=scanner_html)
    method.change(scan_plant, inputs=[inp, method, view_model], outputs=scanner_html)
    view_model.change(scan_plant, inputs=[inp, method, view_model], outputs=scanner_html)
    run_drone_btn.click(drone, inputs=[frame, tile, conf], outputs=out_drone)

if __name__ == "__main__":
    import inspect
    sig = inspect.signature(app.launch)
    kwargs = {}
    if "css" in sig.parameters:
        kwargs["css"] = CSS
    if "theme" in sig.parameters:
        kwargs["theme"] = gr.themes.Base()
    app.launch(**kwargs)
