"""XAI Scanner UI - Model Wise Breakdown (clean version)."""
import os, io, base64, html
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

NOTE = "Identification aid only - not medical advice. Do not harvest wild threatened plants."

MODELS = {}
for name, path in CKPTS.items():
    if os.path.exists(path):
        m, cn, _ = load_for_inference(path)
        m.eval()
        MODELS[name] = m

MODEL_COLORS = {"resnet50":"#38bdf8","convnext_tiny":"#818cf8","swin_tiny":"#c084fc","deit_small":"#f472b6","ensemble":"#fbbf24"}
MODEL_LABELS = {"resnet50":"ResNet50","convnext_tiny":"ConvNeXt-T","swin_tiny":"Swin-T","deit_small":"DeiT-S","ensemble":"Ensemble (avg)"}
MODE_LABELS = {"ensemble":"Ensemble (4 models)","single_deit":"DeiT-S only","single_conv":"ConvNeXt-T only","single_swin":"Swin-T only","single_res":"ResNet50 only"}

def _to_b64(img, fmt="JPEG", quality=90, max_side=640):
    if max(img.size) > max_side:
        img = img.copy(); img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True); mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True); mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"

def _prepare_pair(rgb, cam, method):
    h, w = rgb.shape[:2]
    c = np.asarray(cam, dtype=np.float32)
    if c.ndim == 3: c = c.mean(0)
    c = (c - c.min()) / (c.max() - c.min() + 1e-8)
    py, px = np.unravel_index(np.argmax(c), c.shape)
    peak_x = int(px / max(1, c.shape[1]-1) * w)
    peak_y = int(py / max(1, c.shape[0]-1) * h)

    base = ImageEnhance.Contrast(Image.fromarray(rgb).convert("RGB")).enhance(1.05)
    before = base.convert("RGBA")
    ov_b = Image.new("RGBA", (w, h), (0,0,0,0))
    db = ImageDraw.Draw(ov_b)
    step = max(26, w // 13)
    for x in range(0, w, step): db.line([(x,0),(x,h)], fill=(148,163,184,32), width=1)
    for y in range(0, h, step): db.line([(0,y),(w,y)], fill=(148,163,184,32), width=1)
    L = int(min(w,h)*0.10); col=(148,163,184,200)
    db.line([(10,10+L),(10,10),(10+L,10)], fill=col, width=2)
    db.line([(w-10-L,10),(w-10,10),(w-10,10+L)], fill=col, width=2)
    db.line([(10,h-10-L),(10,h-10),(10+L,h-10)], fill=col, width=2)
    db.line([(w-10-L,h-10),(w-10,h-10),(w-10,h-10-L)], fill=col, width=2)
    before_img = Image.alpha_composite(before, ov_b).convert("RGB")

    cmap = plt.get_cmap("turbo")
    c_img = Image.fromarray((c*255).astype(np.uint8)).resize((w,h), Image.BICUBIC)
    c_hi = np.asarray(c_img, dtype=np.float32) / 255.0
    colored = (cmap(c_hi)[..., :3] * 255).astype(np.uint8)
    dark_base = (rgb.astype(np.float32)*0.32).astype(np.uint8)
    alpha = np.clip(c_hi*1.12,0,1)[...,None]
    heat_np = (dark_base*(1-alpha)+colored*alpha).astype(np.uint8)
    after = Image.fromarray(heat_np).convert("RGBA")
    ov_a = Image.new("RGBA",(w,h),(0,0,0,0)); da=ImageDraw.Draw(ov_a)
    for x in range(0,w,step): da.line([(x,0),(x,h)], fill=(255,255,255,26), width=1)
    for y in range(0,h,step): da.line([(0,y),(w,y)], fill=(255,255,255,26), width=1)
    try:
        cs = plt.contour(c_hi, levels=[0.45,0.70])
        if hasattr(cs,"allsegs") and cs.allsegs:
            for segs in cs.allsegs:
                for seg in segs:
                    if len(seg)>2:
                        poly=[(float(vx),float(vy)) for vx,vy in seg]
                        da.line(poly+[poly[0]], fill=(255,255,255,165), width=2)
        plt.close()
    except Exception: pass
    r=22
    da.ellipse([(peak_x-r,peak_y-r),(peak_x+r,peak_y+r)], outline=(255,255,255,240), width=2)
    da.line([(peak_x-r-10,peak_y),(peak_x-8,peak_y)], fill=(255,255,255,240), width=2)
    da.line([(peak_x+8,peak_y),(peak_x+r+10,peak_y)], fill=(255,255,255,240), width=2)
    da.line([(peak_x,peak_y-r-10),(peak_x,peak_y-8)], fill=(255,255,255,240), width=2)
    da.line([(peak_x,peak_y+8),(peak_x,peak_y+r+10)], fill=(255,255,255,240), width=2)
    after_img = Image.alpha_composite(after, ov_a).convert("RGB")

    hot_pct = float((c_hi>0.65).mean()*100.0)
    flat = np.sort(c_hi.flatten())[::-1]
    top20 = float(flat[:max(1,len(flat)//5)].sum()/(flat.sum()+1e-8)*100.0)
    return before_img, after_img, {"peak_x":peak_x/max(1,w)*100.0,"peak_y":peak_y/max(1,h)*100.0,"hot_pct":hot_pct,"top20_energy":top20}

def _legend_b64():
    fig, ax = plt.subplots(figsize=(6,0.55), dpi=140)
    ax.imshow(np.linspace(0,1,256).reshape(1,-1), aspect="auto", cmap="turbo")
    ax.set_xticks([0,64,128,192,255]); ax.set_xticklabels(["LOW","25%","50%","75%","HIGH"], color="#94a3b8", fontsize=7)
    ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    fig.patch.set_facecolor("#0b1120")
    buf=io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig); buf.seek(0)
    return _to_b64(Image.open(buf).convert("RGB"), fmt="PNG", max_side=500)

def run_all_models(img):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = build_transforms(SIZE, train=False)
    x = tf(img).unsqueeze(0).to(dev)
    results={}; all_probs=[]
    for name, m in MODELS.items():
        m.eval()
        with torch.no_grad(): p = F.softmax(m(x), dim=1)[0].cpu().numpy()
        all_probs.append(p)
        idx = np.argsort(p)[::-1][:5]
        results[name] = [(class_names[int(i)], float(p[i])) for i in idx]
    avg = np.mean(all_probs, axis=0)
    idx = np.argsort(avg)[::-1][:5]
    results["ensemble"] = [(class_names[int(i)], float(avg[i])) for i in idx]
    return results

def render_idle():
    return '<div style="text-align:center;padding:42px;border:1px dashed rgba(148,163,184,.25);border-radius:16px;color:#94a3b8;">Upload a plant image and click Scan.</div>'

def scan_plant(img, method, mode):
    if img is None: return render_idle()
    results = run_all_models(img)

    chosen = {"ensemble":"ensemble","single_deit":"deit_small","single_conv":"convnext_tiny","single_swin":"swin_tiny","single_res":"resnet50"}.get(mode,"ensemble")
    if chosen == "ensemble":
        cams, rgb = [], None
        for name, m in MODELS.items():
            r, cam, _ = explain_pil(m, img, SIZE, method)
            if rgb is None: rgb=r
            c = np.asarray(cam, dtype=np.float32)
            if c.ndim==3: c=c.mean(0)
            c = (c-c.min())/(c.max()-c.min()+1e-8)
            cams.append(c)
        cam_np = np.mean(cams, axis=0); rgb_np = np.asarray(rgb)
    else:
        m = MODELS.get(chosen, model)
        rgb, cam, _ = explain_pil(m, img, SIZE, method)
        rgb_np = np.asarray(rgb); cam_np = np.asarray(cam, dtype=np.float32)

    before_img, after_img, diag = _prepare_pair(rgb_np, cam_np, method)
    b64_before = _to_b64(before_img); b64_after = _to_b64(after_img); b64_legend = _legend_b64()

    ens_preds = results["ensemble"]
    top_name, top_prob = ens_preds[0]
    top = INFO.get(top_name, {"id":0,"name":top_name,"common":top_name})
    esc = lambda s: html.escape(str(s if s is not None else "-"))

    cards=[]
    for name in MODELS:
        preds = results[name]; p1,c1 = preds[0]
        col = MODEL_COLORS.get(name,"#38bdf8")
        status = "STRONG" if c1>0.75 else ("MIXED" if c1>0.4 else "CONFUSED")
        s_col = {"STRONG":"#22c55e","MIXED":"#fbbf24","CONFUSED":"#ef4444"}[status]
        top3 = ''.join(f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;"><span>{esc(n)}</span><b style="color:#e2e8f0;">{p*100:.1f}%</b></div>' for n,p in preds[:3])
        cards.append(f'<div style="background:rgba(15,23,42,.9);border:1px solid rgba(148,163,184,.18);border-left:4px solid {col};border-radius:12px;padding:12px 14px;"><div style="display:flex;justify-content:space-between;margin-bottom:6px;"><b style="color:{col};font-family:monospace;">{MODEL_LABELS[name]}</b><span style="font-size:10px;font-family:monospace;padding:2px 8px;border-radius:999px;color:{s_col};border:1px solid {s_col}55;background:{s_col}22;">{status}</span></div><div style="font-size:13px;color:#cbd5e1;margin-bottom:8px;">{esc(p1)} <b>{c1*100:.2f}%</b></div><div style="display:flex;flex-direction:column;gap:4px;">{top3}</div></div>')

    cols=["#38bdf8","#818cf8","#c084fc","#f472b6","#fbbf24"]
    bars=''.join(f'<div style="margin-bottom:9px;"><div style="display:flex;justify-content:space-between;font-size:12.5px;color:#e2e8f0;"><span>{i+1}. {esc(n)}</span><b style="color:{cols[i%5]};">{p*100:.2f}%</b></div><div style="height:8px;background:#1e293b;border-radius:999px;overflow:hidden;"><div style="height:100%;width:{p*100:.2f}%;background:linear-gradient(90deg,{cols[i%5]},#e2e8f0);border-radius:999px;"></div></div></div>' for i,(n,p) in enumerate(ens_preds[:5]))

    inner=f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box;margin:0;padding:0}} body{{font-family:Inter,system-ui,sans-serif;color:#e2e8f0;background:#070b14;padding:8px 6px 20px}}
    .hud{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;padding:10px 16px;border-radius:12px;background:rgba(15,23,42,.85);border:1px solid rgba(148,163,184,.18);margin-bottom:14px}}
    .stage{{position:relative;width:100%;max-width:680px;margin:0 auto 14px;border-radius:18px;overflow:hidden;border:1px solid rgba(148,163,184,.22);background:#020617;aspect-ratio:4/3.3}}
    .stage img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}} .after{{clip-path:inset(0 0 0 50%)}}
    .divider{{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#e2e8f0;z-index:6;pointer-events:none}}
    .handle{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;background:rgba(15,23,42,.92);border:2px solid #e2e8f0;display:flex;align-items:center;justify-content:center;color:#f8fafc;font-weight:700;font-size:12px;z-index:7;pointer-events:none}}
    .slider{{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;z-index:9}}
    .tag{{position:absolute;top:12px;z-index:8;font-family:monospace;font-size:10.5px;padding:5px 10px;border-radius:7px;background:rgba(2,6,23,.82);border:1px solid rgba(148,163,184,.28);color:#e2e8f0}}
    .tag.l{{left:12px}} .tag.r{{right:12px;color:#7dd3fc}}
    .grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-bottom:14px}} @media(max-width:700px){{.grid{{grid-template-columns:1fr}}}}
    </style></head><body>
    <div class="hud"><div style="font-family:monospace;font-size:11.5px;color:#cbd5e1;"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#38bdf8;margin-right:8px;"></span>SCAN COMPLETE · {html.escape(method.upper())} · MODE: {MODE_LABELS.get(mode,mode)}</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap"><span style="font-family:monospace;font-size:11px;padding:4px 10px;border-radius:8px;background:rgba(2,6,23,.8);border:1px solid rgba(148,163,184,.22);color:#cbd5e1;">HOT AREA: {diag['hot_pct']:.1f}%</span><span style="font-family:monospace;font-size:11px;padding:4px 10px;border-radius:8px;background:rgba(2,6,23,.8);border:1px solid rgba(148,163,184,.22);color:#cbd5e1;">ENERGY CONC: {diag['top20_energy']:.1f}%</span></div></div>

    <div class="stage"><img src="{b64_before}"/><img src="{b64_after}" class="after" id="afterImg"/><div class="divider" id="divider"></div><div class="handle" id="handle">◀▶</div><div class="tag l">ORIGINAL</div><div class="tag r">XAI HEATMAP · {MODE_LABELS.get(mode,mode)}</div><input type="range" min="0" max="100" value="50" class="slider" id="slider"/></div>

    <div style="max-width:680px;margin:0 auto 18px;background:rgba(15,23,42,.85);border:1px solid rgba(148,163,184,.18);border-radius:12px;padding:8px 12px;display:flex;align-items:center;gap:12px;"><span style="font-family:monospace;font-size:10.5px;color:#94a3b8;font-weight:700;white-space:nowrap;">ATTENTION SCALE</span><img src="{b64_legend}" style="width:100%;height:24px;object-fit:fill;border-radius:5px;"/></div>

    <div style="background:linear-gradient(145deg,rgba(15,23,42,.95),rgba(30,41,59,.85));border:1px solid rgba(148,163,184,.22);border-radius:16px;padding:18px 22px;margin-bottom:14px;">
      <div style="display:inline-block;font-family:monospace;font-size:10.5px;font-weight:700;color:#0b1120;background:linear-gradient(90deg,#7dd3fc,#e2e8f0);padding:4px 11px;border-radius:999px;margin-bottom:8px;">ENSEMBLE PREDICTION · {top_prob*100:.2f}%</div>
      <div style="font-size:26px;font-weight:800;color:#f8fafc;margin-bottom:6px;">{esc(top.get('name',top_name))}</div>
      <div style="color:#94a3b8;font-size:13px;">Local Name: <b style="color:#e2e8f0;">{esc(top.get('common','-'))}</b> · Family: <b style="color:#e2e8f0;">{esc(top.get('family','-'))}</b></div>
    </div>

    <div style="background:rgba(15,23,42,.9);border:1px solid rgba(148,163,184,.18);border-radius:14px;padding:16px 18px;margin-bottom:14px;">
      <h3 style="font-size:12px;font-family:monospace;color:#94a3b8;margin-bottom:12px;">MODEL-WISE BREAKDOWN</h3>
      <div class="grid">{''.join(cards)}</div>
    </div>

    <div style="background:rgba(15,23,42,.9);border:1px solid rgba(148,163,184,.18);border-radius:14px;padding:16px 18px;margin-bottom:14px;">
      <h3 style="font-size:12px;font-family:monospace;color:#94a3b8;margin-bottom:12px;">ENSEMBLE TOP-5 CONFIDENCE MATRIX</h3>{bars}
    </div>

    <div style="background:rgba(245,158,11,.10);border-left:3px solid #f59e0b;color:#fde68a;padding:12px 14px;border-radius:8px;font-size:12px;"><b>Responsible Use:</b> {html.escape(NOTE)}</div>
    <script>
    const s=document.getElementById('slider'),a=document.getElementById('afterImg'),d=document.getElementById('divider'),h=document.getElementById('handle');
    function set(v){{v=Math.max(0,Math.min(100,Number(v)));a.style.clipPath=`inset(0 0 0 ${{v}}%)`;d.style.left=`${{v}}%`;h.style.left=`${{v}}%`;}}
    s.addEventListener('input',e=>set(e.target.value));set(50);
    </script></body></html>'''
    return f'<iframe srcdoc="{html.escape(inner,quote=True)}" sandbox="allow-scripts allow-same-origin" style="width:100%;height:1300px;border:none;border-radius:18px;background:#070b14;" scrolling="yes"></iframe>'

def drone(img, tile, conf):
    if img is None: return None
    pipe = TwoStagePipeline(model, class_names, SIZE, tile=int(tile), cls_conf=float(conf))
    return draw_detections(img, pipe.run(img))

CSS = """.gradio-container{max-width:1240px!important;margin:0 auto!important;background:#070b14!important;font-family:Inter,sans-serif!important;color:#e2e8f0!important}.gradio-container .block,.gradio-container .form{background:rgba(15,23,42,.85)!important;border:1px solid rgba(148,163,184,.18)!important;border-radius:14px!important}.hero-wrap{background:linear-gradient(135deg,#0f172a,#1e293b);border:1px solid rgba(148,163,184,.22);border-radius:18px;padding:18px 24px;margin-bottom:12px}.hero-title{font-size:22px;font-weight:800;color:#f8fafc;margin-bottom:4px}.hero-sub{color:#94a3b8;font-size:13px;line-height:1.5}"""

HERO_HTML = '<div class="hero-wrap"><div class="hero-title">Himalayan Medicinal Plant AI · XAI Scanner</div><p class="hero-sub">Upload a plant image - see each model prediction, ensemble score, and XAI heatmap separately.</p></div>'

sample_paths=[]
img_root=Path("data/images")
if img_root.exists():
    for p in sorted(img_root.rglob("*.jpg"))[:4]: sample_paths.append(str(p))
EXAMPLES=[[p] for p in sample_paths] if sample_paths else None

with gr.Blocks(title="Himalayan Plant AI Scanner") as app:
    gr.HTML(HERO_HTML)
    with gr.Row():
        inp = gr.Image(type="pil", label="Upload Plant", height=120, scale=1, min_width=160)
        with gr.Column(scale=2):
            with gr.Row():
                method = gr.Dropdown(list(CAM_METHODS), value="gradcam++", label="XAI Engine", scale=2)
                mode = gr.Dropdown(list(MODE_LABELS.keys()), value="ensemble", label="Prediction Mode", scale=2)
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
                    tile = gr.Slider(128,1280,value=640,step=32,label="Tile Size (px)")
                    conf = gr.Slider(0.3,0.95,value=0.6,step=0.05,label="Min Confidence")
                    run_drone_btn = gr.Button("Run Tiled Detection", variant="primary")
            out_drone = gr.Image(label="Annotated Drone Output")
    inp.change(scan_plant, inputs=[inp, method, mode], outputs=scanner_html)
    scan_btn.click(scan_plant, inputs=[inp, method, mode], outputs=scanner_html)
    method.change(scan_plant, inputs=[inp, method, mode], outputs=scanner_html)
    mode.change(scan_plant, inputs=[inp, method, mode], outputs=scanner_html)
    run_drone_btn.click(drone, inputs=[frame, tile, conf], outputs=out_drone)

if __name__ == "__main__":
    app.launch(css=CSS)
