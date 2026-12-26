"""Gradio demo: species prediction + Grad-CAM, and a drone-frame tile mode.

  MEDPLANT_CKPT=runs/mambavision_t/best.pt python app/demo.py
"""
import os

import gradio as gr
from PIL import Image

from medplant.inference import explain_pil, load_for_inference, predict_pil
from medplant.pipeline import TwoStagePipeline, draw_detections
from medplant.utils import load_species_file
from medplant.xai import CAM_METHODS, overlay_cam

CKPT = os.environ.get("MEDPLANT_CKPT", "runs/mambavision_t/best.pt")
model, class_names, cfg = load_for_inference(CKPT)
SIZE = cfg["data"]["img_size"]
species, _ = load_species_file(cfg["data"]["species_file"])
INFO = {s["name"]: s for s in species}
NOTE = ("Identification aid only - not medical advice. Several of these species are threatened: "
        "do not harvest wild plants.")


def classify(img, method):
    if img is None:
        return None, None, ""
    preds = predict_pil(model, class_names, img, SIZE)
    rgb, cam, cls = explain_pil(model, img, SIZE, method)
    top = INFO[preds[0][0]]
    info = f"**{top['name']}** ({top['common']}) - {top['uses']}.\n\n{NOTE}"
    return {n: p for n, p in preds}, Image.fromarray(overlay_cam(rgb, cam)), info


def drone(img, tile, conf):
    if img is None:
        return None
    pipe = TwoStagePipeline(model, class_names, SIZE, tile=int(tile), cls_conf=conf)
    return draw_detections(img, pipe.run(img))


with gr.Blocks(title="Himalayan medicinal plant identifier") as app:
    gr.Markdown("# Himalayan medicinal plant identifier (Mamba + XAI)\n" + NOTE)
    with gr.Tab("Single image + explanation"):
        with gr.Row():
            inp = gr.Image(type="pil", label="Plant photo / drone crop")
            with gr.Column():
                method = gr.Dropdown(list(CAM_METHODS), value="gradcam++", label="Explanation method")
                btn = gr.Button("Identify")
        with gr.Row():
            label = gr.Label(num_top_classes=5)
            heat = gr.Image(label="Where the model looked")
        md = gr.Markdown()
        btn.click(classify, [inp, method], [label, heat, md])
    with gr.Tab("Drone frame (tiles)"):
        frame = gr.Image(type="pil", label="Drone frame")
        tile = gr.Slider(128, 1280, value=640, step=32, label="Tile size (px)")
        conf = gr.Slider(0.3, 0.95, value=0.6, step=0.05, label="Min confidence")
        out = gr.Image(label="Annotated")
        gr.Button("Run").click(drone, [frame, tile, conf], out)

if __name__ == "__main__":
    app.launch()
