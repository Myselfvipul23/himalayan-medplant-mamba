"""Drone frame -> species map.

Mode A (no detector): slide overlapping tiles over the frame and classify each tile. Works with only
classification data; low-confidence tiles are labelled "unknown". Add a `background` class trained on your
own drone tiles for best results.
Mode B (detector): a YOLO model (ultralytics) proposes plant patches per tile; patches are merged with NMS
and each crop is classified. Requires drone images annotated with boxes (see docs/DRONE_DATA_GUIDE.md).

  python -m medplant.pipeline.two_stage --ckpt runs/x/best.pt --image frame.jpg --out annotated.jpg
  python -m medplant.pipeline.two_stage --ckpt runs/x/best.pt --image frame.jpg --detector yolo_plants.pt
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from ..data import build_transforms
from .tiling import tile_coords


@dataclass
class Detection:
    box: tuple  # (x0, y0, x1, y1) in frame pixels
    species: str
    conf: float
    det_score: float = 1.0
    topk: list = field(default_factory=list)


class TwoStagePipeline:
    def __init__(self, model, class_names, img_size=224, detector_weights=None, tile=640, overlap=0.25,
                 det_conf=0.25, cls_conf=0.5, batch_size=16, crop_pad=0.1):
        self.model, self.class_names = model.eval(), class_names
        self.device = next(model.parameters()).device
        self.tf = build_transforms(img_size, train=False)
        self.tile, self.overlap, self.det_conf, self.cls_conf = tile, overlap, det_conf, cls_conf
        self.batch_size, self.crop_pad = batch_size, crop_pad
        self.detector = None
        if detector_weights:
            from ultralytics import YOLO  # pip install ultralytics
            self.detector = YOLO(detector_weights)

    @torch.no_grad()
    def _classify(self, crops):
        probs = []
        for i in range(0, len(crops), self.batch_size):
            x = torch.stack([self.tf(c) for c in crops[i : i + self.batch_size]]).to(self.device)
            probs.append(F.softmax(self.model(x), 1).float().cpu())
        return torch.cat(probs) if probs else torch.empty(0, len(self.class_names))

    def _propose(self, image, tiles):
        W, H = image.size
        if self.detector is None:  # Mode A: every tile is a candidate
            boxes = [(x, y, min(x + self.tile, W), min(y + self.tile, H)) for x, y in tiles]
            return boxes, [1.0] * len(boxes)
        boxes, scores = [], []
        for x, y in tiles:
            tile_img = image.crop((x, y, min(x + self.tile, W), min(y + self.tile, H)))
            res = self.detector.predict(np.asarray(tile_img), conf=self.det_conf, verbose=False)[0]
            for b, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                boxes.append((b[0] + x, b[1] + y, b[2] + x, b[3] + y))
                scores.append(s)
        if boxes:
            import torchvision
            keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.5).tolist()
            boxes, scores = [boxes[i] for i in keep], [scores[i] for i in keep]
        return boxes, scores

    def run(self, image: Image.Image) -> list[Detection]:
        image = image.convert("RGB")
        W, H = image.size
        tiles = tile_coords(W, H, self.tile, self.overlap)
        boxes, scores = self._propose(image, tiles)
        crops = []
        for x0, y0, x1, y1 in boxes:
            pw, ph = (x1 - x0) * self.crop_pad, (y1 - y0) * self.crop_pad
            crops.append(image.crop((max(0, x0 - pw), max(0, y0 - ph), min(W, x1 + pw), min(H, y1 + ph))))
        probs = self._classify(crops)
        dets = []
        for box, s, p in zip(boxes, scores, probs):
            conf, k = p.max(0)
            top = p.topk(min(3, len(self.class_names)))
            dets.append(Detection(
                tuple(int(v) for v in box),
                self.class_names[int(k)] if float(conf) >= self.cls_conf else "unknown",
                float(conf), float(s), [(self.class_names[int(i)], float(v)) for v, i in zip(top.values, top.indices)]))
        return dets


def draw_detections(image: Image.Image, dets: list[Detection], hide_unknown: bool = True) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    palette = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
               (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]
    names = sorted({d.species for d in dets})
    for d in dets:
        if hide_unknown and d.species == "unknown":
            continue
        color = palette[names.index(d.species) % len(palette)]
        draw.rectangle(d.box, outline=color, width=3)
        draw.text((d.box[0] + 4, d.box[1] + 4), f"{d.species} {d.conf:.2f}", fill=color)
    return img


def main():
    from ..inference import load_for_inference

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--detector", default=None)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--cls-conf", type=float, default=0.5)
    ap.add_argument("--out", default="annotated.jpg")
    args = ap.parse_args()
    model, names, cfg = load_for_inference(args.ckpt)
    pipe = TwoStagePipeline(model, names, cfg["data"]["img_size"], args.detector, args.tile, cls_conf=args.cls_conf)
    img = Image.open(args.image)
    dets = pipe.run(img)
    for d in dets:
        print(d.box, d.species, round(d.conf, 3))
    draw_detections(img, dets).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
