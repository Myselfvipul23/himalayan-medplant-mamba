"""4-Model Ensemble Predictor: ResNet50 + ConvNeXt + Swin + DeiT."""
import sys
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

from medplant.inference import load_for_inference
from medplant.data.transforms import build_transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPTS = {
    "resnet50": "runs/resnet50/best.pt",
    "convnext_tiny": "runs/convnext_tiny/best.pt",
    "swin_tiny": "runs/swin_tiny/best.pt",
    "deit_small": "runs/deit_small/best.pt",
}

models = {}
class_names = None
for name, path in CKPTS.items():
    m, cn, cfg = load_for_inference(path, device)
    m.eval()
    models[name] = m
    class_names = cn

SIZE = 224
tf = build_transforms(SIZE, train=False)


def predict_ensemble(img: Image.Image):
    """Average softmax probabilities across all 4 models."""
    x = tf(img).unsqueeze(0).to(device)
    probs = []
    with torch.no_grad():
        for name, m in models.items():
            logits = m(x)
            probs.append(F.softmax(logits, dim=1))
    avg = torch.stack(probs).mean(dim=0)[0]
    top5 = torch.topk(avg, 5)
    return [(class_names[i], float(p)) for p, i in zip(top5.values, top5.indices)]


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "data/images/Aloe barbadensis (Aloe vera)/orig_000.jpg"
    img = Image.open(img_path).convert("RGB")
    print(f"\n🔥 4-Model Ensemble Prediction")
    print(f"   Image: {img_path}\n")
    print("   Model weights: equal (25% each)\n")
    for name, prob in predict_ensemble(img):
        bar = "█" * int(prob * 40)
        print(f"   {name:45s} {prob*100:6.2f}%  {bar}")