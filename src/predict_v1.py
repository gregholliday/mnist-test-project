import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .model import SmallCNN


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/model.pt", help="Path to saved model.pt")
    p.add_argument("--image", required=True, help="Path to a 28x28-ish digit image (png/jpg).")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    device = choose_device(args.device)

    ckpt = torch.load(args.model, map_location="cpu")
    model = SmallCNN(dropout=ckpt.get("args", {}).get("dropout", 0.25))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    img = Image.open(args.image)
    x = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
        pred = int(probs.argmax().item())

    topk = torch.topk(probs, k=3)
    print(f"Prediction: {pred}")
    for i in range(3):
        cls = int(topk.indices[i].item())
        pr = float(topk.values[i].item())
        print(f"  top{i+1}: {cls} ({pr*100:.2f}%)")


if __name__ == "__main__":
    main()
