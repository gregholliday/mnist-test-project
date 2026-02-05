import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .model import SmallCNN


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def preprocess_to_mnist(img: Image.Image) -> torch.Tensor:
    """
    Make an arbitrary image look more like MNIST:
    - handle alpha by compositing onto white
    - convert to grayscale
    - auto-contrast
    - crop to content bbox
    - pad to square, resize to 28x28
    - invert if background looks light
    """
    # 1) Handle palette/transparency safely
    img = img.convert("RGBA")

    # Composite onto WHITE background so transparency doesn't become black noise
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("L")  # to grayscale

    # 2) Improve contrast
    img = ImageOps.autocontrast(img)

    # 3) Crop to non-white content (tune threshold if needed)
    # Build a mask of "ink": pixels darker than ~245
    mask = img.point(lambda p: 255 if p < 245 else 0)
    bbox = mask.getbbox()
    if bbox:
        img = img.crop(bbox)

    # 4) Pad to square (centered)
    w, h = img.size
    side = max(w, h)
    padded = Image.new("L", (side, side), 255)  # white background
    padded.paste(img, ((side - w) // 2, (side - h) // 2))
    img = padded

    # 5) Resize to MNIST size
    img = img.resize((28, 28), resample=Image.BILINEAR)

    # 6) Decide if we should invert:
    # MNIST is "light digit on dark background".
    # If the average pixel is bright, invert to make background dark.
    #mean_pixel = sum(img.getdata()) / (28 * 28)
    mean_pixel = sum(img.get_flattened_data()) / (28 * 28)
    if mean_pixel > 127:
        img = ImageOps.invert(img)

    # 7) Convert to tensor + normalize using MNIST stats
    x = transforms.ToTensor()(img)
    x = transforms.Normalize((0.1307,), (0.3081,))(x)
    return x


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/model.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    device = choose_device(args.device)

    ckpt = torch.load(args.model, map_location="cpu")
    model = SmallCNN(dropout=ckpt.get("args", {}).get("dropout", 0.25))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    img = Image.open(args.image)
    x = preprocess_to_mnist(img).unsqueeze(0).to(device)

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
