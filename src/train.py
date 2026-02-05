import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from .model import SmallCNN


@dataclass
class TrainMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Determinism (may slow down a bit on GPU; worth it for a first project)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        # Older/limited builds may not support this fully; still mostly deterministic
        pass

def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data", help="Where to store MNIST (download/cache).")
    p.add_argument("--out-dir", default="models", help="Where to write checkpoints/metrics.")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--save-best-only", action="store_true", help="Only keep best model.pt (by val acc).")
    args = p.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # MNIST normalization (classic mean/std for MNIST)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    data_dir = Path(args.data_dir)
    train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=tfm)
    val_ds   = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=tfm)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        generator=g
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )

    model = SmallCNN(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_val_acc = -1.0
    history: list[TrainMetrics] = []

    run_info = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "torch_version": torch.__version__,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "dropout": args.dropout,
    }
    run_info["deterministic"] = True
    run_info["cuda_available"] = torch.cuda.is_available()

    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    for epoch in range(1, args.epochs + 1):
        # ---- train ----
        model.train()
        train_loss_sum = 0.0
        train_acc_sum = 0.0
        n_train_batches = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_acc_sum += accuracy_from_logits(logits, y)
            n_train_batches += 1

        train_loss = train_loss_sum / max(1, n_train_batches)
        train_acc = train_acc_sum / max(1, n_train_batches)

        # ---- validate ----
        model.eval()
        val_loss_sum = 0.0
        val_acc_sum = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)

                val_loss_sum += loss.item()
                val_acc_sum += accuracy_from_logits(logits, y)
                n_val_batches += 1

        val_loss = val_loss_sum / max(1, n_val_batches)
        val_acc = val_acc_sum / max(1, n_val_batches)

        m = TrainMetrics(epoch, train_loss, train_acc, val_loss, val_acc)
        history.append(m)

        print(
            f"\nEpoch {epoch}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%\n"
        )

        # Save checkpoint each epoch
        ckpt_path = out_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "args": vars(args),
                "metrics": asdict(m),
            },
            ckpt_path,
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = out_dir / "model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "args": vars(args),
                    "best_val_acc": best_val_acc,
                },
                best_path,
            )

            # Optionally clean older checkpoints
            if args.save_best_only:
                for pth in out_dir.glob("checkpoint_epoch_*.pt"):
                    if pth != ckpt_path:
                        try:
                            pth.unlink()
                        except OSError:
                            pass

    # Write metrics history
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(x) for x in history], indent=2))
    print(f"Done. Best val_acc={best_val_acc*100:.2f}%. Saved best model to: {out_dir/'model.pt'}")


if __name__ == "__main__":
    main()
