# First Project: MNIST (PyTorch + Docker)

A minimal, reproducible MNIST classifier using torchvision.
Includes:
- Training script with deterministic settings
- Inference script for single images
- Docker + docker compose support

## Quickstart (Local)

```bash
cd /mnt/ai-lab/first-project-mnist
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python -m src.train --epochs 5 --seed 42 --device auto

## Quickstart (MAKEFILE)

```bash
cd /mnt/ai-lab/first-project-mnist
make install
make train

##Docker

```bash
docker compose build
docker compose run --rm train

##Inference Test (Local)

```bash
python -m src.predict --model/model.pt --image /path/to/image.png --device auto
