# config.py
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UPSCALE = 4
PATCH_SIZE = 128
BATCH_SIZE = 2
EPOCHS = 2
LR = 1e-4
