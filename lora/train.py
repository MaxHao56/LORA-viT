# train.py
import torch, numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
from skimage.metrics import peak_signal_noise_ratio
from dataset import ImageDataset
from model_utils import load_swinir, apply_lora
from visualize import show_images
import config

def train(model, train_loader, val_loader, device, epochs):
    model.to(device)
    opt = optim.AdamW(model.parameters(), lr=config.LR)

    for ep in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}")
        for lr, hr in pbar:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr)
            loss = F.l1_loss(sr, hr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Validation
        model.eval()
        psnrs = []
        with torch.no_grad():
            for lr, hr in val_loader:
                lr, hr = lr.to(device), hr.to(device)
                sr = model(lr)
                sr_np = sr.cpu().permute(0,2,3,1).numpy()
                hr_np = hr.cpu().permute(0,2,3,1).numpy()
                for i in range(len(sr_np)):
                    psnrs.append(peak_signal_noise_ratio(hr_np[i], sr_np[i], data_range=1.0))
        print(f"Epoch {ep+1} | Val PSNR: {np.mean(psnrs):.2f} dB")


if __name__ == "__main__":
    path_hr = "data/DIV2K_train_HR"
    train_set = ImageDataset(path_hr, scale=config.UPSCALE)
    val_set   = ImageDataset(path_hr, scale=config.UPSCALE)
    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_set, batch_size=1, shuffle=False)

    model = load_swinir(upscale=config.UPSCALE)
    model = apply_lora(model)

    train(model, train_loader, val_loader, device=config.DEVICE, epochs=config.EPOCHS)

    # Demo
    lr, hr = val_set[0]
    lr, hr = lr.unsqueeze(0).to(config.DEVICE), hr.unsqueeze(0).to(config.DEVICE)
    with torch.no_grad():
        sr = model(lr)
    show_images(lr[0], sr[0], hr[0])
